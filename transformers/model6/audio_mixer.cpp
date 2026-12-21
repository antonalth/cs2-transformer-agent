// CPU streaming mixer. The caller owns the read-only, zero-padded sample bank.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef __AVX512F__
#include <immintrin.h>
#endif

namespace {
constexpr int T = 96, N = 1500, AZ = 72, EL = 19;
constexpr float PI = 3.14159265358979323846f;
struct Trigger {
    int32_t start, length, offset, owner, event;
    float x,y,z, gain, remote, lateral_db;
};
// Passed by the Python process that will consume this build. Fail before
// loading the library if source files changed across a long-lived import.
static_assert(sizeof(Trigger) == M6_TRIGGER_BYTES, "incompatible audio trigger layout");
static_assert(M6_MIXER_ABI == 3, "incompatible audio mixer ABI");
struct Filter { float taps[2][T]; };
struct Voice {
    Trigger src;
    int position;
    float blockage;
    bool steam;
    bool started;
    Filter prev;
};
struct Listener {
    std::vector<Voice> voices;
    float last[5] = {};
    // Short stereo feedback delay network. Fractional enclosure scales the
    // return. Prime delay lengths decorrelate early wall and ceiling returns.
    float delay[4][1291] = {};
    int cursor[4] = {};
    float diffuse[4] = {};
    float history[2][64] = {};
    void equalize(float* out,const float* eq) {
        for(int c=0;c<2;++c) {
            float x[N+64];
            memcpy(x,history[c],64*sizeof(float));
            memcpy(x+64,out+c*N,N*sizeof(float));
            memcpy(history[c],x+N,64*sizeof(float));
            memset(out+c*N,0,N*sizeof(float));
            for(int j=0;j<64;++j)
                for(int i=0;i<N;++i) out[c*N+i]+=x[i+64-j]*eq[j];
        }
    }
    void clear() {
        voices.clear();
        memset(delay,0,sizeof delay);
        memset(diffuse,0,sizeof diffuse);
        memset(history,0,sizeof history);
        memset(cursor,0,sizeof cursor);
    }
    void reflect(float* out, float room) {
        const int length[] = {389,571,887,1291};
        const float wet=.021f+.094f*room;
        const float feedback=.18f+.36f*room;
        for(int i=0;i<N;++i) {
            float sum=0;
            for(int j=0;j<4;++j) {
                diffuse[j]+=.62f*(delay[j][cursor[j]]-diffuse[j]);
                sum+=diffuse[j];
            }
            for(int j=0;j<4;++j) {
                delay[j][cursor[j]]=out[i+(j&1)*N]+feedback*(.5f*sum-diffuse[j]);
                if(++cursor[j]==length[j])cursor[j]=0;
            }
            out[i]+=wet*(diffuse[0]+.64f*diffuse[3]);
            out[N+i]+=wet*(diffuse[1]+.64f*diffuse[2]);
        }
    }
};
using Streams = std::vector<Listener>;

Filter spatial(const float *ear, const Voice &v, const Filter *hrtf, const float *curves, int stride,
               bool late) {
    // Source coordinates are right-handed, with yaw 0 along +X and +Y to the left.
    const auto &s=v.src;
    const float x=s.x-ear[0], y=s.y-ear[1], z=s.z-ear[2];
    float d=std::sqrt(x*x+y*y+z*z);
    const float *row=curves+s.event*stride;
    Filter out{};
    if (d>=stride-2) return out;
    int i=int(d);
    float gain=s.remote*(row[i]+(d-i)*(row[i+1]-row[i]));
    if (gain<=0.f) return out;
    float yaw=ear[3]*(PI/180.f), pitch=ear[4]*(PI/180.f);
    float flat=x*std::cos(yaw)+y*std::sin(yaw), left=y*std::cos(yaw)-x*std::sin(yaw);
    float front=flat*std::cos(pitch)-z*std::sin(pitch);
    float up=flat*std::sin(pitch)+z*std::cos(pitch);
    float az=std::atan2(left, front)*(AZ/(2.f*PI));
    if(az<0.f) az+=AZ;
    float el=std::atan2(up,std::hypot(left,front))*((EL-1)/PI)+(EL-1)*.5f;
    el=std::clamp(el,0.f,float(EL-1));
    int a0=int(az)%AZ, a1=(a0+1)%AZ, e0=std::min(int(el),EL-2);
    float u=az-int(az), w=el-e0;
    const Filter &aa=hrtf[e0*AZ+a0], &ab=hrtf[e0*AZ+a1],
                 &ba=hrtf[(e0+1)*AZ+a0], &bb=hrtf[(e0+1)*AZ+a1];
    // This is a geometric approximation, not the Steam Audio propagation model.
    float occ=v.blockage*(.30f+.70f*row[stride-1]);
    gain*=std::exp(-1.31f*occ);
    float pole=std::min(.89f,.000085f*d+.73f*occ);
    pole=std::max(0.f,pole);
    float sum[2]={};
    for(int c=0;c<2;++c) {
        float prev=0.f;
        for(int k=0;k<T;++k) {
            float lo=aa.taps[c][k]*(1-u)+ab.taps[c][k]*u;
            float hi=ba.taps[c][k]*(1-u)+bb.taps[c][k]*u;
            float h=lo*(1-w)+hi*w;
            sum[c]+=h*h;
            out.taps[c][k]=prev=prev*pole+h*(1-pole);
        }
    }
    // Broadband normalization alone can reverse the level cue on bass-heavy
    // steps. Add a smooth left/right correction, stronger for muffled sounds.
    // Split the dB change equally between the ears and leave phase untouched.
    float pan=(s.lateral_db+(v.steam?0.f:2.f*occ))*left/std::max(d,1.f);
    float boost=std::exp(pan*(2.302585093f/40.f));
    for(int c=0;c<2;++c) {
        // Steam Audio has its own ear levels. Reapplying KEMAR normalization
        // to them reverses the loudness cue on bass-heavy sounds.
        float scale=gain*(c==0?boost:1.f/boost)*(v.steam?1.f:std::pow(std::max(.08f,sum[c]),-.32f));
        auto &taps=out.taps[c];
        if(late) {
            // Optional low-cost tail. Retain the main lobe at its original
            // time in each ear, including interaural delays. Onsets stay exact.
            int peak=0;
            for(int i=1;i<T;++i)
                if(std::abs(taps[i])>std::abs(taps[peak])) peak=i;
            int start=std::clamp(peak-3,0,T-16);
            std::fill_n(taps,start,0.f);
            std::fill(taps+start+16,taps+T,0.f);
        }
        for(float &h:taps) h*=scale;
    }
    return out;
}

void fir(float *__restrict dst, const float *__restrict x, int n, const float *h) {
    for(int k=0;k<T;++k) {
        const float coef=h[k];
        if(std::abs(coef)<1e-7f) continue;
        const float *p=x-k;
        for(int i=0;i<n;++i) dst[i]+=coef*p[i];
    }
}

// Hold both ears in registers and reuse each block of 64 source samples.
void stereo(float *dst, const float *x, int n, const Filter &h) {
    int i=0;
#ifdef __AVX512F__
    for(;i+64<=n;i+=64) {
        __m512 y[2][4];
        for(int c=0;c<2;++c)
            for(int j=0;j<4;++j)
                y[c][j]=_mm512_loadu_ps(dst+c*N+i+16*j);
        for(int k=0;k<T;++k) {
            const auto hl=_mm512_set1_ps(h.taps[0][k]), hr=_mm512_set1_ps(h.taps[1][k]);
            for(int j=0;j<4;++j) {
                const auto p=_mm512_loadu_ps(x+i+16*j-k);
                y[0][j]=_mm512_fmadd_ps(p,hl,y[0][j]);
                y[1][j]=_mm512_fmadd_ps(p,hr,y[1][j]);
            }
        }
        for(int c=0;c<2;++c)
            for(int j=0;j<4;++j)
                _mm512_storeu_ps(dst+c*N+i+16*j,y[c][j]);
    }
#endif
    for(int c=0;c<2;++c) fir(dst+c*N+i,x+i,n-i,h.taps[c]);
}
} // namespace

extern "C" {
Streams* audio_new(int n) { return new Streams(n); }
void audio_destroy(Streams *p) { delete p; }
void audio_reset(Streams *p) { for(auto &s:*p) s.clear(); }

void audio_render_v3(Streams *cache, const float *pcm, int width, const Filter *hrtf,
                  const float *curves, int stride, const float *ears,
                  const Trigger *events, int count, const float *occlusion,
                  const uint8_t *live, const uint8_t *fresh, float *output, int fast_tails, const float *room, const float *eq) {
    for(int listener=0; listener<int(cache->size()); ++listener) {
        auto &state=(*cache)[listener];
        auto &voices=state.voices;
        if(fresh[listener] || !live[listener]) state.clear();
        if(!live[listener]) continue;
        for(int i=0;i<count;++i) {
            auto ev=events[i];
            const float* pair=occlusion+4*(listener*count+i);
            ev.remote*=pair[1];
            ev.lateral_db+=pair[2];
            if (listener!=ev.owner && ev.remote==0) continue;
            voices.push_back(Voice{ev,-ev.offset,pair[0],pair[3]!=0.f,false,{}});
        }
        const float *ear=ears+listener*5;
        bool moved=std::memcmp(ear,state.last,sizeof(state.last))!=0;
        std::copy_n(ear,5,state.last);
        float *out=output+listener*2*N;
        for(auto &v:voices) {
            const auto &s=v.src;
            const bool own=listener==s.owner;
            const int pos=std::max(v.position,0), first=std::max(-v.position,0);
            const int frames=std::min(N-first, s.length+(own?0:T-1)-pos);
            v.position+=N;
            if(frames<=0) continue;
            const float *wav=pcm+s.start+pos;
            if(own) {
                if(curves[s.event*stride]<=0.f) continue;  // distant layer
                for(int c=0;c<2;++c)
                    for(int i=0;i<frames;++i) out[c*N+first+i]+=wav[c*width+i]*s.gain;
                continue;
            }
            bool late=fast_tails && pos>=4*N;
            bool update=moved || pos<N || (late && pos<5*N);
            Filter h=update ? spatial(ear,v,hrtf,curves,stride,late) : v.prev;
            const float *p=wav+2*width;
            bool nonzero=false;
            for(float q:h.taps[0]) nonzero |= (q!=0.f);
            if(nonzero) {
                if(late) {
                    for(int c=0;c<2;++c) fir(out+first+c*N,p,frames,h.taps[c]);
                } else stereo(out+first,p,frames,h);
            }
            for(int c=0;c<2;++c) {
                float *dest=out+c*N+first;
                // Crossfade the first 4 ms to avoid a hard jump on a head turn.
                if(v.started && update) {
                    int n=std::min(frames,T);
                    float delta[T], diff[T]={};
                    for(int k=0;k<T;++k) delta[k]=v.prev.taps[c][k]-h.taps[c][k];
                    fir(diff,p,n,delta);
                    for(int j=0;j<n;++j) dest[j]+=diff[j]*(1.f-j/float(T));
                }
            }
            v.prev=h;
            v.started=nonzero;
        }
        if(room) state.reflect(out,room[listener]);
        if(eq) state.equalize(out,eq);
        voices.erase(std::remove_if(voices.begin(),voices.end(),[listener](const Voice& v){
            return v.position >= v.src.length+(listener==v.src.owner?0:T-1);
        }),voices.end());
    }
}
}
