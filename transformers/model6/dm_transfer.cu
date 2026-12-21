// Private training extension. Do not change the pinned simulator or renderer ABI.
#include <cuda_runtime.h>
#include "game/sim.cuh"
#include "renderer/wavefront.h"

static_assert(CS2_MAX_PLAYERS == 30);
extern "C" int transfer_bytes() { return sizeof(CS2EnvState); }

// Render the same field of view and 640x480 raster as the private game client.
// Pool the samples on-device, then let the usual policy-resolution HUD run.
__global__ void reduce2(const uint8_t* src, uint8_t* dst, int n) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n*320*240*3) return;
    int k = (j/960)*3840 + ((j%960)/3)*6 + j%3;
    dst[j] = (src[k] + src[k+3] + src[k+1920] + src[k+1923] + 2)/4;
}

extern "C" int transfer_view(const CS2Map* m, const CS2EnvState* pov, uint8_t* full,
                              uint8_t* rgb, int n, cudaStream_t stream) {
    CS2RenderConfig cfg{};
    cfg.width=640; cfg.height=480; cfg.fov_deg=90.f;
    cfg.draw_players=1; cfg.aa_samples=1;
    int rc = cs2_render_fast_batch_gpu(pov,n,m,&cfg,2,full,nullptr,stream);
    if (rc) return rc;
    reduce2<<<n*900,256,0,stream>>>(full,rgb,n);
    return cudaGetLastError();
}

// Rotate the same four equipment blocks across worlds and rollouts. No
// automatically zoomed spawns, and no equipment labels in the actor input.
__global__ void matched(CS2EnvState* env, const bool* fresh, int block, int* labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i>=n) return;
    auto& e=env[i];
    auto& p=e.players[e.controlled_idx];
    if (fresh[i]) {
        int gear[] = {CS2_WPN_AK47, CS2_WPN_GLOCK, CS2_WPN_AWP, CS2_WPN_SSG08};
        cs2_give_weapon(&p, gear[(block+i)%4]);
        p.scoped=0;
    }
    labels[2*i]=p.weapon_id;
    labels[2*i+1]=p.scoped;
}

extern "C" int transfer_matched(CS2EnvState* env, const bool* fresh, int block,
                                 int* labels, int n, cudaStream_t stream) {
    matched<<<(n+63)/64,64,0,stream>>>(env,fresh,block,labels,n);
    return cudaGetLastError();
}

// Only change the learner at a new life. Report labels to the trainer, never the actor.
__global__ void setup(CS2EnvState* env, const bool* fresh, const float* rng,
                      float item_prob, float zoom_prob, int* labels, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    auto& e = env[i];
    auto& p = e.players[e.controlled_idx];
    if (fresh[i] && rng[3*i] < item_prob) {
        cs2_give_weapon(&p, rng[3*i+1] < .5f ? CS2_WPN_AWP : CS2_WPN_SSG08);
        p.scoped = rng[3*i+2] < zoom_prob;
    }
    labels[2*i] = p.weapon_id;
    labels[2*i+1] = p.scoped;
}

extern "C" int transfer_spawn(CS2EnvState* env, const bool* fresh, const float* rng,
                               float p, float z, int* labels, int n, cudaStream_t stream) {
    setup<<<(n+63)/64,64,0,stream>>>(env,fresh,rng,p,z,labels,n);
    return cudaGetLastError();
}

// One transform per life. The spatial lighting gradient remains stable across frames.
// Keep a clean fraction and vary the radius of the visible lens on scoped frames.
__global__ void color(uint8_t* images, const float* params, const int* labels) {
    int i = blockIdx.y, j = blockIdx.x * blockDim.x + threadIdx.x;
    const float* r = params + 8*i;
    if (j >= 320*240 || r[0] < .15f) return;
    auto img = images + 320*240*3*i;
    int x = j%320, y = j/320;
    auto pix = img + 3*j;
    float dx = x-159.5f, dy = y-119.5f;
    float exposure = .96f + .38f*r[1] + (r[2]-.5f)*dx*.0018f;
    float sat = .70f + .43f*r[3];
    float avg = .30f*pix[0] + .59f*pix[1] + .11f*pix[2];
    float lifted = (r[4]-.2f)*.38f*avg*(1.f-avg/255.f);
    float hud = (y<26 || y>=219 || (x>=291 && y>143)) ? .55f+.52f*r[5] : 1.f;
    float tint = .12f*(r[6]-.5f);
    if (labels[2*i+1] && (labels[2*i]==6 || labels[2*i]==16) && y>=26 && y<219) {
        float radius = 98.f + 22.f*r[7];
        if (dx*dx + dy*dy > radius*radius) hud = 0.f;
    }
    #pragma unroll
    for (int c=0;c<3;c++) {
        float v = avg + sat*(pix[c]-avg);
        v = (exposure*v + lifted)*(1.f+(1-c)*tint)*hud;
        pix[c] = (uint8_t)min(255.f,max(0.f,v+.5f));
    }
}

extern "C" int transfer_color(uint8_t* images, const float* params, const int* labels, int n, cudaStream_t stream) {
    color<<<dim3(300,n),256,0,stream>>>(images,params,labels);
    return cudaGetLastError();
}
