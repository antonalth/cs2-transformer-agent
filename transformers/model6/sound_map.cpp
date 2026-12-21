// Acoustic queries on the same collision tree as gameplay. Only the physics
// arrays are touched. GPU scene state is decoded against the 30-seat ABI.
#include "game/math.cuh"
#include "sound_tick.h"
#include <cstddef>
#include <cstring>

static_assert(CS2_MAX_PLAYERS==30);
extern "C" int scene_size() { return sizeof(CS2EnvState); }

extern "C" int sound_map(const char* base, size_t size, const char* name, size_t* offsets) {
    if (size < sizeof(CS2MapHeader)) return -1;
    auto& h = *reinterpret_cast<const CS2MapHeader*>(base);
    if (h.magic!=CS2_MAP_MAGIC || h.version!=CS2_MAP_VERSION ||
        strncmp(h.map_name,name,sizeof h.map_name) || !h.num_phys_nodes ||
        h.off_phys_nodes>size || h.off_phys_tris>size ||
        h.num_phys_nodes>(size-h.off_phys_nodes)/sizeof(CS2BVHNode) ||
        h.num_phys_tris>(size-h.off_phys_tris)/sizeof(CS2PhysTri)) return -2;
    offsets[0]=h.off_phys_tris;
    offsets[1]=h.num_phys_tris;
    return 0;
}

// A short, visible two-segment route around an obstruction permits more
// high-frequency energy than a ray transmitted through solid geometry.
static float path(const CS2Map& map, const float* a, const float* b) {
    auto d=v3_sub(v3_ld(b),v3_ld(a));
    float l=sqrtf(v3_dot(d,d));
    if (l<2.f) return l;
    float ray[]={d.x/l,d.y/l,d.z/l};
    return cs2_bullet_raycast(&map,a,ray,l-1.f,nullptr,nullptr,nullptr)<0 ? l : 1e5f;
}

extern "C" void sound_room(const char* base, int n, const float* ears, float* room) {
    CS2Map map{};
    memcpy(&map.hdr,base,sizeof map.hdr);
    map.phys_nodes = reinterpret_cast<const CS2BVHNode*>(base+map.hdr.off_phys_nodes);
    map.phys_tris = reinterpret_cast<const CS2PhysTri*>(base+map.hdr.off_phys_tris);
    const float rays[][3]={{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1}};
    for (int i=0;i<n;++i) {
        float enclosure=0;
        for (int k=0;k<5;++k) {
            float t;
            if(cs2_bullet_raycast(&map,ears+5*i,rays[k],420.f,&t,nullptr,nullptr)>=0)
                enclosure+=(k==4?.52f:.12f)*(1.f-.8f*t/420.f);
        }
        room[i]=enclosure;
    }
}

extern "C" void sound_trace(const char* base, int n, const float* ears, int m, const float* xyz,
                             int* floor, float* blocked, int physics) {
    CS2Map map{};
    memcpy(&map.hdr,base,sizeof map.hdr);
    map.phys_nodes = reinterpret_cast<const CS2BVHNode*>(base+map.hdr.off_phys_nodes);
    map.phys_tris = reinterpret_cast<const CS2PhysTri*>(base+map.hdr.off_phys_tris);
    for (int j=0;j<m;++j) {
        auto s = xyz+3*j;
        float start[] = {s[0],s[1],s[2]+3.f}, down[] = {0,0,-1};
        floor[j] = cs2_bullet_raycast(&map,start,down,100.f,nullptr,nullptr,nullptr);
        for (int i=0;i<n;++i) {
            auto a=ears+5*i;
            auto d=v3_sub(v3_ld(s),v3_ld(a));
            float length=sqrtf(d.x*d.x+d.y*d.y+d.z*d.z);
            if (length<48 || length>3600) continue;
            float ray[] = {d.x/length,d.y/length,d.z/length};
            uint32_t mat=0;
            float hit;
            if (cs2_bullet_raycast(&map,a,ray,length-2.f,&hit,nullptr,&mat)<0) continue;
            float loss=mat==CS2_SURF_GLASS ? .25f : mat==CS2_SURF_WOOD ? .65f : 1.f;
            if (physics && length<2300.f && loss>.3f) {
                for (int k=0;k<5;++k) {
                    const float r=k<2?64.f:164.f;
                    const float side=k==4 ? 0.f : (k%2? r : -r);
                    const float b[]={a[0]+hit*ray[0]-side*ray[1],
                        a[1]+hit*ray[1]+side*ray[0], a[2]+hit*ray[2]+(k==4?96.f:0.f)};
                    float x=path(map,a,b);
                    if (x>1e4f) continue;
                    float y=path(map,b,s);
                    if (y<1e4f) loss=fminf(loss,.36f+.0017f*fmaxf(0,x+y-length));
                }
            }
            blocked[i*m+j]=loss;
        }
    }
}

// One record per observed 16 Hz world. No policy receives coordinates or IDs.
static_assert(CS2_MAX_GRENADES==8 && CS2_MAX_SMOKES==4 && CS2_MAX_FIRES==4);
extern "C" int sound_state(const CS2EnvState* env, int frames, float* actors, int* meta, float* effects) {
    for (int k=0;k<frames;++k) {
        auto& e=env[k];
        if (e.num_players<1 || e.num_players>30) return -1;
        meta[0]=e.num_players; meta[1]=e.controlled_idx; meta[2]=e.tick; meta[3]=e.ep_count;
        meta+=4;
        sound_snapshot(e,actors+k*30*16,effects+k*17*6);
    }
    return 0;
}
