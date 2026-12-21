// Standalone read-only observer. Never linked into the simulator or the policy.
#include <cuda_runtime.h>
#include "dm_mode.cuh"
static_assert(CS2_MAX_PLAYERS == 30);
extern "C" int observer_bytes() { return sizeof(CS2EnvState); }

__global__ void observe(const CS2EnvState* worlds, const int* ids, float* rows,
                        const __grid_constant__ CS2Map map) {
    int i=blockIdx.x, k=threadIdx.x, j=ids[i];
    auto& e=worlds[i];
    auto& p=e.players[j];
    float* row=rows+31*8*i;
    if (k==30) {
        row[0]=p.weapon_id; row[1]=p.clip; row[2]=p.fire_cooldown;
        row[3]=p.reload_timer; row[4]=p.aim_punch_yaw; row[5]=p.aim_punch_pitch;
        row[6]=p.scoped; row[7]=hypotf(p.vel[0],p.vel[1]);
        return;
    }
    if (k>=e.num_players || k==j || !p.alive) return;
    auto& q=e.players[k];
    if (!q.alive) return;
    CS2V3 f,r,u;
    float yaw=p.yaw+.9f*p.aim_punch_yaw, pitch=p.pitch+.9f*p.aim_punch_pitch;
    cs2_angle_vectors(yaw,pitch,&f,&r,&u);
    auto eye=cs2_eye_pos(&p), at=cs2_eye_pos(&q), d=v3_sub(at,eye);
    float z=v3_dot(d,f), uv[2], a, b;
    if (!dm_project(p,v3_dot(d,r),-v3_dot(d,u),z,uv) || !cs2_has_los(&e,&map,eye,at)) return;
    cs2_vector_angles(d,&a,&b);
    row+=8*(1+k);
    row[0]=uv[0]; row[1]=uv[1]; row[2]=z;
    row[3]=remainderf(a-yaw,360.f); row[4]=pitch-b; // target yaw minus view yaw, view pitch minus target pitch
    row[5]=p.team==q.team; row[6]=q.hp; row[7]=q.deaths;
}

extern "C" int describe(const CS2Map* m, const CS2EnvState* e, const int* ids, int n,
                        float* data, cudaStream_t stream) {
    observe<<<n,31,0,stream>>>(e,ids,data,*m);
    return cudaGetLastError();
}
