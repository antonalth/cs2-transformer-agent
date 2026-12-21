// Approximate the same eye/LOS diagnostic on Dust II demo poses. No rendering.
#include "dm_mode.cuh"
#include "host_loader.h"

extern "C" int contacts(const float* players, const float* smoke, int n, float* rows) {
    CS2Map map{};
    if (load_map_file("/assets/de_dust2.cs2map",&map)) return -1;
    #pragma omp parallel for schedule(dynamic,128)
    for (int i=0;i<n;++i) {
        CS2EnvState e{};
        for (int j=0;j<4;++j) {
            auto s = smoke+(i*4+j)*4;
            auto& cloud = e.smokes[j];
            for (int k=0;k<3;++k) cloud.pos[k]=s[k];
            cloud.active=s[3]>0; cloud.ttl=s[3]; cloud.radius=144.f; cloud.max_ttl=23.f;
        }
        for (int j=0;j<10;++j) {
            auto x=players+(i*10+j)*9;
            auto& p=e.players[j];
            for (int k=0;k<3;++k) p.pos[k]=x[k];
            p.yaw=x[3]; p.pitch=x[4]; p.duck_amount=x[5]; p.team=int(x[6]);
            p.alive=x[7]>0;
        }
        for (int j=0;j<10;++j) {
            auto& p=e.players[j];
            if (!p.alive) continue;
            CS2V3 f,r,u;
            cs2_angle_vectors(p.yaw,p.pitch,&f,&r,&u);
            auto eye=cs2_eye_pos(&p);
            for (int k=0;k<10;++k) {
                auto& q=e.players[k];
                if (!q.alive || p.team==q.team) continue;
                auto at=cs2_eye_pos(&q),d=v3_sub(at,eye);
                float depth=v3_dot(d,f),uv[2];
                if (!dm_project(p,v3_dot(d,r),-v3_dot(d,u),depth,uv) ||
                    !cs2_has_los(&e,&map,eye,at)) continue;
                auto out=rows+((i*10+j)*10+k)*3;
                out[0]=uv[0]; out[1]=uv[1]; out[2]=depth;
            }
        }
    }
    unmap_whole(map.file_buf,map.file_size);
    return 0;
}
