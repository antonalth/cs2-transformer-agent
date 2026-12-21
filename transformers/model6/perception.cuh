// Single-stream, one active training renderer per library and CUDA device.
// The replay and simulator libraries have independent bindings and environment ABIs.
static __device__ unsigned *target_pixels;
static __device__ size_t target_capacity;

__global__ void bind_targets(unsigned *p, size_t capacity) {
    target_pixels = p;
    target_capacity = capacity;
}

extern "C" int m7_bind_targets(unsigned *p, int n, cudaStream_t stream) {
    bind_targets<<<1,1,0,stream>>>(p, size_t(n)*76800);
    return cudaGetLastError();
}

// One deterministic closest visible body pixel per seat. No CPU readback.
__global__ void collect_targets(const unsigned *pixels, unsigned *counts, unsigned *best) {
    int i=blockIdx.y, k=blockIdx.x*256+threadIdx.x;
    unsigned p=pixels[i*76800+k];
    if (!p) return;
    unsigned row=i*10+(p&15)-1;
    atomicAdd(counts+row,1u);
    atomicMin(best+row,(((p>>4)&4095)<<17)|k);
}

__global__ void finish_targets(const unsigned *pixels, const unsigned *counts, const unsigned *best,
                               const CS2EnvState *envs, float4 *out) {
    int i=blockIdx.x, j=threadIdx.x, row=i*10+j;
    const auto& env=envs[i];
    int me=env.controlled_idx;
    float4 t=make_float4(0,0,0,0);
    if (counts[row]>=4 && j!=me && j<env.num_players && env.players[j].alive) {
        int k=best[row]&131071;
        float z=float(pixels[i*76800+k]>>16);
        t=make_float4(float(k%320)+.5f,float(k/320)+.5f,z,
                      env.players[j].team!=env.players[me].team ? 1.f:0.f);
    }
    out[row]=t;
}

extern "C" int m7_collect_targets(const unsigned *pixels, unsigned *counts, unsigned *best,
                                   const CS2EnvState *envs, float4 *out, int n, cudaStream_t stream) {
    collect_targets<<<dim3(300,n),256,0,stream>>>(pixels,counts,best);
    finish_targets<<<n,10,0,stream>>>(pixels,counts,best,envs,out);
    return cudaGetLastError();
}
