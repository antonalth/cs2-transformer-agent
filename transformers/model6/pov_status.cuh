// Expose only current self status and public counts, never other players' equipment.
__global__ void pov_status(const CS2EnvState* envs, int* status, int live) {
    const int i = blockIdx.x;
    const auto& env = envs[i];
    const auto& p = env.players[env.controlled_idx];
    int* v = status + 10*i;
    v[0] = p.team;
    v[1] = p.hp;
    v[2] = v[3] = 0;
    for (int j=0; j<env.num_players; ++j)
        if (env.players[j].alive) ++v[env.players[j].team ? 2 : 3];
    v[4] = v[5] = v[6] = v[7] = v[8] = -1;
    v[9] = 0;
    if (live) {
        v[4] = p.armor;
        v[5] = p.money;
        v[6] = p.clip;
        v[7] = p.reserve;
        v[8] = max(0, (env.round_ticks_left+63)/64);
        int wid = p.weapon_id;
        v[9] = POV_FAMILY;
    }
}

extern "C" int m6_status(const CS2EnvState* envs, int* status, int n, int live, cudaStream_t stream) {
    if (!envs || !status || n <= 0) return -1;
    pov_status<<<n,1,0,stream>>>(envs,status,live);
    return cudaGetLastError();
}
