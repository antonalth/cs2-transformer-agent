// Body-local procedural fallback. Reuse the renderer's depth, light probes and sun.
__device__ inline float pov_hit(const PlayerXf& X, float3 ro, float3 rd, int& part, float3& nl) {
    if (dot(ro, ro) > 720.f*720.f)
        return capsule_player_hit(X, ro, rd, part, nl);
    float best = kInf;
    auto tube = [&](float3 a, float3 b, float r, int material) {
        float t = capsule_hit(ro, rd, a, b, r);
        if (t > 0 && t < best) {
            part = material;
            nl = capsule_normal(ro + rd*t, a, b, r);
            best = t;
        }
    };
    const float crouch = 4.f * (1.f-X.zs);
    const float lean = 2.f + 2.5f*crouch;
    // Bent legs, asymmetric stance, and a velocity driven stride in live arenas.
    for (int i = -1; i <= 1; i += 2) {
        float step = i * (3.f + X.stride*10.f);
        float3 ankle = f3(step-2.f, i*7.f, 4.f);
        float3 knee = f3(step*.55f+3.f+crouch*7.f, i*(6.f+3.f*crouch), 18.f);
        tube(ankle, ankle+f3(5.f,i*.9f,-1.f), 2.9f, kBoots);
        tube(ankle, knee, 3.5f, kLegs);
        tube(knee, f3(-1.f, i*4.f, 34.f), 4.65f, kLegs);
    }
    tube(f3(-1.f,0.f,34.f), f3(lean,0.f,52.f), 8.3f, kTorso);
    tube(f3(lean,-6.8f,52.f), f3(lean,6.8f,52.f), 5.f, kTorso);
    tube(f3(lean-7.f,0.f,42.f), f3(lean-6.f,0.f,52.f), 4.9f, kPads);
    tube(f3(lean,0.f,56.f),f3(lean+2.f,0.f,64.9f),4.6f,kHead);
    if (X.team) tube(f3(lean+1.f,0.f,65.f), f3(lean+2.f,0.f,66.f),5.2f,kPads);
    float3 axis = f3(X.cp,0.f,-X.sp);
    float3 origin = f3(lean,-4.f,52.f);
    for (int i = -1; i <= 1; i += 2) {
        float3 elbow = f3(lean+(i>0?9.f:0.f),i*10.f,41.f-X.sp*5.f);
        float3 hand = origin+axis*(i>0?18.f:8.f)+f3(0.f,i*1.f,-2.f);
        tube(f3(lean,i*8.f,53.f),elbow,3.8f,kArms);
        tube(elbow,hand,2.85f,kArms);
        tube(hand,hand+axis*2.f,2.9f,kGloves);
    }
    tube(origin-axis*3.f,origin+axis*19.f,1.95f,kRifle);
    tube(origin+axis*18.f,origin+axis*30.f,.92f,kRifle);
    return best < kInf ? best : -1.f;
}

__device__ inline float3 pov_material(int team, int part, float3 p) {
    const float y = fabsf(p.y), z = p.z;
    const float3 dark = f3(.021f,.024f,.029f);
    const float3 canvas = team ? f3(.062f,.092f,.143f) : f3(.46f,.34f,.204f);
    const float3 web = team ? f3(.045f,.055f,.066f) : f3(.232f,.165f,.096f);
    float3 c = dark;
    if (part == kHead) {
        if (!team) c = f3(.068f,.047f,.033f);
        if (z>62.f && z<64.1f && p.x>5.f)
            c = team ? f3(.115f,.135f,.145f) : f3(.36f,.20f,.119f);
        else if (z<60.f) c = web;
    } else if (part == kTorso) {
        c = z<36.f || (y>4.f && y<6.f) || (z>40.f && z<42.f) ? dark :
            (z<51.f && y<7.f ? web : canvas);
        if (z>43.f && z<49.f && y<5.f) c = web * (y<.45f || fabsf(y-3.f)<.35f ? .5f:1.55f);
    } else if (part == kLegs) {
        c = team ? f3(.043f,.06f,.089f) : f3(.068f,.085f,.105f);
        if (z<9.f || (z>15.f && z<21.f && p.x>3.f)) c = dark;
        if (z>25.f && z<27.f) c = web;
    } else if (part == kArms) {
        c = canvas;
        if (!team) c = c * ((int(y*1.7f)%4 == 0 || int(z*1.7f)%4 == 0) ? .65f : 1.f);
        if (z>48.f && z<51.f && y>10.f) c = web;
        if (z<44.f && !team) c = f3(.33f,.175f,.105f);
    } else if (part == kPads) {
        c = web * (z>60.f ? 1.32f : 1.f);
        if (z<60.f && (y>3.7f || fabsf(z-46.f)<.65f || fabsf(z-39.f)<.8f)) c = web*.37f;
        if (z>63.f && z<65.f) c = dark;
    }
    // Body-locked fabric folds, independent of screen position and sample number.
    return c * (.98f + .08f*__sinf(z*2.7f + y*1.35f + p.x));
}
