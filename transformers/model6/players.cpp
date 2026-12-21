// Bake original posed meshes with cs2.c's triangle, BVH and section writers.
// No external models, textures or game installation are involved.
#include <array>
#define main unused_compiler_entry
#include "tools/model_compiler.cpp"
#undef main

namespace avatar {
using V = std::array<float,3>;
V operator+(V a,V b) { for(int i=0;i<3;i++) a[i]+=b[i]; return a; }
V operator-(V a,V b) { for(int i=0;i<3;i++) a[i]-=b[i]; return a; }
V operator*(V a,float t) { for(auto& c:a) c*=t; return a; }
V cross3(V a,V b) { return {a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]}; }
V unit(V a) { return a*(1.f/std::hypot(a[0],a[1],a[2])); }

enum Cloth { rubber, boot, denim, navy, canvas, check, khaki, web, charcoal, knit, skin, glass, trim, steel };
const V palette[] = {
    {.016,.017,.021}, {.042,.038,.034}, {.096,.119,.14}, {.079,.115,.159},
    {.38,.30,.18}, {.53,.33,.18}, {.290,.232,.156}, {.095,.085,.064},
    {.070,.085,.098}, {.114,.078,.050}, {.36,.20,.12}, {.047,.084,.093},
    {.54,.48,.305}, {.12,.125,.13}
};

struct Body {
    std::vector<Tri> faces;
    void tri(V a,V b,V c,int m) {
        Tri t{};
        int j=0;
        for(V p:{a,b,c}) {
            std::copy(p.begin(),p.end(),t.v[j]);
            t.uv[j][0]=(p[0]+p[1])*.0625f;
            t.uv[j][1]=p[2]*.0625f;
            ++j;
        }
        t.mat=m;
        if(geom_normal(t.v,t.n,nullptr)) faces.push_back(t);
    }
    void quad(V a,V b,V c,V d,int m) { tri(a,b,c,m); tri(c,d,a,m); }
    // Closed, tapered rings for limbs and irregular clothing profiles.
    void loft(V a,V b,float x,float y,float endX,float endY,int m,int n=9) {
        V dir=unit(b-a), u=unit(cross3(std::abs(dir[1])<.9f?V{0,1,0}:V{0,0,1},dir));
        V v=cross3(dir,u);
        V lastA{},lastB{};
        for(int i=0;i<=n;++i) {
            float t=6.2831853f*i/n;
            V p=a+u*(x*cosf(t))+v*(y*sinf(t));
            V q=b+u*(endX*cosf(t))+v*(endY*sinf(t));
            if(i) {
                quad(lastA,p,q,lastB,m);
                tri(a,p,lastA,m); tri(b,lastB,q,m);
            }
            lastA=p; lastB=q;
        }
    }
    void box(V p,V r,int m) {
        for(int k=0;k<3;++k) {
            V u{},v{},w{};
            u[k]=r[k]; v[(k+1)%3]=r[(k+1)%3]; w[(k+2)%3]=r[(k+2)%3];
            for(float side:{-1.f,1.f}) {
                V q=p+w*side;
                quad(q-u-v,q+u-v,q+u+v,q-u+v,m);
            }
        }
    }

    Body(bool blue,int pose) {
        int fabric=blue?navy:check, vest=blue?charcoal:canvas, strap=blue?rubber:web;
        bool low=pose==31||pose==45||pose==46, jump=pose==32;
        bool run=(pose>=1&&pose<=30)||(pose>=37&&pose<=42)||pose==34;
        bool lateral=pose>=13&&pose<=24;
        float phase=(pose<=12?(pose-1)/12.f:(pose-13)%6/6.f)*6.2831853f;
        float stride=run?13.f*sinf(phase):0;
        if((pose>=19&&pose<=30)) stride=-stride;
        float z=low?-17.f:(run?-2.f+1.3f*cosf(2*phase):0);
        float lean=low?5.4f:run?4.f:2.55f;
        auto upper=[&](float x,float y,float h){return V{x+lean*(h-33.f)/21.f,y,h+z};};
        for(float s:{-1.f,1.f}) {
            float lift=jump?(s>0?14:7):run?std::max(0.f,s*cosf(phase)*8.f):0.f;
            V ankle={s*(4+(lateral?0:stride))-2,s*6.6f+(lateral?s*stride:0),4+lift};
            V knee={ankle[0]*.49f+(low?13.f:jump?12.f:run?5.5f:2.f),
                    s*(low?9.f:5.7f)+(lateral?s*stride*.48f:0),18+lift*.62f+(low?-4:0)};
            V hip={-1,s*4.2f,34+z};
            V foot=ankle+V{2.1f,0,-2.5f};
            box(foot,{5.1f,2.4f,1.3f},rubber);
            loft(foot,ankle+V{.3f,0,2},5.7,2.8,3.2,2.5,boot);
            loft(ankle,ankle+V{0,0,5},3.15,2.9,3.55,3.1,boot);
            int leg=blue?navy:denim;
            loft(ankle+V{0,0,3.7f},knee,3.4,3.3,4,3.65,leg);
            loft(knee+V{0,0,-1.3f},hip,4.2,3.9,5.3,4.4,leg);
            V pocket=knee*.44f+hip*.56f+V{0,3.7f*s,0};
            box(pocket,{3,1.1f,3.6f},leg);
            box(pocket+V{0,.4f*s,2.1f},{3.1f,1,1},blue?charcoal:web);
            if(blue) {
                box(knee+V{3,0,0},{1.4,2.7,2.6},charcoal);
                loft(knee+V{0,0,1},knee+V{0,0,2},4.4,4.1,4.4,4.1,rubber);
            }
        }
        loft(upper(0,0,30),upper(0,0,37),5.5,8,6.1,7.8,blue?navy:denim,12);
        loft(upper(0,0,35),upper(0,0,51),5.9,7.5,6.5,10,fabric,12);
        loft(upper(0,0,51),upper(0,0,56),6.5,10,4,6,fabric,12);
        loft(upper(0,0,34),upper(0,0,37),6.45,8.35,6.6,8.35,strap,14);
        loft(upper(0,0,38),upper(0,0,53),6.6,7.75,7.4,8.8,vest,12);
        loft(upper(-6,0,38),upper(-6.3,0,52.8),3.7,6.2,3.5,6.7,blue?charcoal:khaki,12);
        box(upper(-8.65,0,47),{.99,4.5,5.9},vest);
        box(upper(-8.3,0,39.5),{1.25,5.4,1.3},strap);
        loft(upper(-6.3,0,52.8),upper(-5.3,0,55),3.5,6.7,2.4,4.3,vest,12);
        for(float h:{42,45,48,51}) box(upper(-9.72,0,h),{.24,4.9,.45},blue?web:khaki);
        for(float s:{-1.f,1.f}) {
            box(upper(-6.9,5.25*s,46),{1.75,.91,7.7},strap);
            box(upper(-1,5.2*s,54),{5.5,1.25,1.55},strap);
            box(upper(5.4,4.8*s,49),{1.15,1.1,6.6},strap);
            box(upper(-1,s*7.7,36),{3,1.4,3.6},strap);
            box(upper(-1,s*8.6,37),{2.6,.65,1.2},blue?steel:khaki);
        }
        for(int j=-1;j<=1;++j) {
            box(upper(6,3.6*j,43),{2.6,1.6,3.9},blue?charcoal:khaki);
            box(upper(8.5,3.6*j,45),{.6,1.5,1.2},strap);
        }
        // Neck, hood, facial opening, stitched rim, and a distinct second silhouette.
        loft(upper(0,0,53),upper(0,0,60),5.6,5.25,4.1,4.2,blue?steel:web);
        V h=upper(1,0,62.3f);
        int cap=blue?charcoal:knit;
        loft(h+V{0,0,-5.7},h,3.65,3.2,5.1,4.25,cap,12);
        loft(h,h+V{-.4,0,4.5},5.1,4.25,4.6,4,cap,12);
        loft(h+V{-.4,0,4.5},h+V{-.7,0,6.3},4.6,4,2.75,2.5,cap,12);
        if(blue) {
            loft(h+V{-.6,0,.4},h+V{-.8,0,5},5.9,5.25,5.45,5,charcoal,12);
            loft(h+V{-.8,0,5},h+V{-1,0,7.3},5.45,5,3.1,2.7,charcoal,12);
            loft(h+V{-.6,0,.5},h+V{-.6,0,1.4},6,5.4,6,5.4,rubber,12);
            box(h+V{4.8,0,-.2},{.8,3.3,1.45},glass);
            for(float s:{-1.f,1.f}) box(h+V{-.9,4.5f*s,-.6},{1.9,1,2.8},rubber);
        } else {
            box(h+V{4.35,0,.2},{.78,2.67,.88},skin);
            for(float s:{-1.f,1.f}) box(h+V{5.15,1.45f*s,.38},{.1,.68,.28},rubber);
            box(h+V{4.3,0,-3.3},{.45,1.2,.35},rubber);
        }
        float tilt=pose>=43?(pose%2?.46f:-.46f):0.f;
        V axis={cosf(tilt),0,sinf(tilt)};
        V grip=upper(1,-4,52);
        for(float s:{-1.f,1.f}) {
            V shoulder=upper(-1,8.45*s,53), elbow=upper(s>0?9:-.2,10.4*s,41+tilt*7);
            loft(shoulder+V{0,0,-1},shoulder+V{.4f,0,2.5},4.25,4.12,3.4,3.25,fabric);
            loft(shoulder+V{.4f,0,2.5},shoulder+V{.7f,-.5f*s,3.75},3.4,3.25,1.9,1.75,fabric);
            V hand=grip+axis*(s>0?18:8)+V{0,s,-2.5};
            loft(shoulder+V{0,0,2.3},elbow,4.2,4.1,3.35,3.55,fabric);
            loft(elbow+V{0,0,-1.6},hand,3.25,3,2.25,2.15,blue?navy:skin);
            loft(elbow,elbow*.8f+shoulder*.2f,3.65,3.68,3.8,3.7,blue?charcoal:canvas);
            loft(hand*.75f+elbow*.25f,hand,2.9,2.7,2.5,2.4,boot);
            box(hand,{2.6,2.1,2.3},charcoal);
            if(blue) {
                box(shoulder+V{1,3.7f*s,-3},{2.1,.4,1.65},web);
                box(shoulder+V{1,4.15f*s,-3},{1.4,.15,.44},trim);
            }
        }
        // Generic held silhouette baked into the pose.
        loft(grip-axis*4,grip+axis*19,1.9,1.5,1.7,1.4,rubber,6);
        loft(grip+axis*19,grip+axis*29,.93,.87,.7,.66,steel,6);
        if(pose==CS2_POSE_DEATH) {
            for(auto& t:faces) {
                for(auto& q:t.v) {float x=q[0]; q[0]=-q[2]; q[2]=std::max(.2f,10.f+x);}
                geom_normal(t.v,t.n,nullptr);
            }
        }
    }
};
}

int main(int argc,char** argv) {
    if(argc!=2) return 1;
    Pack pack;
    CS2ModelPackHeader hdr{};
    hdr.magic=CS2_MDL_MAGIC; hdr.version=CS2_MDL_VERSION;
    hdr.num_models=CS2_NUM_MODELS; hdr.tex_size=CS2_TEX_SIZE;
    constexpr int size=CS2_TEX_SIZE;
    std::vector<unsigned char> texture(2*size*size*4);
    for(int layer=0;layer<2;layer++) for(int y=0;y<size;y++) for(int x=0;x<size;x++) {
        float plaid=(x%72<14 || y%72<14)?.69f:1.f;
        float fold=.93f+.048f*sinf(y*.14f+2*sinf(.047f*x))+.018f*cosf(x*.09f+y*.19f);
        int p=4*((layer*size+y)*size+x);
        for(int c=0;c<3;c++) texture[p+c]=255*fold*(layer?plaid:1.f);
        texture[p+3]=255;
    }
    for(auto color:avatar::palette) {
        CS2Material m{};
        std::copy(color.begin(),color.end(),m.base_color);
        m.base_color[3]=m.uv_scale[0]=m.uv_scale[1]=1;
        m.tex_layer=pack.materials.size()==avatar::check?1:0;
        m.tex_layer2=m.pbr_layer=-1;
        m.roughness=pack.materials.size()==avatar::glass?.25f:.84f;
        pack.materials.push_back(m);
    }
    for(int team=0;team<2;team++) for(int pose=0;pose<CS2_CHAR_POSES;pose++) {
        avatar::Body body(team,pose);
        auto& d=hdr.models[cs2_char_slot(team,pose)];
        d.attach_fwd[0]=d.attach_left[1]=d.attach_up[2]=1;
        add_model(pack,d,body.faces,nullptr);
    }
    // Reserve the fixed-size file slots with shared geometry. The body-only
    // renderer excludes these slots before upload and never instances them.
    for(int i=2*CS2_CHAR_POSES;i<CS2_NUM_MODELS;i++) hdr.models[i]=hdr.models[0];
    hdr.total_nodes=pack.nodes.size(); hdr.total_tris=pack.tris.size();
    hdr.num_materials=pack.materials.size(); hdr.num_textures=2;
    write_sections(argv[1],hdr,{
        {pack.nodes.data(),pack.nodes.size()*sizeof(CS2BVHNode),&hdr.off_nodes},
        {pack.tris.data(),pack.tris.size()*sizeof(CS2TriGeom),&hdr.off_tris},
        {pack.attrs.data(),pack.attrs.size()*sizeof(CS2VisTriAttr),&hdr.off_attrs},
        {pack.materials.data(),pack.materials.size()*sizeof(CS2Material),&hdr.off_materials},
        {texture.data(),texture.size(),&hdr.off_textures},{nullptr,0,&hdr.off_pbr_textures}});
    printf("%u slots, %d body slots, %u triangles, %u nodes\n",hdr.num_models,2*CS2_CHAR_POSES,hdr.total_tris,hdr.total_nodes);
}
