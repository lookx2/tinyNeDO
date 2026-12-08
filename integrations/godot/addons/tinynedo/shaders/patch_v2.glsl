#[compute]
#version 450
// Tiny-NeDO v2 for one small connected cloth patch (up to 64 simulation vertices).
// The packed checkpoint offsets, GNN, coarse correction and scale head follow
// shaders/slang/tiny_nedo_v2.slang. Physics here is a spring cage with capsule contact.
layout(local_size_x=64) in;
layout(push_constant, std430) uniform Params {
    int pass_id, count, clusters, capsules;
    float dt, reset_state, pad0, pad1;
    vec4 acceleration;
} p;
layout(set=0,binding=0,std430) readonly buffer Weights { uint bits[]; };
struct Vertex {
    vec4 position, previous, prediction, grad, last_grad, last_update, direction;
    float h0[32], v[32], h[32];
};
layout(set=0,binding=1,std430) buffer States { Vertex s[]; };
// Topology is fixed for this mesh. Each edge stores its rest length, or zero if absent.
layout(set=0,binding=2,std430) readonly buffer Graph {
    int group_of[64]; float lengths[4096];
};
layout(set=0,binding=3,std430) readonly buffer Frame { vec4 target[64]; vec4 capsule[]; };
layout(set=0,binding=4,std430) buffer Coarse {
    vec4 log_scale; float restriction[64*32], coarse_hidden[64*32], correction[64*32];
};
layout(set=0,binding=5,rgba32f) uniform writeonly image2D deformation;
float w(int i) { vec2 pair=unpackHalf2x16(bits[i/2]); return (i%2==0)?pair.x:pair.y; }
float act(float x) {return x/(1.+exp(-clamp(x,-20.,20.)));}
float gelu(float x) {
    float a=abs(x*.70710678), t=1./(1.+.3275911*a);
    float poly=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t;
    return .5*x*(1.+sign(x)*(1.-poly*exp(-a*a)));
}
float mean32(float a[32]) {float m=0.; for(int k=0;k<32;k++) m+=a[k]; return m/32.;}
float inv_std(float a[32],float m) {
    float v=0.; for(int k=0;k<32;k++){float d=a[k]-m; v+=d*d;}
    return inversesqrt(v/32.+1e-5);
}
vec3 project_body(vec3 v) {
    for(int c=0;c<p.capsules;c++) {
        vec4 a=capsule[2*c], b=capsule[2*c+1]; vec3 ab=b.xyz-a.xyz;
        float t=clamp(dot(v-a.xyz,ab)/max(dot(ab,ab),1e-8),0.,1.);
        vec3 d=v-(a.xyz+ab*t); float len=length(d);
        v+=d/max(len,1e-6)*max(mix(a.w,b.w,t)-len,0.);
    }
    return v;
}
void predict(int i) {
    vec3 x=s[i].position.xyz, prev=s[i].previous.xyz;
    if(p.reset_state>.5){x=target[i].xyz; prev=x;}
    vec3 y=x+(x-prev)*exp(-6.*p.dt)+p.acceleration.xyz*p.dt*p.dt;
    vec3 next=(target[i].w==0.)?target[i].xyz:project_body(y);
    s[i].prediction=vec4(y,0.); s[i].previous=vec4(x,0.); s[i].position=vec4(next,0.);
    s[i].last_grad=vec4(0.); s[i].last_update=vec4(0.);
    if(i==0) log_scale=vec4(log(.003));
}
void gradient(int i) {
    vec3 x=s[i].position.xyz;
    vec3 g=.0025/(p.dt*p.dt)*(x-s[i].prediction.xyz)+1.8*(x-target[i].xyz);
    for(int j=0;j<p.count;j++){
        float rest=lengths[i*64+j];
        if(rest<=0.) continue;
        vec3 d=x-s[j].position.xyz;
        g+=22.*(1.-rest/max(length(d),1e-6))*d;
    }
    s[i].grad=vec4(g*target[i].w,0.);
}
void encode(int i) {
    float sq=0., n=0.;
    for(int j=0;j<p.count;j++) {sq+=dot(s[j].grad.xyz,s[j].grad.xyz); n+=target[j].w;}
    float inv_rms=inversesqrt(max(sq/max(3.*n,1.),1e-24));
    vec3 a=10.*tanh(s[i].grad.xyz*inv_rms*.1);
    vec3 b=10.*tanh(s[i].last_grad.xyz*inv_rms*.1);
    vec3 c=10.*tanh(s[i].last_update.xyz/exp(log_scale.xyz)*.1);
    float f[9]=float[9](a.x,a.y,a.z,b.x,b.y,b.z,c.x,c.y,c.z);
    float h1[32],h0[32];
    for(int o=0;o<32;o++){float v=w(384+o);for(int k=0;k<9;k++)v+=f[k]*w(k*32+o);h1[o]=act(v);}
    for(int o=0;o<32;o++){float v=w(1440+o);for(int k=0;k<32;k++)v+=h1[k]*w(416+k*32+o);h0[o]=v;}
    float m=mean32(h0), inv=inv_std(h0,m);
    for(int o=0;o<32;o++){s[i].h0[o]=h0[o];s[i].v[o]=(h0[o]-m)*inv*w(1472+o)+w(1504+o);}
}
// Each cluster contains consecutive vertices of a connected chain. A negative
// graph entry in the padding after the length matrix is unnecessary: derive the
// coarse graph once on the host and pass it after the capsule array as bit masks.
bool linked(int i,int j) {
    uint mask=floatBitsToUint(capsule[2*p.capsules+i][j/32]);
    return (mask & (1u<<uint(j%32)))!=0u;
}
void restrict_group(int c) {
    for(int o=0;o<32;o++){
        float sum=0., n=0.;
        for(int i=0;i<p.count;i++) if(group_of[i]==c){sum+=round(s[i].v[o]*4096.)/4096.;n++;}
        restriction[c*32+o]=sum/max(n,1.);
    }
}
void coarse(int c,bool first) {
    float h[32]; for(int k=0;k<32;k++) h[k]=0.;
    float n=0.;
    for(int j=0;j<p.clusters;j++) if(linked(c,j)){
        for(int k=0;k<32;k++) h[k]+=first?restriction[j*32+k]:coarse_hidden[j*32+k];
        n++;
    }
    for(int o=0;o<32;o++){int base=first?9160:10216;float a=w(base+1024+o);
        for(int k=0;k<32;k++) a+=h[k]/max(n,1.)*w(base+k*32+o);
        if(first) coarse_hidden[c*32+o]=act(a);else correction[c*32+o]=a;
    }
}
void direction(int i) {
    float neigh[32], r[32], mid[64], ho[32], dh[32];
    for(int k=0;k<32;k++) neigh[k]=0.;
    float n=0.;
    for(int j=0;j<p.count;j++) if(i==j || lengths[i*64+j]>0.){
        for(int k=0;k<32;k++)neigh[k]+=s[j].v[k];n++;
    }
    for(int o=0;o<32;o++){float a=s[i].h0[o]+correction[group_of[i]*32+o]+w(2560+o);
        for(int k=0;k<32;k++)a+=neigh[k]/n*w(1536+k*32+o);r[o]=a;}
    float m=mean32(r), inv=inv_std(r,m);
    for(int o=0;o<64;o++){float a=w(4640+o);for(int k=0;k<32;k++)a+=(r[k]-m)*inv*w(2592+k*64+o);mid[o]=gelu(a);}
    for(int o=0;o<32;o++){float a=r[o]+w(6752+o);for(int k=0;k<64;k++)a+=mid[k]*w(4704+k*32+o);ho[o]=a;}
    m=mean32(ho);inv=inv_std(ho,m);
    for(int k=0;k<32;k++){ho[k]=(ho[k]-m)*inv;s[i].h[k]=ho[k];}
    for(int o=0;o<32;o++){float a=w(7808+o);for(int k=0;k<32;k++)a+=ho[k]*w(6784+k*32+o);dh[o]=act(a);}
    vec3 d=vec3(w(7968),w(7969),w(7970));
    for(int k=0;k<32;k++){int a=7840+k*4;d+=dh[k]*vec3(w(a),w(a+1),w(a+2));}
    s[i].direction=vec4(tanh(d),0.);
}
void scale_head() {
    float h[32], sh[32];
    for(int k=0;k<32;k++){float a=0.;for(int j=0;j<p.count;j++)a+=s[j].h[k];h[k]=round(a*4096.)/(4096.*float(p.count));}
    for(int o=0;o<32;o++){float a=w(8996+o);for(int k=0;k<32;k++)a+=h[k]*w(7972+k*32+o);sh[o]=act(a);}
    vec3 z=vec3(w(9156),w(9157),w(9158));
    for(int k=0;k<32;k++){int a=9028+k*4;z+=sh[k]*vec3(w(a),w(a+1),w(a+2));}
    log_scale.xyz=clamp(log_scale.xyz+2.*tanh(z*.5)-1.,vec3(-11.5),vec3(.5));
}
void accept_step(int i) {
    vec3 x=s[i].position.xyz, next=target[i].xyz;
    if(target[i].w>0.){
        next=project_body(x+exp(log_scale.xyz)*s[i].direction.xyz);
        vec3 offset=next-target[i].xyz; next=target[i].xyz+offset*min(1.,.14/max(length(offset),1e-6));
    }
    s[i].last_update=vec4(next-x,0.); s[i].last_grad=s[i].grad; s[i].position=vec4(next,0.);
    imageStore(deformation,ivec2(i,0),vec4(next-target[i].xyz,1.));
}
void main(){
    int i=int(gl_GlobalInvocationID.x);
    if(i>=p.count)return;
    switch(p.pass_id){
        case 0:predict(i);break;
        case 1:gradient(i);break;
        case 2:encode(i);break;
        case 3:if(i<p.clusters)restrict_group(i);break;
        case 4:if(i<p.clusters)coarse(i,true);break;
        case 5:if(i<p.clusters)coarse(i,false);break;
        case 6:direction(i);break;
        case 7:if(i==0)scale_head();break;
        case 8:accept_step(i);break;
    }
}

