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
// One workgroup per vertex, one lane per output neuron. Every invocation
// reaches the shared-memory barriers, including lanes outside the layer width.
shared float a_mem[64], b_mem[64], residual[32], mean_h, inv_h;
void normalize32(int lane) {
    barrier();
    if(lane==0){
        float sum=0.; for(int k=0;k<32;k++)sum+=a_mem[k];
        mean_h=sum/32.;
        float sq=0.;for(int k=0;k<32;k++){float d=a_mem[k]-mean_h;sq+=d*d;}
        inv_h=inversesqrt(sq/32.+1e-5);
    }
    barrier();
}
void encode(int i,int lane) {
    if(lane==0){
        float sq=0.,n=0.;
        for(int j=0;j<p.count;j++){sq+=dot(s[j].grad.xyz,s[j].grad.xyz);n+=target[j].w;}
        float inv_rms=inversesqrt(max(sq/max(3.*n,1.),1e-24));
        vec3 g=10.*tanh(s[i].grad.xyz*inv_rms*.1);
        vec3 last=10.*tanh(s[i].last_grad.xyz*inv_rms*.1);
        vec3 update=10.*tanh(s[i].last_update.xyz/exp(log_scale.xyz)*.1);
        for(int k=0;k<3;k++){a_mem[k]=g[k];a_mem[3+k]=last[k];a_mem[6+k]=update[k];}
    }
    barrier();
    if(lane<32){
        float x=w(384+lane); for(int k=0;k<9;k++)x+=a_mem[k]*w(k*32+lane);
        b_mem[lane]=act(x);
    }
    barrier();
    if(lane<32){
        float x=w(1440+lane);for(int k=0;k<32;k++)x+=b_mem[k]*w(416+k*32+lane);
        a_mem[lane]=x;s[i].h0[lane]=x;
    }
    normalize32(lane);
    if(lane<32)s[i].v[lane]=(a_mem[lane]-mean_h)*inv_h*w(1472+lane)+w(1504+lane);
}
bool linked(int c,int j) {
    uint mask=floatBitsToUint(capsule[2*p.capsules+c][j/32]);
    return (mask & (1u<<uint(j%32)))!=0u;
}
void restrict_group(int c,int lane) {
    if(lane>=32)return;
    float sum=0., n=0.;
    for(int i=0;i<p.count;i++)if(group_of[i]==c){sum+=round(s[i].v[lane]*4096.)/4096.;n++;}
    restriction[c*32+lane]=sum/max(n,1.);
}
void coarse(int c,int lane,bool first) {
    if(lane<32){
        float x=0.,count=0.;
        for(int j=0;j<p.clusters;j++)if(linked(c,j)){
            x+=first?restriction[j*32+lane]:coarse_hidden[j*32+lane];count++;
        }
        a_mem[lane]=x/max(count,1.);
    }
    barrier();
    if(lane<32){
        int base=first?9160:10216;float x=w(base+1024+lane);
        for(int k=0;k<32;k++)x+=a_mem[k]*w(base+k*32+lane);
        if(first)coarse_hidden[c*32+lane]=act(x);else correction[c*32+lane]=x;
    }
}
void direction(int i,int lane) {
    if(lane<32){
        float sum=0.,n=0.;
        for(int j=0;j<p.count;j++)if(i==j || lengths[i*64+j]>0.){sum+=s[j].v[lane];n++;}
        b_mem[lane]=sum/n;
    }
    barrier();
    if(lane<32){
        float x=s[i].h0[lane]+correction[group_of[i]*32+lane]+w(2560+lane);
        for(int k=0;k<32;k++)x+=b_mem[k]*w(1536+k*32+lane);
        residual[lane]=x;a_mem[lane]=x;
    }
    normalize32(lane);
    float mid=w(4640+lane);
    for(int k=0;k<32;k++)mid+=(a_mem[k]-mean_h)*inv_h*w(2592+k*64+lane);
    b_mem[lane]=gelu(mid);
    barrier();
    if(lane<32){
        float x=residual[lane]+w(6752+lane);
        for(int k=0;k<64;k++)x+=b_mem[k]*w(4704+k*32+lane);
        a_mem[lane]=x;
    }
    normalize32(lane);
    if(lane<32){b_mem[lane]=(a_mem[lane]-mean_h)*inv_h;s[i].h[lane]=b_mem[lane];}
    barrier();
    if(lane<32){
        float x=w(7808+lane);for(int k=0;k<32;k++)x+=b_mem[k]*w(6784+k*32+lane);
        a_mem[lane]=act(x);
    }
    barrier();
    if(lane==0){
        vec3 d=vec3(w(7968),w(7969),w(7970));
        for(int k=0;k<32;k++){int j=7840+4*k;d+=a_mem[k]*vec3(w(j),w(j+1),w(j+2));}
        s[i].direction=vec4(tanh(d),0.);
    }
}
void scale_head(int lane) {
    if(lane<32){
        float x=0.;for(int j=0;j<p.count;j++)x+=s[j].h[lane];
        a_mem[lane]=round(x*4096.)/(4096.*float(p.count));
    }
    barrier();
    if(lane<32){float x=w(8996+lane);for(int k=0;k<32;k++)x+=a_mem[k]*w(7972+k*32+lane);b_mem[lane]=act(x);}
    barrier();
    if(lane==0){
        vec3 z=vec3(w(9156),w(9157),w(9158));
        for(int k=0;k<32;k++){int j=9028+4*k;z+=b_mem[k]*vec3(w(j),w(j+1),w(j+2));}
        log_scale.xyz=clamp(log_scale.xyz+2.*tanh(z*.5)-1.,vec3(-11.5),vec3(.5));
    }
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
    int lane=int(gl_LocalInvocationID.x), group=int(gl_WorkGroupID.x);
    switch(p.pass_id){
        case 0:
            if(lane<p.count)predict(lane);
            if(lane<2*p.capsules)imageStore(deformation,ivec2(lane,1),capsule[lane]);
            break;
        case 1:if(lane<p.count)gradient(lane);break;
        case 2:encode(group,lane);break;
        case 3:restrict_group(group,lane);break;
        case 4:coarse(group,lane,true);break;
        case 5:coarse(group,lane,false);break;
        case 6:direction(group,lane);break;
        case 7:scale_head(lane);break;
        case 8:if(lane<p.count)accept_step(lane);break;
    }
}

