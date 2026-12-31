// Compile with NVRTC, or define HOST_CHECK to exercise pixel math on CPU.
#ifdef HOST_CHECK
#include <algorithm>
#include <cmath>
using namespace std;
#define DEVICE
#define KERNEL extern "C"
#define INDEX int i=0; i<w*h; ++i
#else
#define DEVICE __device__
#define KERNEL extern "C" __global__
#define INDEX int i=blockIdx.x*blockDim.x+threadIdx.x; i<w*h; i+=blockDim.x*gridDim.x
#endif
using Byte = unsigned char;

struct Net {
    double offset, bias[8], out[8], mean[9], scale[9], weights[9][8];
    DEVICE double run(const double* f, int n) const {
        double z=offset;
        for(int j=0;j<8;j++){
            double s=bias[j];
            for(int k=0;k<n;k++) s+=(f[k]-mean[k])/scale[k]*weights[k][j];
            z+=out[j]*tanh(s);
        }
        return z;
    }
};


DEVICE double bound(double x,double lo,double hi){return x<lo?lo:x>hi?hi:x;}

KERNEL void match(const Byte* a,const Byte* b,int w,int h,int dir,Byte* disp,double* gap){
    for(INDEX){
        int x=i%w, y=i/w;
        if(x<2 || x>=w-2) continue;
        int best=7000, second=7000, choice=0;
        for(int k=0;k<=72;k++){
            int cost=0;
            for(int dy=-2;dy<=2;dy++){
                int row=min(h-1,max(0,y+dy))*w;
                for(int dx=-2;dx<=2;dx++){
                    int u=x+dx-dir*k;
                    u=u<0?u+w:u>=w?u-w:u;
                    cost+=abs(a[row+x+dx]-b[row+u]);
                }
            }
            if(cost<best){second=best;best=cost;choice=k;}
            else if(cost<second) second=cost;
        }
        disp[i]=choice;
        gap[i]=second/25.-best/25.;
    }
}

KERNEL void filter_score(const Byte* a,int w,int h,const Byte* left,const Byte* right,
                         const double* lg,const double* rg,const Net* nets,Byte* result){
    for(INDEX){
        result[i]=0;
        int x=i%w,y=i/w;
        if(x<74 || x>=w-74) continue;
        int d=left[i],j=i-d,diff=abs(d-right[j]);
            if(!d || diff>1 || !lg[i]) continue;
            double f[9]={log1p(lg[i]),log1p(rg[j]),double(diff),
                         double(abs(a[i]-a[i-4])),double(abs(a[i]-a[i-1]))};
            f[5]=nets[0].run(f,5);
            int n=6;
            for(int r=1;r<=6;r=(r==1?3:r*2)){
                int count=0;
                for(int v=max(0,y-r);v<=min(h-1,y+r);v++)
                    for(int u=x-r;u<=x+r;u++) count+=abs(d-left[v*w+u])<=1;
                f[n++]=double(count)/((2*r+1)*(2*r+1));
            }
            float score=1/(1+exp(-nets[1].run(f,9)/.9712787));
            if(score>=.95) result[i]=d;

    }
}

KERNEL void gate(const Byte* a,const Byte* d,int w,int h,const double* weights,
                     const double* projection,const double* mean,const double* scale,
                     const double* beta,double* result){
    for(INDEX){
        int x=i%w,y=i/w;
        if(x<2 || x>=w-2) continue;
        if(!d[i]) continue;
        double hidden[16]={}, f[75]={};
        int k=0;
        for(int v=y-2;v<=y+2;v++) for(int u=x-2;u<=x+2;u++,k++){
            if(v<0 || v>=h) continue;
            int j=v*w+u;
            if(!d[j]) continue;
            f[k]=bound((d[j]-d[i])/3.,-1.,1.);
            f[k+25]=1;
            f[k+50]=abs(a[j]-a[i])/255.;
        }
        for(int t=0;t<75;t++)
            for(int j=0;j<16;j++) hidden[j]+=f[t]*weights[16*t+j];
        double delta=0, logit=0;
        for(int j=0;j<16;j++){
            double z=max(hidden[j],0.);
            delta+=z*projection[j];
            logit+=(z-mean[j])/scale[j]*beta[j];
        }
        double proposal=bound(d[i]+bound(delta,-1.,1.),1.,72.);
        double shift=proposal-d[i];
        logit+=(shift-mean[16])/scale[16]*beta[16];
        logit+=(abs(shift)-mean[17])/scale[17]*beta[17];
        result[i]=logit+beta[18]>=0 ? proposal : d[i];
    }
}

