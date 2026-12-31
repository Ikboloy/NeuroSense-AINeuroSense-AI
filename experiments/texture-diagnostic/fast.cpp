#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
using Byte = unsigned char;

struct Net {
    double offset, bias[8], out[8], mean[9], scale[9], weights[9][8];
    double run(const double* f, int n) const {
        double z=offset;
        for(int j=0;j<8;j++){
            double s=bias[j];
            for(int k=0;k<n;k++) s+=(f[k]-mean[k])/scale[k]*weights[k][j];
            z+=out[j]*tanh(s);
        }
        return z;
    }
};

// A left cost at x also serves the right match at x-k.
// Only interior centers are consumed by the 74-column ROI and support windows.
extern "C" void stereo(const Byte* a, const Byte* b, int w, int h,
                       const Net* nets, Byte* result){
    vector<Byte> left(w*h), right(w*h);
    vector<double> lg(w*h), rg(w*h);
    #pragma omp parallel
    {
        vector<short> best(2*w), second(2*w), col(w), padded(5*(w+72));
        #pragma omp for
        for(int y=0;y<h;y++){
            fill(best.begin(),best.end(),7000);
            fill(second.begin(),second.end(),7000);
            int rows[5];
            for(int j=0;j<5;j++){
                rows[j]=clamp(y+j-2,0,h-1)*w;
                for(int x=-72;x<w;x++)
                    padded[j*(w+72)+72+x]=b[rows[j]+(x+w)%w];
            }
            for(int k=0;k<=72;k++){
                fill(col.begin(),col.end(),0);
                for(int j=0;j<5;j++){
                    auto p=padded.data()+j*(w+72)+72-k;
                    #pragma omp simd
                    for(int x=0;x<w;x++) col[x]+=abs(a[rows[j]+x]-p[x]);
                }
                auto update=[&](int start,int offset, Byte* d){
                    #pragma omp simd
                    for(int x=start;x<w-2;x++){
                        int i=x+offset;
                        short cost=col[x-2]+col[x-1]+col[x]+col[x+1]+col[x+2];
                        int q=i-(offset ? w : 0);
                        d[q]=cost<best[i]?Byte(k):d[q];
                        second[i]=min(second[i],max(best[i],cost));
                        best[i]=min(best[i],cost);
                    }
                };
                update(68,0,left.data()+y*w);
                update(k+2,w-k,right.data()+y*w);
            }
            for(int x=0;x<w;x++){
                lg[y*w+x]=second[x]/25.-best[x]/25.;
                rg[y*w+x]=second[w+x]/25.-best[w+x]/25.;
            }
        }
        #pragma omp for
        for(int y=0;y<h;y++) for(int x=74;x<w-74;x++){
            int i=y*w+x,d=left[i],j=i-d,diff=abs(d-right[j]);
            if(!d || diff>1 || !lg[i]) continue;
            double f[9]={log1p(lg[i]),log1p(rg[j]),double(diff),
                         double(abs(a[i]-a[i-4])),double(abs(a[i]-a[i-1]))};
            f[5]=nets[0].run(f,5);
            int n=6;
            for(int r:{1,3,6}){
                int count=0;
                for(int v=max(0,y-r);v<=min(h-1,y+r);v++)
                    for(int u=x-r;u<=x+r;u++) count+=abs(d-left[v*w+u])<=1;
                f[n++]=double(count)/((2*r+1)*(2*r+1));
            }
            float score=1/(1+exp(-nets[1].run(f,9)/.9712787));
            if(score>=.95) result[i]=d;
        }
    }
}

extern "C" void gate(const Byte* a,const Byte* d,int w,int h,const double* weights,
                     const double* projection,const double* mean,const double* scale,
                     const double* beta,double* result){
    #pragma omp parallel for
    for(int y=0;y<h;y++) for(int x=2;x<w-2;x++){
        int i=y*w+x;
        if(!d[i]) continue;
        double hidden[16]={}, f[75]={};
        int k=0;
        for(int v=y-2;v<=y+2;v++) for(int u=x-2;u<=x+2;u++,k++){
            if(v<0 || v>=h) continue;
            int j=v*w+u;
            if(!d[j]) continue;
            f[k]=clamp((d[j]-d[i])/3.,-1.,1.);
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
        double proposal=clamp(d[i]+clamp(delta,-1.,1.),1.,72.);
        double shift=proposal-d[i];
        logit+=(shift-mean[16])/scale[16]*beta[16];
        logit+=(abs(shift)-mean[17])/scale[17]*beta[17];
        result[i]=logit+beta[18]>=0 ? proposal : d[i];
    }
}

