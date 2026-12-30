/* One flat group. Complex arrays are interleaved doubles. Unknown QPSK interferer.
   Three hard assignment / least-squares updates with fourfold pilot weight. */
#include <complex.h>
#include <math.h>
typedef double complex z;
static inline double mag(z a){return creal(a)*creal(a)+cimag(a)*cimag(a);}
void refine(int n,int p,int d,z *pilot,z *y,double *noise,z *out){
 const double s=0.7071067811865475244;
 z Q[]={s+I*s,s-I*s,-s+I*s,-s-I*s};
 for(int b=0;b<n;b++,pilot+=p,y+=d,out+=d){
   z h=0,u=0;
   for(int j=0;j<p;j++)h+=pilot[j]/p;
   double v=0;
   for(int j=0;j<p;j++){z a=pilot[j]-h;v+=mag(a)/(p-1);u-=a*a*a*a;}
   z g=sqrt(fmax(v-noise[b],.04*v))*cexp(I*carg(u)*.25);
   for(int r=0;r<4;r++){
     z center[16];
     for(int i=0;i<16;i++)center[i]=h*Q[i/4]+g*Q[i%4];
     z a=0,c=0,w=0;
     for(int j=0;j<d;j++){
       double best=1e100,dist[4];int pick=0;
       for(int i=0;i<4;i++){
         double m=1e100;
         for(int l=0;l<4;l++){
           double e=mag(y[j]-center[4*i+l]);
           if(e<m)m=e;
           if(e<best){best=e;pick=4*i+l;}
         }
         dist[i]=m;
       }
       if(r==3){
         double re=fmin(dist[2],dist[3])-fmin(dist[0],dist[1]);
         double im=fmin(dist[1],dist[3])-fmin(dist[0],dist[2]);
         out[j]=(re+I*im)/noise[b];
       } else {
         a+=conj(Q[pick/4])*y[j];c+=conj(Q[pick%4])*y[j];w+=conj(Q[pick/4])*Q[pick%4];
       }
     }
     if(r==3)break;
     for(int j=0;j<p;j++){
       int pick=0;double best=1e100;
       for(int i=0;i<4;i++){double e=mag(pilot[j]-h-g*Q[i]);if(e<best){best=e;pick=i;}}
       a+=4.*pilot[j];c+=4.*conj(Q[pick])*pilot[j];w+=4.*Q[pick];
     }
     double m=4*p+d,det=m*m-mag(w);
     if(det>1e-6){h=(m*a-w*c)/det;g=(m*c-conj(w)*a)/det;}
   }
 }
}
