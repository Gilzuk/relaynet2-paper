// Single shared TDD opportunity, one complete code block per scheduling epoch.
// All exogenous draws are generated before any scheduling rule is run.
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>
using namespace std;
const int U=32,Q=2*U,T=3500,D=20,H=T+D,TEST=20000;
string prof[]={"mixed","noise","interference","persistent","reliable"};
double wt[2][5]={{.35,.05,.15,.10,.35},{.15,.25,.35,.20,.05}};
unsigned char samples[5][4][TEST];
struct Rate {double a=0,b=0;}; // first ACK, second success after a NACK (unconditional)
Rate dev[5][3];
void load(string k){
 for(int p=0;p<5;p++){
  string path="../device/results/";
  ifstream file(path+"test_"+k+"_"+prof[p]+".bin",ios::binary);
  file.read((char*)samples[p],sizeof(samples[p])); assert(file);
  ifstream cal(path+"dev_"+k+"_"+prof[p]+".bin",ios::binary);
  unsigned char d[4][8000]; cal.read((char*)d,sizeof(d));assert(cal);
  for(int j=0;j<3;j++){
   Rate v{};
   for(int i=6000;i<8000;i++){
    if(d[j][i]&1)v.a+=1./2000;else if(d[j][i]&4)v.b+=1./2000;
   }
   dev[p][j]=v;
  }
 }
}
struct Job{int t,i;int outcome=-1;double retry=0;};
struct State{int actual,delayed,idx;double tie;};
State states[H][Q];
int arrivals[2],edge_count;
void trace(int seed,double offered,int lag){
 mt19937 gen(seed);
 uniform_real_distribution<double> u(0,1);
 int prev[Q]={}; arrivals[0]=arrivals[1]=edge_count=0;
 for(int t=0;t<H;t++)for(int i=0;i<Q;i++){
  double refresh=u(gen),v=u(gen),arrival=u(gen),tie=u(gen);
  int row=uniform_int_distribution<int>(0,TEST-1)(gen);
  if(!t||refresh<.2){
   int p=0;while(p<4 && v>=wt[i%2][p]){v-=wt[i%2][p];p++;}prev[i]=p;
  }
  int idx=t<T && arrival<offered/Q?row:-1;
  states[t][i]={prev[i],t<lag?-1:states[t-lag][i].actual,idx,tie};
  if(idx>=0){arrivals[i/U]++;edge_count+=i%2;}
 }
}
struct Rule{string name;int scheduler;bool rescue,aware;};
Rule rules[]={{"EDF",0,0,0},{"device",0,1,0},{"schedule",1,0,0},
              {"separate",1,1,0},{"coordinated",1,1,1},{"PF",2,1,1},
              {"MLWDF",3,1,1},{"greedy",4,1,1},{"roundrobin",5,1,0},
              {"weighted",6,1,1},{"price",7,1,1},{"priceBlind",7,1,0},{"guarded",8,1,1},{"guardBlind",8,1,0}};
void run(Rule r,int lag){
 Rate table[Q][6];
 for(int i=0;i<Q;i++)for(int j=-1;j<5;j++){
  double known=j<0?0:pow(.8,lag);
  Rate v;
  for(int p=0;p<5;p++){
    int mode=(i<U && r.aware)?(r.scheduler>=7?2:1):0;
    auto z=dev[p][mode];
    double w=(1-known)*wt[i%2][p]+known*(j==p);
    v.a+=w*z.a;v.b+=w*z.b;
  }
  table[i][j+1]=v;
 }
 array<deque<Job>,Q> queue;
 double avg[Q],ageSum=0;
 fill(avg,avg+Q,.01);
 int served[U]={},ok[2]={},edge=0,retries=0,slots=0,expired=0,bad=0,rr=0;
 vector<int> delay;
 for(int t=0;t<H;t++){
  int pick=-1;double high=-1;
  for(int i=0;i<Q;i++){
   auto &s=states[t][i];auto &buf=queue[i];
   while(!buf.empty() && t-buf.front().t>=D){buf.pop_front();expired++;}
   if(s.idx>=0)buf.push_back({t,s.idx});
   avg[i]*=.99;
   if(buf.empty())continue;
   const auto &j=buf.front();auto v=table[i][s.delayed+1];
   int a=1+t-j.t;
   double rate=j.outcome>=0?j.retry:v.a;
   double score=0;
   switch(r.scheduler){
    case 0:score=a;break;
    case 8: case 6: case 7: case 1:
      if(j.outcome<0 && a<D)rate=(v.a+v.b)/(2-v.a);
      score=(1.+2.*a/D)*rate*((r.scheduler>=6 && i>=U)?(r.scheduler==8?1.5:1.15):1.);break;
    case 2:score=rate/(avg[i]+.001);break;
    case 3:score=a*rate/(avg[i]+.001);break;
    case 4:score=rate;break;
    case 5:score=Q-(i-rr+Q)%Q;break;
   }
   score+=1e-9*s.tie;
   if(score>high){high=score;pick=i;}
  }
  if(pick<0)continue;
  rr=(pick+1)%Q;
  int i=pick;
  auto &j=queue[i].front(); auto s=states[t][i]; slots++;
  bool success=false;
  if(j.outcome<0){
    int o=samples[s.actual][(r.rescue && i<U)?(r.scheduler>=7?2:1):0][j.i];
    if(!(o&1)){
      Rate v=table[i][s.delayed+1];
      j.retry=v.b/max(1e-10,1-v.a);
      j.outcome=o;
      continue;
    }
    success=(o&2);
  }else{retries++;success=(j.outcome&4);}
  if(success){
   int a=t-j.t+1;assert(a<=D);
   ok[i/U]++;edge+=i%2;avg[i]+=.01;served[i%U]++;
   ageSum+=a;delay.push_back(a);
  }else bad++;
  queue[i].pop_front();
 }
 int n=arrivals[0]+arrivals[1],m=ok[0]+ok[1];
 assert(n==expired+bad+m && slots<=H && m);
 double sq=0;for(int x:served)sq+=x*x;
 sort(delay.begin(),delay.end());
 cout<<r.name<<","<<n<<","<<m<<","<<retries<<","<<expired<<","<<bad<<","<<slots<<","
     <<100.*m/n<<","<<100.*retries/n<<","<<100.*retries/m<<","<<100.*expired/n<<","
     <<100.*ok[0]/arrivals[0]<<","<<100.*ok[1]/arrivals[1]<<","<<100.*edge/edge_count<<","
     <<m*1.*m/(U*sq)<<","<<ageSum/m<<","<<delay[ceil(.95*m)-1]<<"\n";
}
int main(int argc,char** argv){
 bool fresh=argc>1,check=fresh && string(argv[1])=="guard";
 cout<<"code,load,lag,trial,policy,arrivals,delivered,retries,expired,failed,slots,delivery_pct,retries_per100,retries_per100_delivered,expired_pct,dl_pct,ul_pct,edge_pct,jain,delay,p95\n";
 cout.precision(10);
 for(string k:{"rc","nb"}){
  load(k);
  for(double l:{.45,.75,.95})for(int lag:{1,5})for(int trial=0;trial<40;trial++){
   if(check && l<.95)continue;
   trace((check?113235:fresh?90235:71235)+trial,l,lag);
   for(Rule r:rules){if((!fresh && r.scheduler>5)||(!check && r.scheduler>7)||(check && r.scheduler<7))continue;cout<<k<<","<<l<<","<<lag<<","<<trial<<",";run(r,lag);}
  }
 }
}
