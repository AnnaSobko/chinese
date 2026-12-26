/* Проверка произношения. Всё считается в браузере.
   1) звуки: маленькая модель распознавания (sherpa-onnx, zipformer 3.3M, WenetSpeech, Apache 2.0) оценивает,
      насколько запись похожа на нужные звуки и насколько на типичные ошибки;
   2) тон: высота голоса (автокорреляция) сравнивается с записью диктора. */
(function(G){
const SR=16000,NB=80;let ort=null,E,D,J,TOK,base='m/';
/* ---------- признаки: как в Kaldi, 80 полос ---------- */
const N=512,W=400,H=160,win=new Float64Array(W),mel=[];
for(let i=0;i<W;i++)win[i]=Math.pow(.5-.5*Math.cos(2*Math.PI*i/(W-1)),.85);
{const m=f=>1127*Math.log(1+f/700),lo=m(20),hi=m(SR/2-400),d=(hi-lo)/(NB+1);
 for(let b=0;b<NB;b++){const l=lo+b*d,c=l+d,r=c+d,a=[];for(let i=0;i<N/2;i++){const x=m(SR/N*i);if(x>l&&x<r)a.push([i,x<=c?(x-l)/(c-l):(r-x)/(r-c)])}mel.push(a)}}
const cs=new Float64Array(N/2),sn=new Float64Array(N/2);for(let i=0;i<N/2;i++){cs[i]=Math.cos(2*Math.PI*i/N);sn[i]=Math.sin(2*Math.PI*i/N)}
function fft(re,im){for(let i=1,j=0;i<N;i++){let b=N>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}
 for(let L=2;L<=N;L<<=1){const h=L>>1,s=N/L;for(let i=0;i<N;i+=L)for(let k=0;k<h;k++){const c=cs[k*s],q=-sn[k*s],a=i+k,b=a+h,x=re[b]*c-im[b]*q,y=re[b]*q+im[b]*c;re[b]=re[a]-x;im[b]=im[a]-y;re[a]+=x;im[a]+=y}}}
const EPS=Math.log(1.1920929e-7);
function fbank(x){const n=Math.floor((x.length+H/2)/H),out=new Float32Array(n*NB),fr=new Float64Array(W),re=new Float64Array(N),im=new Float64Array(N),L=x.length;
 for(let f=0;f<n;f++){const st=H*f+H/2-W/2;let s=0;for(let i=0;i<W;i++){let k=st+i;while(k<0||k>=L){k=k<0?-k-1:2*L-1-k}fr[i]=x[k];s+=fr[i]}s/=W;for(let i=0;i<W;i++)fr[i]-=s;
  for(let i=W-1;i>0;i--)fr[i]-=.97*fr[i-1];fr[0]-=.97*fr[0];re.fill(0);im.fill(0);for(let i=0;i<W;i++)re[i]=fr[i]*win[i];fft(re,im);
  for(let b=0;b<NB;b++){let e=0;for(const[i,w]of mel[b])e+=w*(re[i]*re[i]+im[i]*im[i]);out[f*NB+b]=e>1.1920929e-7?Math.log(e):EPS}}
 return{n,d:out}}
/* ---------- модель ---------- */
let ld=null;
function init(b,onp){if(b)base=b;return ld||(ld=(async()=>{ort=G.ort;ort.env.wasm.numThreads=1;ort.env.wasm.simd=true;ort.env.logLevel='error';if(!ort.env.wasm.wasmPaths)ort.env.wasm.wasmPaths=new URL(base,G.location?.href||'file:///').href;
 const get=async n=>{const r=await fetch(base+n);if(!r.ok)throw Error(n);const j=await r.json();return typeof j.b=='string'?Uint8Array.from(atob(j.b),c=>c.charCodeAt(0)):j};
 TOK=await get('tok.json');onp?.(.1);const[e,d,j]=await Promise.all(['encoder.json','decoder.json','joiner.json'].map(get));onp?.(.5);
 const o={executionProviders:['wasm']};E=await ort.InferenceSession.create(e,o);D=await ort.InferenceSession.create(d,o);J=await ort.InferenceSession.create(j,o);onp?.(1);return true})().catch(e=>{ld=null;throw e}))}
/* формы начального состояния кодировщика */
const L6=[64,32,16,8,16,32],K6=[15,15,7,7,7,15],HD=[4,4,4,8,4,4];
function states(meta){const s={};for(const[n,dims,t]of meta)s[n]=new ort.Tensor(t,t=='int64'?new BigInt64Array(dims.reduce((a,b)=>a*b,1)):new Float32Array(dims.reduce((a,b)=>a*b,1)),dims);return s}
let META=null;
async function encode(x){if(!META)META=await fetch(base+'st.json').then(r=>r.json());
 const p=Math.round(SR*.35),y=new Float32Array(x.length+p*3);y.set(x,p);const F=fbank(y),n=Math.ceil(Math.max(1,F.n-45)/32)+1,X=new Float32Array((45+32*n)*NB).fill(EPS);X.set(F.d.subarray(0,Math.min(F.d.length,X.length)));
 let st=states(META);const out=[];let dm=320;for(let i=0;i<n;i++){const r=await E.run({x:new ort.Tensor('float32',X.slice(i*32*NB,(i*32+45)*NB),[1,45,NB]),...st});st={};for(const k in r)if(k!='encoder_out')st[k.slice(4)]=r[k];const o=r.encoder_out;dm=o.dims[2];out.push(o.data)}
 const T=out.reduce((a,b)=>a+b.length/dm,0),Z=new Float32Array(T*dm);let q=0;for(const a of out){Z.set(a,q);q+=a.length}return{T,dm,d:Z}}
const DC=new Map;
async function decs(cs){const nd=cs.filter(c=>!DC.has(c));if(nd.length){const y=new BigInt64Array(nd.length*2);nd.forEach((c,i)=>{const[a,b]=c.split(',');y[i*2]=BigInt(a);y[i*2+1]=BigInt(b)});const r=(await D.run({y:new ort.Tensor('int64',y,[nd.length,2])})).decoder_out;nd.forEach((c,i)=>DC.set(c,r.data.slice(i*r.dims[1],(i+1)*r.dims[1])))}}
/* логарифмы вероятностей для каждого контекста: [T][V] */
class Lat{constructor(h){this.h=h;this.t=new Map}
 async need(cs){cs=[...new Set(cs)].filter(c=>!this.t.has(c));if(!cs.length)return;await decs(cs);const{T,dm,d}=this.h;
  for(let s=0;s<cs.length;s+=24){const g=cs.slice(s,s+24),n=g.length,a=new Float32Array(T*n*dm),b=new Float32Array(T*n*dm);for(let t=0;t<T;t++)for(let c=0;c<n;c++){a.set(d.subarray(t*dm,(t+1)*dm),(t*n+c)*dm);b.set(DC.get(g[c]),(t*n+c)*dm)}
   const r=(await J.run({encoder_out:new ort.Tensor('float32',a,[T*n,dm]),decoder_out:new ort.Tensor('float32',b,[T*n,dm])})).logit,V=r.dims[1];
   for(let c=0;c<n;c++){const o=new Float32Array(T*V);for(let t=0;t<T;t++){const k=(t*n+c)*V;let m=-1e9;for(let v=0;v<V;v++)if(r.data[k+v]>m)m=r.data[k+v];let z=0;for(let v=0;v<V;v++)z+=Math.exp(r.data[k+v]-m);z=m+Math.log(z);for(let v=0;v<V;v++)o[t*V+v]=r.data[k+v]-z}this.t.set(g[c],{V,o})}}}
 ctx(ids){const r=['-1,0'];let a=-1,b=0;for(const y of ids){a=b;b=y;r.push(a+','+b)}return r}
 score(ids,path){const cs=this.ctx(ids).map(c=>this.t.get(c)),U=ids.length,T=this.h.T;let a=new Float64Array(U+1).fill(-1e9);a[0]=0;const bt=path?[]:null;
  for(let t=0;t<T;t++){const b=new Float64Array(U+1),z=path?new Uint8Array(U+1):0;for(let u=0;u<=U;u++){const s=a[u]+cs[u].o[t*cs[u].V];if(!u){b[0]=s;continue}const e=a[u-1]+cs[u-1].o[t*cs[u-1].V+ids[u-1]];if(path){b[u]=Math.max(s,e);z[u]=e>s?1:0}else{const m=Math.max(s,e);b[u]=m+Math.log(Math.exp(s-m)+Math.exp(e-m))}}a=b;if(path)bt.push(z)}
  if(!path)return a[U];const at=[];let u=U;for(let t=T-1;t>=0&&u>0;t--)if(bt[t][u]){at[u-1]=t;u--}return at}
 async greedy(){let a=-1,b=0;const r=[];for(let t=0;t<this.h.T;t++){const c=a+','+b;await this.need([c]);const{V,o}=this.t.get(c);let m=0;for(let v=1;v<V;v++)if(o[t*V+v]>o[t*V+m])m=v;if(m>2){r.push([m,t]);a=b;b=m}}return r}}
/* ---------- слоги ---------- */
const INI=['zh','ch','sh','b','p','m','f','d','t','n','l','g','k','h','j','q','x','r','z','c','s','y','w'];
const MK={a:'āáǎà',e:'ēéěè',i:'īíǐì',o:'ōóǒò',u:'ūúǔù','ü':'ǖǘǚǜ'};
function parse(s){s=s.toLowerCase();const fr=s.endsWith('*');if(fr)s=s.slice(0,-1);let t=5;for(const v in MK)for(let i=0;i<4;i++)if(s.includes(MK[v][i])){t=i+1;s=s.replace(MK[v][i],v)}const i=INI.find(x=>s.startsWith(x))||'';const y={i,f:s.slice(i.length),t};if(fr)y.fr=1;return y}
function mark(f,t){if(t==5||!t)return f;const k=f.includes('a')?'a':f.includes('e')?'e':f.includes('ou')?'o':[...f].reverse().find(c=>'iouü'.includes(c));if(!k)return f;const p=k=='a'||k=='e'||f.includes('ou')?f.indexOf(k):f.lastIndexOf(k);return f.slice(0,p)+MK[k][t-1]+f.slice(p+1)}
const show=y=>(y.i=='j'||y.i=='q'||y.i=='x'||y.i=='y')?y.i+mark(y.f,y.t).replace('ü','u'):y.i+mark(y.f,y.t);
function ids(y){if(y.i=='sh'&&y.f=='ei'&&!y.v)return[...ids({...y,v:1}),...ids({...y,f:'ui',v:1})];const f=y.f;if(y.i&&TOK[y.i]==null)return null;const o=[];for(const t of y.t==5?[5,1,4,2,3]:y.fr?[1,2,4]:y.sd?[2,3]:[y.t]){const k=TOK[mark(f,t)];if(k!=null)o.push([...(y.i?[TOK[y.i]]:[]),k])}return o.length?o:null}
const AI=[['b','p'],['d','t'],['g','k'],['j','q'],['zh','ch'],['z','c'],['zh','z'],['ch','c'],['sh','s'],['x','sh'],['x','s'],['j','zh'],['q','ch'],['h','k'],['l','r'],['r','sh'],['r','zh'],['j','x'],['q','x'],['n','l'],['h','f'],['w','h'],['c','s'],['z','s'],['j','z'],['q','c'],['m','n']];
const AF=[['an','ang'],['en','eng'],['in','ing'],['ian','iang'],['uan','uang'],['un','ong'],['ou','uo'],['e','o'],['e','a'],['ei','ai'],['ie','ian'],['u','ü'],['i','ü'],['e','i'],['ao','ou'],['ui','ei'],['iu','iao'],['ian','ie'],['uo','u'],['en','an'],['ün','un'],['üe','ie']];
const SYL=new Set;function setSyl(a){a.forEach(s=>SYL.add(s))}
const norm=y=>(y.i+y.f).replace(/^([jqxy])ü/,'$1u');
function alts(y){const r=[],add=(k,z)=>{if((!SYL.size||SYL.has(norm(z)))&&ids(z))r.push({k,y:z,id:ids(z)[0]})};
 for(const[a,b]of AI){if(y.i==a)add('i',{...y,i:b});if(y.i==b)add('i',{...y,i:a})}
 const jf='jqxy'.includes(y.i)&&y.i?y.f.replace(/^u/,'ü'):y.f;
 for(const[a,b]of AF)for(const[p,q]of[[a,b],[b,a]])if(jf==p){let z=q;if('jqxy'.includes(y.i)&&y.i){if(q[0]=='u')continue;z=q.replace('ü','u')}add('f',{...y,f:z})}
 if(y.t!=5&&!y.fr)for(let t=1;t<5;t++)if(t!=y.t&&!(y.sd&&t==3))add('t',{...y,t,sd:0});return r}
/* соседние третьи тоны */
function sand(S){S=S.map(s=>({...s}));for(let i=S.length-2;i>=0;i--)if(S[i].t==3&&S[i+1].t==3){S[i].t=2;S[i].sd=1}return S}
async function sounds(x,syl){const lat=new Lat(await encode(x)),S=sand(syl.map(parse));
 let best=S.map(y=>ids(y)[0]);const vars=S.map(ids);
 /* лёгкий тон и 3+3: берём вариант, который модель слышит лучше */
 for(let i=0;i<S.length;i++)if(vars[i].length>1){const c=vars[i].map(v=>{const b=[...best];b[i]=v;return b.flat()});for(const q of c)await lat.need(lat.ctx(q));let m=0,mv=-1e9;c.forEach((q,k)=>{const s=lat.score(q);if(s>mv){mv=s;m=k}});best[i]=vars[i][m]}
 const base=best.flat(),CU=S.map(y=>({...y})),cur=[...best],R=S.map(y=>({y,i:1,f:1,t:1,alt:{}}));await lat.need(lat.ctx(base));const T=lat.score(base);let C=T;
 /* жадно подбираем, что прозвучало на самом деле: до четырёх замен */
 const sub=(i,id)=>{const b=[...cur];b[i]=id;return b.flat()};
 for(let n=0;n<4;n++){const q=[];CU.forEach((y,i)=>{alts(y).forEach(z=>{if(!(y.done||'').includes(z.k))q.push([i,z,sub(i,z.id)])})});if(!q.length)break;await lat.need(q.flatMap(x=>lat.ctx(x[2])));let m=null,mv=C+.25;for(const x of q){const v=lat.score(x[2]);if(v>mv){mv=v;m=x}}if(!m)break;const[i,z]=m;CU[i]={...z.y,done:(CU[i].done||'')+z.k};cur[i]=z.id;C=mv}
 /* каждую часть слога сравниваем с нужной, когда остальные стоят как прозвучали */
 for(let i=0;i<S.length;i++)for(const k of'ift'){if(k=='t'&&(S[i].t==5||S[i].fr))continue;const want={...CU[i],[k]:S[i][k],sd:k=='t'?S[i].sd:CU[i].sd},w=ids(want);if(!w)continue;const A=[...alts(want).filter(z=>z.k==k),...(CU[i][k]!=S[i][k]?[{k,y:CU[i],id:cur[i]}]:[])],q=[...w,...A.map(z=>z.id)].map(d=>sub(i,d));await lat.need(q.flatMap(x=>lat.ctx(x)));const sc=q.map(x=>lat.score(x)),t0=Math.max(...sc.slice(0,w.length)),o=sc.slice(w.length);if(!o.length)continue;let e=0,mi=0;const u=new Set;o.forEach((v,j)=>{const nm=show(A[j].y);if(!u.has(nm)){u.add(nm);e+=Math.exp(Math.min(30,v-t0))}if(v>o[mi])mi=j});R[i][k]=1/(1+e);R[i].alt[k]=A[mi].y}
 const tg=base;
 const g=await lat.greedy(),inv={};for(const k in TOK)inv[TOK[k]]=k;const at=lat.score(tg,true);const free=g.map(q=>inv[q[0]]).join(' ');
 await lat.need(lat.ctx(g.map(q=>q[0])));const FS=g.length?lat.score(g.map(q=>q[0])):-1e9;
 return{R,T,free,gap:(FS-T)/tg.length,at,n:tg.length,frames:lat.h.T,heard:g.length}}
/* ---------- высота голоса ---------- */
function f0(x){const hop=160,wn=640,mn=40,mx=230,o=[],e=[];const n=Math.floor((x.length-wn-mx)/hop);let pk=0;
 for(let f=0;f<n;f++){let s=0;for(let i=0;i<wn;i++)s+=x[f*hop+i]**2;e.push(Math.sqrt(s/wn));pk=Math.max(pk,e[f])}
 for(let f=0;f<n;f++){if(e[f]<pk*.06||e[f]<.003){o.push(0);continue}const p=f*hop,d=new Float64Array(mx+1);let run=0,b=0,bv=1;
  for(let l=1;l<=mx;l++){let s=0;for(let i=0;i<wn;i+=2){const q=x[p+i]-x[p+i+l];s+=q*q}run+=s;d[l]=run?s*l/run:1}
  for(let l=mn;l<mx;l++)if(d[l]<.18){while(l+1<mx&&d[l+1]<d[l])l++;b=l;bv=d[l];break}
  if(!b){for(let l=mn;l<mx;l++)if(d[l]<bv){bv=d[l];b=l}if(bv>.42)b=0}
  if(b>1&&b<mx){const a=d[b-1],c=d[b+1],q=(a-c)/(2*(a-2*d[b]+c)||1);o.push(SR/(b+Math.max(-.5,Math.min(.5,q))))}else o.push(0)}
 /* убираем скачки на октаву и одиночные кадры */
 const v=o.filter(z=>z).sort((a,b)=>a-b),md=v[v.length>>1]||0;for(let i=0;i<o.length;i++)if(o[i]){if(o[i]>md*1.75&&(!i||!o[i-1]||o[i]>o[i-1]*1.5))o[i]/=2;else if(o[i]<md*.45)o[i]*=2}
 {const sg=[];let a=-1;for(let i=0;i<=o.length;i++){const br=i==o.length||!o[i]||(a>=0&&i>a&&Math.abs(12*Math.log2(o[i]/o[i-1]))>6);if(a>=0&&br){sg.push([a,i]);a=-1}if(i<o.length&&o[i]&&a<0)a=i}for(let j=1;j<sg.length;j++){const[p,q]=[sg[j-1],sg[j]];if(p[1]!=q[0])continue;const d=12*Math.log2(o[q[0]]/o[p[1]-1]);if(Math.abs(d)>9&&Math.abs(d)<15){const sm=p[1]-p[0]<q[1]-q[0]?p:q,up=(sm==p)==(d>0);for(let i=sm[0];i<sm[1];i++)o[i]*=up?2:.5}}}
 for(let i=1;i<o.length-1;i++)if(o[i]&&!o[i-1]&&!o[i+1])o[i]=0;const m=o.slice();for(let i=2;i<o.length-2;i++){const w=[m[i-2],m[i-1],m[i],m[i+1],m[i+2]].filter(z=>z).sort((a,b)=>a-b);if(m[i]&&w.length>2)o[i]=w[w.length>>1]}
 return{f:o,md,e}}
const st=(f,r)=>12*Math.log2(f/r);
/* контур в полутонах от медианы, обрезан по голосу, k точек; null там, где голоса нет */
function contour(x,k=60){const{f,md}=f0(x);let a=f.findIndex(z=>z),b=f.length-1;while(b>a&&!f[b])b--;if(a<0||b-a<5)return null;const o=[];for(let i=0;i<k;i++){const p=a+(b-a)*i/(k-1),q=Math.round(p);o.push(f[q]?st(f[q],md):null)}return{p:o,md,a,b,len:(b-a)/100}}
/* какой тон в отдельном слоге: признаки формы + логистическая регрессия (обучена на живых записях) */
let TM=null;
function feat(c,ref){const p=c.p.filter(z=>z!=null),n=p.length;if(n<8)return null;const av=(a,b)=>{const s=p.slice(Math.floor(a*n),Math.max(Math.floor(a*n)+1,Math.floor(b*n)));return s.reduce((x,y)=>x+y,0)/s.length};
 const q=[av(.05,.2),av(.2,.35),av(.35,.5),av(.5,.65),av(.65,.8),av(.8,.95)],m=q.reduce((x,y)=>x+y,0)/6,off=ref?st(c.md,ref):0;
 const mi=Math.min(...q),ma=Math.max(...q);return[...q.map(z=>(z-m)/5),(m+off)/5,(ma-mi)/6,q.indexOf(mi)/5,q.indexOf(ma)/5,(q[5]-q[0])/6,(c.len-.4)*2,1]}
function tone1(c,ref){if(!TM||!c)return null;const x=feat(c,ref);if(!x)return null;const z=TM.map(w=>w.reduce((s,a,i)=>s+a*x[i],0)),m=Math.max(...z),e=z.map(a=>Math.exp(a-m)),s=e.reduce((a,b)=>a+b,0);return e.map(a=>a/s)}
function trim(x){const h=160,n=Math.floor(x.length/h),e=[];for(let i=0;i<n;i++){let s=0;for(let j=0;j<h;j++)s+=x[i*h+j]**2;e.push(Math.sqrt(s/h))}const s=[...e].sort((a,b)=>a-b),nf=s[Math.floor(n*.1)]||0,pk=s[n-1]||0,th=Math.max(nf*2.6,pk*.045,.0025);let a=e.findIndex((z,i)=>z>th&&e[i+1]>th),b=n-1;while(b>a&&!(e[b]>th&&e[b-1]>th))b--;if(a<0||pk<.006)return null;return{x:x.slice(Math.max(0,(a-6)*h),Math.min(x.length,(b+8)*h)),pk,nf,len:(b-a)/100}}
function level(x){let m=0;for(const v of x)m=Math.max(m,Math.abs(v));const g=m?Math.min(12,.6/m):1;return g==1?x:x.map(v=>v*g)}
G.Pron={init,sounds,f0,contour,feat,tone1,trim,level,parse,show,sand,mark,fbank,setSyl,setTone:m=>TM=m,get ready(){return!!J}};
})(typeof window!='undefined'?window:globalThis);
