/* Хранение прогресса: браузер, а внутри Claude ещё и личная часть базы */
const $=(s,r=document)=>r.querySelector(s),$$=(s,r=document)=>[...r.querySelectorAll(s)],M=$('#m');
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pl=(n,a,b,c)=>n+' '+(n%10==1&&n%100!=11?a:n%10>1&&n%10<5&&(n%100<10||n%100>20)?b:c);
const day=(d=new Date())=>d.getFullYear()+'-'+String(d.getMonth()+1).padStart(2,'0')+'-'+String(d.getDate()).padStart(2,'0'),plus=n=>{const d=new Date();d.setDate(d.getDate()+n);return day(d)};
const shuf=a=>{a=[...a];for(let i=a.length-1;i>0;i--){const j=Math.random()*(i+1)|0;[a[i],a[j]]=[a[j],a[i]]}return a};
let tt;const toast=s=>{const t=$('#toast');t.textContent=s;t.hidden=false;clearTimeout(tt);tt=setTimeout(()=>t.hidden=true,3600)};

/* ---------- хранение ---------- */
/* История каждого человека лежит отдельно: свой ключ на профиль и на аккаунт Claude.
   Владелец и приглашённые участники хранят её ещё и в личной части базы, остальные только в своём браузере. */
const S={};let db=null,base='',ready=false,cloud=null,dirty=new Set,busy=false,ft,docs0=null,lsOK=true;
const rd=k=>{try{return localStorage.getItem(k)}catch(e){return null}},wr=(k,v)=>{try{localStorage.setItem(k,v);return true}catch(e){return false}};
let PR={cur:'',list:[]},ACC=rd('zhcourse-acc')||'';try{PR=Object.assign(PR,JSON.parse(rd('zhcourse-people')||'{}'))}catch(e){}
const LS=()=>'zhcourse'+ACC+(PR.cur?'-'+PR.cur:''),who=()=>PR.list.find(p=>p.id==PR.cur)?.name||'';
const load=()=>{for(const k in S)delete S[k];try{Object.assign(S,JSON.parse(rd(LS())||'{}'))}catch(e){}};load();
const G=d=>S[d]||(S[d]={});let dev=rd('zhcourse-dev')||G('local').dev?.v||Math.random().toString(36).slice(2,7);wr('zhcourse-dev',dev);
const keep=()=>{lsOK=wr(LS(),JSON.stringify(S))};
const put=(d,k,v)=>{G(d)[k]={...v,ts:Date.now()};if(d!='local')dirty.add(d);keep();clearTimeout(ft);if(ready&&cloud!==false)ft=setTimeout(flush,900);window.ACCT?.changed();stat()};
const stText=()=>window.ACCT?.text()||(ready&&cloud?(dirty.size?'Сохраняю…':'Прогресс сохранён в твоём аккаунте Claude'):lsOK?'Прогресс хранится в этом браузере':'Браузер не даёт сохранять прогресс');
const stat=()=>{const t=(who()?who()+'. ':'')+stText();for(const s of[$('#sync'),$('#sync2')])if(s)s.textContent=t;const x=$('#sync3');if(x)x.textContent=window.ACCT?.more()||(ready&&cloud?'История видна только тебе и откроется на любом устройстве, где выполнен вход в этот аккаунт.':'История останется здесь, пока не очищены данные браузера. Раз в неделю сохраняй код: с ним можно продолжить на телефоне или другом компьютере.')};
const did=d=>(PR.cur?PR.cur+'~':'')+d,mine=id=>PR.cur?(id.startsWith(PR.cur+'~')?id.slice(PR.cur.length+1):null):id.includes('~')?null:id;
async function flush(){if(!ready||busy||cloud===false)return;busy=true;for(const d of[...dirty]){dirty.delete(d);try{await db.doc(base+'/'+did(d)).set({j:JSON.stringify(G(d))});cloud=true}catch(e){if(['invalid_argument','not_granted','revoked','capability_disabled','capability_removed'].includes(e?.code)){cloud=false;break}dirty.add(d);clearTimeout(ft);ft=setTimeout(flush,20000);break}}busy=false;stat();if(dirty.size&&cloud!==false){clearTimeout(ft);ft=setTimeout(flush,3000)}}
function merge(d,m){const L=G(d);let ch=false;for(const k in m)if(!L[k]||(m[k].ts||0)>(L[k].ts||0)){L[k]=m[k];ch=true}for(const k in L)if(!m[k]||(L[k].ts||0)>(m[k].ts||0))dirty.add(d);return ch}
/* данные из базы для текущего профиля */
function fromDb(){let ch=false;const seen=new Set;docs0.forEach(x=>{const d=mine(x.id);if(d==null)return;seen.add(d);cloud??=true;try{ch=merge(d,JSON.parse(x.data().j))||ch}catch(e){}});if(ready)for(const k in S)if(k!='local'&&!seen.has(k)&&Object.keys(S[k]).length)dirty.add(k);keep();if(ready&&dirty.size&&cloud!==false){clearTimeout(ft);ft=setTimeout(flush,1200)}return ch}
async function person(id){if(ready&&cloud!==false)await flush();clearTimeout(ft);PR.cur=id;wr('zhcourse-people',JSON.stringify(PR));dirty.clear();load();if(docs0)fromDb();stat()}
const pid=n=>{let h=5381;for(const c of n.trim().toLowerCase())h=(h*33^c.codePointAt(0))>>>0;return'p'+h.toString(36)};
/* перенос: код или файл */
const b64=u=>{let r='';for(let i=0;i<u.length;i+=32768)r+=String.fromCharCode(...u.subarray(i,i+32768));return btoa(r)},pipe=async(u,t)=>new Uint8Array(await new Response(new Blob([u]).stream().pipeThrough(t)).arrayBuffer());
async function pack0(){const o={v:1,name:who(),s:{}};for(const k in S)if(k!='local')o.s[k]=S[k];const u=new TextEncoder().encode(JSON.stringify(o));return window.CompressionStream?'ZH1.'+b64(await pipe(u,new CompressionStream('gzip'))):'ZH0.'+b64(u)}
async function unpack(t){t=t.replace(/\s+/g,'');const m=t.match(/^ZH([01])\.([A-Za-z0-9+\/=]+)$/);if(!m)throw 0;let u=Uint8Array.from(atob(m[2]),c=>c.charCodeAt(0));if(m[1]=='1')u=await pipe(u,new DecompressionStream('gzip'));const o=JSON.parse(new TextDecoder().decode(u)),R={};if(o.v!==1||typeof o.s!='object')throw 0;
 for(const d in o.s){if(!/^(set|done|srs|pr|wr|log|q|own)$/.test(d))continue;R[d]={};for(const k in o.s[d]){const x=o.s[d][k],y={};if(!x||typeof x!='object'||k.length>120)continue;for(const f in x){const v=x[f];if(!/^\w{1,4}$/.test(f))continue;if(typeof v=='number'&&isFinite(v))y[f]=v;else if(d=='draft'&&(f=='t'||f=='f')&&typeof v=='string')y[f]=v.slice(0,15000);else if(f=='x'&&Array.isArray(v))y.x=v.slice(0,6).map(q=>String(q??'').slice(0,500));else if(typeof v=='string'&&/^[\w.-]{0,40}$/.test(v))y[f]=v}y.ts=Math.min(+y.ts||0,Date.now());if('st'in y)y.st=Math.max(0,Math.min(3,y.st|0));if(d=='own'&&!y.x)continue;R[d][k]=y}}return R}
async function restore(t){const R=await unpack(t);let n=0;for(const d in R){merge(d,R[d]);n+=Object.keys(R[d]).length;dirty.add(d)}keep();if(ready&&cloud!==false)flush();window.ACCT?.changed();stat();return n}
const use=async n=>{try{return await window.claude?.use?.(n)}catch(e){return null}};
let T=null,AI=null,DI=null,onLine=null;
use('tts').then(t=>{if(t){T=t;t.onLine?.(x=>onLine?.(x.id))}});use('sample').then(s=>{if(s){AI=s;document.body.classList.add('hc')}});
use('dictation').then(d=>{if(d){DI=d;document.body.classList.add('hd');d.onFinal(({text})=>{const t=$('#tx');if(t)t.value=(t.value+' '+text).trim()})}});
