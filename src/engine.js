// ---- Vocal analysis engine (pure functions, no DOM) ----
const NOTE_KO=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];
const noteName=m=>{const r=Math.round(m);return NOTE_KO[((r%12)+12)%12]+(Math.floor(r/12)-1)};
const median=a=>{if(!a.length)return NaN;const s=[...a].sort((x,y)=>x-y),h=s.length>>1;return s.length%2?s[h]:(s[h-1]+s[h])/2};
const mean=a=>a.reduce((x,y)=>x+y,0)/(a.length||1);
const sd=a=>{const m=mean(a);return Math.sqrt(mean(a.map(x=>(x-m)**2)))};
const pct=(a,p)=>{const s=[...a].sort((x,y)=>x-y);return s[Math.min(s.length-1,Math.max(0,Math.floor(p*(s.length-1))))]};
const wrapC=c=>((c+50)%100+100)%100-50;

function downsample(x,sr){
  const f=Math.max(1,Math.round(sr/16000)),n=Math.floor(x.length/f),y=new Float32Array(n);
  for(let i=0;i<n;i++){let s=0;for(let k=0;k<f;k++)s+=x[i*f+k];y[i]=s/f}
  return{y,sr:sr/f};
}

function fft(re,im){
  const n=re.length;
  for(let i=1,j=0;i<n;i++){let b=n>>1;for(;j&b;b>>=1)j^=b;j^=b;if(i<j){[re[i],re[j]]=[re[j],re[i]];[im[i],im[j]]=[im[j],im[i]]}}
  for(let len=2;len<=n;len<<=1){const a=-2*Math.PI/len,wr=Math.cos(a),wi=Math.sin(a);
    for(let i=0;i<n;i+=len){let cr=1,ci=0;for(let j=0;j<len/2;j++){const k=i+j+len/2,tr=re[k]*cr-im[k]*ci,ti=re[k]*ci+im[k]*cr;
      re[k]=re[i+j]-tr;im[k]=im[i+j]-ti;re[i+j]+=tr;im[i+j]+=ti;const t=cr*wr-ci*wi;ci=cr*wi+ci*wr;cr=t}}}
}

// YIN on one frame. returns {f0, ap} (ap = aperiodicity 0..1)
function yin(buf,off,W,sr,fmin,fmax,d){
  const tmin=Math.floor(sr/fmax),tmax=Math.min(Math.ceil(sr/fmin),W-1);
  d[0]=1;let run=0,best=-1;
  for(let t=1;t<=tmax;t++){let s=0;for(let i=0;i<W-tmax;i++){const v=buf[off+i]-buf[off+i+t];s+=v*v}
    run+=s;d[t]=run?s*t/run:1}
  for(let t=tmin;t<=tmax;t++){if(d[t]<0.15){while(t+1<=tmax&&d[t+1]<d[t])t++;best=t;break}}
  if(best<0){let m=1e9;for(let t=tmin;t<=tmax;t++)if(d[t]<m){m=d[t];best=t}}
  const a=d[best-1]??d[best],b=d[best],c=d[best+1]??d[best],den=a-2*b+c;
  const shift=den?0.5*(a-c)/den:0;
  return{f0:sr/(best+Math.max(-1,Math.min(1,shift))),ap:Math.max(0,Math.min(1,b))};
}

// Step 1: frame-level tracking. Chunked so the UI can show progress.
async function track(x,srIn,onProg){
  const{y,sr}=downsample(x,srIn);
  const W=Math.round(sr*0.04),hop=Math.round(sr*0.01),N=Math.floor((y.length-W-sr/60)/hop);
  const d=new Float32Array(W),frames=[];
  const NF=1024,re=new Float32Array(NF),im=new Float32Array(NF),win=new Float32Array(NF).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(NF-1)));
  for(let k=0;k<N;k++){
    const off=k*hop;let e=0;for(let i=0;i<W;i++)e+=y[off+i]**2;
    const db=10*Math.log10(e/W+1e-12);
    const fr={t:off/sr+W/(2*sr),db,f0:0,ap:1};
    if(db>-60){const r=yin(y,off,W,sr,70,1100,d);fr.f0=r.f0;fr.ap=r.ap;
      if(k%3===0&&off+NF<=y.length){ // spectrum for timbre
        for(let i=0;i<NF;i++){re[i]=y[off+i]*win[i];im[i]=0}fft(re,im);
        const mag=new Float32Array(NF/2);for(let i=0;i<NF/2;i++)mag[i]=Math.hypot(re[i],im[i]);fr.spec=mag}}
    frames.push(fr);
    if(k%400===0){onProg&&onProg(k/N);await new Promise(r=>setTimeout(r,0))}
  }
  // voicing: loud enough relative to the recording, periodic enough
  const loud=frames.map(f=>f.db).sort((a,b)=>b-a)[Math.floor(frames.length*0.05)]??-20;
  for(const f of frames)f.v=f.f0>0&&f.ap<0.3&&f.db>loud-35;
  // remove octave jumps: compare with local median
  const mid=frames.map(f=>f.v?69+12*Math.log2(f.f0/440):NaN);
  for(let i=0;i<frames.length;i++){if(!frames[i].v)continue;const w=[];
    for(let j=Math.max(0,i-7);j<=Math.min(frames.length-1,i+7);j++)if(!isNaN(mid[j]))w.push(mid[j]);
    const m=median(w);let v=mid[i];while(v-m>8)v-=12;while(m-v>8)v+=12;frames[i].m=v}
  // isolated voiced blips -> unvoiced
  for(let i=0;i<frames.length;i++)if(frames[i].v){let n=0;for(let j=i-3;j<=i+3;j++)if(frames[j]?.v)n++;if(n<4)frames[i].v=false}
  return{frames,sr,hop:hop/sr,nf:NF};
}

// Step 2: notes = stable stretches of pitch
function segment(fr){
  const segs=[];let cur=null;
  for(let i=0;i<fr.length;i++){const f=fr[i];
    if(f.v&&cur&&Math.abs(f.m-fr[i-1].m)<0.35&&Math.abs(f.m-median(cur.ms.slice(-8)))<0.5){cur.ms.push(f.m);cur.i1=i}
    else{if(cur&&cur.ms.length>=12)segs.push(cur);cur=f.v?{i0:i,i1:i,ms:[f.m]}:null}}
  if(cur&&cur.ms.length>=12)segs.push(cur);
  return segs;
}

function analyze(T){
  const{frames:fr,hop,sr,nf}=T,V=fr.filter(f=>f.v);
  if(V.length<50)return{ok:false};
  const segs=segment(fr);
  // global tuning offset (singer may be in a key between semitones)
  let sx=0,sy=0;for(const s of segs){const c=(median(s.ms)%1)*2*Math.PI;sx+=Math.cos(c)*s.ms.length;sy+=Math.sin(c)*s.ms.length}
  const tune=Math.atan2(sy,sx)/(2*Math.PI); // in semitones, -0.5..0.5
  const notes=segs.map(s=>{
    const skip=Math.min(8,Math.floor(s.ms.length*0.2)),body=s.ms.slice(skip),md=median(body);
    const target=Math.round(md-tune),dev=Math.round((md-tune-target)*100);
    // stability: jitter around a moving average (vibrato-friendly)
    const ma=body.map((_,i)=>mean(body.slice(Math.max(0,i-12),i+13)));
    const wobble=sd(body.map((v,i)=>(v-ma[i])*100));
    const drift=Math.abs(ma[ma.length-1]-ma[0])*100;
    // vibrato: oscillation 4..8 Hz around moving average
    let vib=null;if(body.length*hop>=0.6){const r=body.map((v,i)=>v-ma[i]);let zc=0;for(let i=1;i<r.length;i++)if(r[i-1]<0!==r[i]<0)zc++;
      const rate=zc/2/(r.length*hop),ext=sd(r)*100*1.41;if(rate>=4&&rate<=8&&ext>=15)vib={rate,ext}}
    const scoop=Math.round((median(s.ms.slice(0,Math.max(3,skip/2)))-md)*100);
    const dbs=[];for(let i=s.i0;i<=s.i1;i++)dbs.push(fr[i].db);
    return{t0:fr[s.i0].t,t1:fr[s.i1].t,md,target,name:noteName(target),dev,wobble,drift,vib,scoop,db:mean(dbs)};
  });
  const ms=V.map(f=>f.m),lo=pct(ms,0.03),hi=pct(ms,0.97);
  const okN=notes.filter(n=>Math.abs(n.dev)<=25).length,acc=notes.length?okN/notes.length:0;
  const wob=median((notes.filter(n=>!n.vib).length>2?notes.filter(n=>!n.vib):notes).map(n=>n.wobble));
  // high-note tendency: high notes flat/sharp compared with the rest
  const sortedMd=notes.map(n=>n.md).sort((a,b)=>a-b),hiCut=sortedMd[Math.floor(sortedMd.length*0.75)]??99;
  const hiDev=mean(notes.filter(n=>n.md>=hiCut).map(n=>n.dev)),loDev=mean(notes.filter(n=>n.md<hiCut).map(n=>n.dev));
  // phrases (breath)
  const phrases=[];let p0=null,gap=0;
  for(const f of fr){if(f.v){if(p0===null)p0=f.t;gap=0;var last=f.t}else if(p0!==null&&(gap+=hop)>0.3){if(last-p0>0.4)phrases.push({t0:p0,t1:last});p0=null}}
  if(p0!==null&&last-p0>0.4)phrases.push({t0:p0,t1:last});
  // phrase-end fade/flat
  let endFlat=0,endN=0;for(const ph of phrases){const ns=notes.filter(n=>n.t0>=ph.t0&&n.t1<=ph.t1+0.01);if(ns.length>=3){endN++;const e=ns[ns.length-1];if(e.dev<-20||e.drift>40)endFlat++}}
  // timbre
  const bin=sr/nf,tim=[];
  for(const f of fr){if(!f.v||!f.spec)continue;const S=f.spec;let num=0,den=0,lowE=0,hiE=0;
    for(let i=2;i<S.length;i++){const hz=i*bin,p=S[i]*S[i];num+=hz*p;den+=p;if(hz<2000)lowE+=p;else if(hz<4500)hiE+=p}
    const pk=h=>{const c=Math.round(h*f.f0/bin);let m=0;for(let i=c-2;i<=c+2;i++)m=Math.max(m,S[i]||0);return m};
    const h1=pk(1),h2=pk(2);
    tim.push({t:f.t,m:f.m,cen:num/(den||1),ring:10*Math.log10((hiE+1e-12)/(lowE+1e-12)),h12:20*Math.log10((h1+1e-9)/(h2+1e-9)),ap:f.ap})}
  const cen=median(tim.map(x=>x.cen)),ring=median(tim.map(x=>x.ring)),h12=median(tim.map(x=>x.h12)),air=median(V.map(f=>f.ap));
  // tone axes 0..100
  const clamp=v=>Math.max(0,Math.min(100,v));
  const bright=clamp((ring+28)/22*100),breathy=clamp((h12+4)/16*60+air/0.25*40);
  // tone across register
  const tl=tim.filter(x=>x.m<median(ms)),th=tim.filter(x=>x.m>=median(ms));
  const regShift=median(th.map(x=>x.ring))-median(tl.map(x=>x.ring));
  // comfortable zone: 3-semitone bands with best accuracy+stability
  const bands={};for(const n of notes){const b=Math.floor(n.target/3)*3;(bands[b]??=[]).push(n)}
  const bandScore=Object.entries(bands).filter(([,a])=>a.length>=3).map(([b,a])=>({b:+b,n:a.length,s:mean(a.map(n=>Math.max(0,100-Math.abs(n.dev)*1.5-n.wobble)))}));
  const vibN=notes.filter(n=>n.vib).length,scoopN=notes.filter(n=>n.scoop<-45).length;
  const dbs=V.map(f=>f.db),dyn=pct(dbs,0.95)-pct(dbs,0.1);
  const phLen=median(phrases.map(p=>p.t1-p.t0));
  const scores={
    pitch:Math.round(clamp(acc*100*0.7+clamp(100-mean(notes.map(n=>Math.abs(n.dev)))*2)*0.3)),
    stable:Math.round(clamp(110-wob*4)),
    breath:Math.round(clamp(40+phLen*10-(endN?endFlat/endN*40:0))),
    tone:Math.round(clamp(100-Math.abs(regShift)*6-Math.max(0,breathy-70)*0.8))};
  scores.all=Math.round(scores.pitch*0.4+scores.stable*0.25+scores.breath*0.15+scores.tone*0.2);
  const more=voiceDetails(fr,hop,notes,phrases,tim);
  return{...more,ok:true,dur:fr[fr.length-1].t,notes,phrases,tune,lo,hi,range:[noteName(lo),noteName(hi)],acc,wob,hiDev,loDev,
    endFlat,endN,cen,ring,h12,air,bright,breathy,regShift,bandScore,vibN,scoopN,dyn,phLen,scores,
    worst:[...notes].filter(n=>Math.abs(n.dev)>25).sort((a,b)=>Math.abs(b.dev)-Math.abs(a.dev)).slice(0,6)};
}

// synthetic demo singer: melody with vibrato, a few flat notes, some breath noise
function synth(sr=16000,tr=0,wrong=-1){
  const mel=[[60,.5],[62,.5],[64,.5],[65,.5],[67,1],[67,.6],[0,.35],[69,.5],[69,.5],[71,.5],[72,1.2],[0,.4],[72,.5],[71,.5],[69,.5],[67,1],[0,.35],[65,.5],[64,.5],[62,.5],[60,1.4]];
  const offs=[0,8,-5,12,-10,0,0,0,6,-35,-30,0,-40,-12,4,-6,0,8,-4,35,-38]; // cents
  let n=0;for(const[,d]of mel)n+=Math.round(d*sr);const x=new Float32Array(n);let i=0,ph=0,seed=7;
  const rnd=()=>((seed=(seed*16807)%2147483647)/2147483647-0.5);
  mel.forEach(([m,d],k)=>{const L=Math.round(d*sr);
    for(let j=0;j<L;j++,i++){if(!m){x[i]=rnd()*(k===11&&j>0.08*sr&&j<0.32*sr?0.06:0.002);continue}const t=j/sr;
      const scoop=k===4||k===14?-60*Math.exp(-t/0.06):0,vib=d>=1?28*Math.sin(2*Math.PI*5.5*t)*Math.min(1,t/0.3):0;
      const jit=7*Math.sin(2*Math.PI*2.3*t+k)+5*Math.sin(2*Math.PI*3.7*t+2*k);const f=440*2**((m+tr+(k===wrong?-1:0)-69+(offs[k]+scoop+vib+jit)/100)/12);ph+=2*Math.PI*f/sr;
      const env=Math.min(1,j/(0.03*sr))*Math.min(1,(L-j)/(0.05*sr))*(k===20?1-0.6*t/d:1);
      const fal=k===9||k===10;let s=0;for(let h=1;h<=10;h++)s+=Math.sin(h*ph)/(h**(fal?2.6:1.15))*(!fal&&(h===3||h===4)?1.4:1);
      x[i]=env*(0.25*s+0.02*rnd())}});
  return{x,sr};
}

// ---- breath, register (falsetto/chest), vibrato and volume details ----
function voiceDetails(fr,hop,notes,phrases,tim){
  const lin=(xs,ys)=>{const n=xs.length,mx=mean(xs),my=mean(ys);let a=0,b=0;for(let i=0;i<n;i++){a+=(xs[i]-mx)*(ys[i]-my);b+=(xs[i]-mx)**2}return b?a/b:0};
  // breath
  const loud=pct(fr.filter(f=>f.v).map(f=>f.db),0.9);
  const ph=phrases.map(p=>{const fs=fr.filter(f=>f.v&&f.t>=p.t0&&f.t<=p.t1);const d=p.t1-p.t0,cut=p.t0+d*0.7;
    const head=fs.filter(f=>f.t<cut).map(f=>f.db),tail=fs.filter(f=>f.t>=cut).map(f=>f.db);
    return{t0:p.t0,t1:p.t1,d,db:mean(fs.map(f=>f.db)),fade:tail.length>5&&head.length>5?mean(head)-mean(tail):0,slope:lin(fs.map(f=>f.t),fs.map(f=>f.db))}});
  const breaths=[];for(let i=1;i<phrases.length;i++){const g0=phrases[i-1].t1,g1=phrases[i].t0;
    const gf=fr.filter(f=>f.t>g0+0.03&&f.t<g1-0.03),noisy=gf.filter(f=>!f.v&&f.db>loud-32).length*hop;breaths.push({t:g0,gap:g1-g0,noisy:noisy>0.12})}
  const fadeN=ph.filter(p=>p.fade>6).length,shortN=ph.filter(p=>p.d<1.5).length,noisyN=breaths.filter(b=>b.noisy).length;
  // register per note from timbre frames inside it
  const medRing=median(tim.map(x=>x.ring));
  for(const n of notes){const ts=tim.filter(x=>x.t>=n.t0&&x.t<=n.t1);if(ts.length<3){n.reg=null;continue}
    n.h12=median(ts.map(x=>x.h12));n.ringN=median(ts.map(x=>x.ring));n.reg=n.h12>=10&&n.ringN<medRing-3?'fal':'chest'}
  const regN=notes.filter(n=>n.reg),fal=regN.filter(n=>n.reg==='fal'),chest=regN.filter(n=>n.reg==='chest');
  const flips=[];for(let i=1;i<regN.length;i++){const a=regN[i-1],b=regN[i];if(b.t0-a.t1<0.25&&((a.reg==='chest'&&b.reg==='fal')||(a.reg==='fal'&&b.reg==='chest'))&&Math.abs(b.h12-a.h12)>7)flips.push({t:b.t0,from:a.reg,to:b.reg,a:a.name,b:b.name})}
  const falFrom=fal.length?Math.min(...fal.map(n=>n.target)):null,chestTop=chest.length?Math.max(...chest.map(n=>n.target)):null;
  // vibrato
  const longN=notes.filter(n=>n.t1-n.t0>=0.8),vib=notes.filter(n=>n.vib);
  const vRate=vib.length?median(vib.map(n=>n.vib.rate)):0,vExt=vib.length?median(vib.map(n=>n.vib.ext)):0;
  const vKind=!vib.length?null:vRate>7?'fast':vRate<4.5?'slow':vExt>70?'wide':vExt<22?'narrow':'good';
  // volume
  const pdb=ph.map(p=>p.db),jumps=[];
  for(const p of phrases){const fs=fr.filter(f=>f.v&&f.t>=p.t0&&f.t<=p.t1);for(let i=25;i<fs.length;i++)if(fs[i].db-fs[i-10].db>9&&fs.slice(i-25,i-10).every(f=>Math.abs(f.db-fs[i-10].db)<3)&&fs[i].t-fs[i-10].t<0.15&&Math.abs(fs[i].m-fs[i-10].m)<0.5&&fs.slice(i-10,i).every(f=>f.db>loud-25&&f.db>=fs[i-10].db-2)){jumps.push({t:fs[i].t});i+=50}}
  return{ph,breaths,fadeN,shortN,noisyN,falN:fal.length,chestN:chest.length,mixN:regN.filter(n=>n.reg==='mix').length,regTotal:regN.length,flips,falFrom,chestTop,
    longN:longN.length,vibRate:vRate,vibExt:vExt,vKind,phraseDbSpread:pdb.length>1?Math.max(...pdb)-Math.min(...pdb):0,jumps:jumps.slice(0,6)};
}
