// ---- Reference song: melody extraction from a mix + alignment ----
// Predominant-melody estimate: harmonic summation on a whitened spectrum, then Viterbi smoothing.
async function melodyFromMix(x,srIn,onProg){
  const{y,sr}=downsample(x,srIn);
  const NF=2048,hop=Math.round(sr*0.02),N=Math.floor((y.length-NF)/hop);
  const re=new Float32Array(NF),im=new Float32Array(NF),win=new Float32Array(NF).map((_,i)=>0.5-0.5*Math.cos(2*Math.PI*i/(NF-1)));
  const bin=sr/NF,C0=48,NC=Math.round((84-C0)*10)+1; // candidates C3..C6 in 10-cent steps
  const kmax=Math.floor(5000/bin),cand=[];
  for(let c=0;c<NC;c++)cand.push(440*2**((C0+c/10-69)/12)/bin);
  const top=[],ener=[];
  for(let k=0;k<N;k++){
    const off=k*hop;let e=0;for(let i=0;i<NF;i++){const v=y[off+i];re[i]=v*win[i];im[i]=0;e+=v*v}fft(re,im);
    const L=new Float32Array(kmax+2);for(let i=1;i<=kmax+1;i++)L[i]=Math.log(1+1000*Math.hypot(re[i],im[i]));
    // whitening: subtract a moving average across frequency, keep peaks only
    const W=new Float32Array(kmax+2);let acc=0;const R=12;for(let i=1;i<=kmax+1;i++){let s=0,n=0;for(let j=Math.max(1,i-R);j<=Math.min(kmax+1,i+R);j++){s+=L[j];n++}W[i]=Math.max(0,L[i]-s/n)}
    const sal=new Float32Array(NC);
    for(let c=0;c<NC;c++){let s=0;const b=cand[c];for(let h=1;h<=10;h++){const p=b*h;if(p>kmax)break;const i=Math.floor(p),fr=p-i;s+=(W[i]*(1-fr)+W[i+1]*fr)*0.84**(h-1)}sal[c]=s}
    // keep the 4 strongest local peaks
    const pk=[];for(let c=1;c<NC-1;c++)if(sal[c]>=sal[c-1]&&sal[c]>sal[c+1])pk.push(c);
    pk.sort((a,b)=>sal[b]-sal[a]);top.push(pk.slice(0,4).map(c=>({m:C0+c/10,s:sal[c]})));ener.push(10*Math.log10(e/NF+1e-12));
    if(k%150===0){onProg&&onProg(k/N);await new Promise(r=>setTimeout(r,0))}
  }
  // Viterbi over candidates (+ an "unvoiced" state)
  const allS=top.flatMap(t=>t.map(p=>p.s)),sMed=median(allS)||1,loud=pct(ener,0.9);
  let prev=[{m:NaN,cost:0,bp:-1}],bps=[];
  for(let k=0;k<N;k++){
    const st=[{m:NaN,obs:0.8+(ener[k]<loud-30?-0.6:0)},...top[k].map(p=>({m:p.m,obs:Math.max(0,1.6-p.s/sMed)}))];
    const cur=st.map(s=>{let best=1e9,bp=0;prev.forEach((q,j)=>{let tr;if(isNaN(s.m)&&isNaN(q.m))tr=0;else if(isNaN(s.m)||isNaN(q.m))tr=0.6;else{const d=Math.abs(s.m-q.m);tr=d<0.6?d*0.3:0.5+d*0.08}
      const c=q.cost+tr;if(c<best){best=c;bp=j}});return{m:s.m,cost:best+s.obs,bp}});
    bps.push(cur.map(c=>c.bp));prev=cur.map(c=>({m:c.m,cost:c.cost}));bps[k].states=cur.map(c=>c.m);
  }
  let j=prev.reduce((b,c,i)=>c.cost<prev[b].cost?i:b,0);const ms=new Array(N);
  for(let k=N-1;k>=0;k--){ms[k]=bps[k].states[j];j=bps[k][j]}
  // drop very short voiced runs
  for(let k=0;k<N;k++)if(!isNaN(ms[k])){let a=k;while(a<N&&!isNaN(ms[a]))a++;if(a-k<6)for(let i=k;i<a;i++)ms[i]=NaN;k=a}
  return{hop:hop/sr,ms,dur:N*hop/sr};
}
// reference from a clean vocal: reuse the YIN tracker
function melodyFromVocal(T){const step=2,ms=[];for(let i=0;i<T.frames.length;i+=step){const f=T.frames[i];ms.push(f.v?f.m:NaN)}return{hop:T.hop*step,ms,dur:T.frames.length*T.hop}}

const w12=d=>((d%12)+18)%12-6; // octave-insensitive difference in semitones
// subsequence DTW: user (query) can match any part of the reference
function dtw(q,r,shift,band){
  const M=q.length,N=r.length,INF=1e9;let prev=new Float32Array(N).fill(0),cur=new Float32Array(N);
  const bp=new Uint8Array(M*N),cost=(a,b)=>isNaN(a)&&isNaN(b)?0:isNaN(a)||isNaN(b)?0.35:Math.min(Math.abs(w12(a-b-shift)),2)*0.5;
  for(let i=0;i<M;i++){for(let j=0;j<N;j++){const c=cost(q[i],r[j]);
      if(i===0){cur[j]=c;bp[j]=3;continue}
      const a=prev[j],b=j?prev[j-1]:INF,d=j?cur[j-1]:INF;let m=b,k=0;if(a+0.05<m){m=a+0.05;k=1}if(d+0.05<m){m=d+0.05;k=2}
      cur[j]=c+m;bp[i*N+j]=k}[prev,cur]=[cur,prev]}
  let j=0;for(let k=1;k<N;k++)if(prev[k]<prev[j])j=k;const total=prev[j];
  const path=new Int32Array(M).fill(-1);let i=M-1;
  while(i>=0&&j>=0){if(path[i]<0)path[i]=j;const k=bp[i*N+j];if(k===3)break;if(k===0){i--;j--}else if(k===1)i--;else j--}
  return{total:total/M,path};
}
const resample=(ms,hop,step)=>{const out=[],n=Math.floor(ms.length*hop/step);for(let o=0;o<n;o++){const a=Math.floor(o*step/hop),b=Math.max(a+1,Math.floor((o+1)*step/hop)),w=ms.slice(a,b).filter(v=>!isNaN(v));out.push(w.length>(b-a)/2?median(w):NaN)}return out};

// compare the user's analysed take with the reference melody
async function compareRef(T,R,ref,onProg){
  const uMs=T.frames.map(f=>f.v?f.m:NaN);
  const coarse=0.1,uq=resample(uMs,T.hop,coarse),rq=resample(ref.ms,ref.hop,coarse);
  // find the key shift (octave-insensitive) with a coarse DTW per candidate
  let best={total:1e9,shift:0};
  for(let s=-6;s<6;s++){const r=dtw(uq,rq,s);if(r.total<best.total)best={...r,shift:s};onProg&&onProg((s+6)/14);await new Promise(r=>setTimeout(r,0))}
  const fine=0.05,uf=resample(uMs,T.hop,fine),rf=resample(ref.ms,ref.hop,fine);
  const D=dtw(uf,rf,best.shift);onProg&&onProg(1);
  // smooth the warp: running median of the offset over ~3 s, so one wrong note can't pull the alignment onto a neighbouring note
  {const P=D.path,off=[];for(let i=0;i<P.length;i++)if(P[i]>=0)off[i]=P[i]-i;const sm=new Int32Array(P.length).fill(-1);
   for(let i=0;i<P.length;i++){if(P[i]<0)continue;const w=[];for(let k=Math.max(0,i-30);k<=Math.min(P.length-1,i+30);k++)if(off[k]!=null)w.push(off[k]);sm[i]=Math.max(0,Math.min(rf.length-1,i+Math.round(median(w))))}
   for(let i=1;i<P.length;i++)if(sm[i]>=0&&sm[i-1]>=0&&sm[i]<sm[i-1])sm[i]=sm[i-1];D.path=sm}
  const refAt=t=>{const i=Math.min(D.path.length-1,Math.max(0,Math.round(t/fine)));const j=D.path[i];return j<0?null:{tr:j*fine,m:rf[j]}};
  // octave the user sings in relative to the reference
  const oct=Math.round(median(uf.map((v,i)=>{const j=D.path[i];return isNaN(v)||j<0||isNaN(rf[j])?NaN:(v-rf[j]-best.shift)/12}).filter(v=>!isNaN(v)))||0);
  // walk the reference melody note by note and see what the user sang at those moments
  const rnotes=[];for(let j=0;j<rf.length;){if(isNaN(rf[j])){j++;continue}let k=j+1;const run=[rf[j]];while(k<rf.length&&!isNaN(rf[k])&&Math.abs(rf[k]-median(run.slice(-4)))<0.5){run.push(rf[k]);k++}
    if(k-j>=4)rnotes.push({j0:j,j1:k-1,rm:median(run)});j=k}
  const inv=new Map();D.path.forEach((j,i)=>{if(j>=0){if(!inv.has(j))inv.set(j,[]);inv.get(j).push(i)}});
  const notes=[];for(const rn of rnotes){const is=[];for(let j=rn.j0;j<=rn.j1;j++)for(const i of inv.get(j)||[])is.push(i);if(!is.length)continue;
    const core=is.slice(Math.floor(is.length*0.2)),us=core.map(i=>uf[i]).filter(v=>!isNaN(v));if(us.length<3||us.length<core.length*0.5)continue;
    const um=median(us),refM=rn.rm+best.shift+oct*12,cdiff=Math.round(w12(um-rn.rm-best.shift)*100);
    notes.push({t0:is[0]*fine,t1:is[is.length-1]*fine+fine,md:um,name:'',ref:refM,refName:noteName(refM),cdiff,tr0:rn.j0*fine,tr1:rn.j1*fine+fine})}
  for(const n of notes)n.name=noteName(n.ref+Math.round(n.cdiff/100));
  const cmp=notes.filter(n=>n.ref!=null);
  const okN=cmp.filter(n=>Math.abs(n.cdiff)<=40).length;
  const matched=uf.filter((v,i)=>!isNaN(v)&&D.path[i]>=0&&!isNaN(rf[D.path[i]])).length/Math.max(1,uf.filter(v=>!isNaN(v)).length);
  const span=[D.path.find(j=>j>=0)*fine,Math.max(...D.path)*fine];
  return{shift:best.shift,oct,notes,acc:cmp.length?okN/cmp.length:0,n:cmp.length,matched,span,quality:best.total,refAt,fine,
    wrong:cmp.filter(n=>Math.abs(n.cdiff)>40).sort((a,b)=>Math.abs(b.cdiff)-Math.abs(a.cdiff)).slice(0,8)};
}
