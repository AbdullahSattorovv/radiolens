import * as ort from "onnxruntime-web/wasm";
ort.env.wasm.wasmPaths="https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads=1;
const cache={};
export const session=m=>cache[m.id]??=ort.InferenceSession.create(`./models/${m.id}.onnx`).catch(e=>{delete cache[m.id];throw e});

// Center-crop to a square and resize, as the model was trained.
export function toCanvas(img,size){
  const c=document.createElement("canvas");c.width=c.height=size;
  const s=Math.min(img.width,img.height);
  c.getContext("2d").drawImage(img,(img.width-s)/2,(img.height-s)/2,s,s,0,0,size,size);
  return c;
}
export async function predict(m,canvas){
  const n=m.size,px=canvas.getContext("2d").getImageData(0,0,n,n).data,x=new Float32Array(m.channels*n*n);
  for(let i=0;i<n*n;i++){
    if(m.channels===1){
      const g=(px[4*i]+px[4*i+1]+px[4*i+2])/765,[lo,hi]=m.range;x[i]=lo+g*(hi-lo);
    } else for(let k=0;k<3;k++) x[k*n*n+i]=(px[4*i+k]/255-m.mean[k])/m.std[k];
  }
  const s=await session(m);
  await new Promise(r=>setTimeout(r,30));   // let the page repaint between passes
  const out=await s.run({[s.inputNames[0]]:new ort.Tensor("float32",x,[1,m.channels,n,n])});
  const z=Array.from(out[s.outputNames[0]].data);
  if(m.activation==="softmax"){const e=z.map(v=>Math.exp(v-Math.max(...z))),t=e.reduce((a,b)=>a+b);return e.map(v=>v/t)}
  return z.map((v,i)=>{
    const p=1/(1+Math.exp(-v)),t=m.thresholds?.[i];
    return t==null?p:p<t?p/(2*t):1-(1-p)/(2*(1-t));   // 0.5 = the model's operating point
  });
}
// Occlusion sensitivity: how much the score drops when each tile is hidden.
export async function explain(m,canvas,k,base,onStep){
  const g=7,t=m.size/g,drop=[];
  for(let i=0;i<g*g;i++){
    const c=toCanvas(canvas,m.size),ctx=c.getContext("2d");
    ctx.fillStyle="#808080";ctx.fillRect((i%g)*t,Math.floor(i/g)*t,t,t);
    drop.push(Math.max(0,base-(await predict(m,c))[k]));onStep(i+1);
  }
  const max=Math.max(...drop);return drop.map(d=>max?d/max:0);
}

// Use a local ONNX file for a model that ships without weights. Nothing is uploaded.
export async function loadLocal(m,file){
  const s=await ort.InferenceSession.create(new Uint8Array(await file.arrayBuffer()));
  cache[m.id]=Promise.resolve(s);
  try{
    const n=m.size,out=await s.run({[s.inputNames[0]]:new ort.Tensor("float32",new Float32Array(m.channels*n*n),[1,m.channels,n,n])});
    if(out[s.outputNames[0]].data.length!==m.labels.length)throw new Error("class count");
  }catch(e){delete cache[m.id];throw e}
}
// Cheap input check: radiographs are grayscale.
export function isColour(c){
  const d=c.getContext("2d").getImageData(0,0,c.width,c.height).data;let t=0;
  for(let i=0;i<d.length;i+=4)t+=Math.max(d[i],d[i+1],d[i+2])-Math.min(d[i],d[i+1],d[i+2]);
  return t/(d.length/4)>12;
}

// Test-time perturbation: rescore slightly zoomed and re-exposed copies.
// A wide range means the score depends on framing or exposure.
export async function stability(m,canvas,base){
  const n=m.size,lo=[...base],hi=[...base];
  for(const [zoom,shade,a] of [[.04],[.08],[0,"#fff",.06],[0,"#000",.08]]){
    const c=document.createElement("canvas");c.width=c.height=n;
    const x=c.getContext("2d"),d=n*zoom/2;
    x.drawImage(canvas,d,d,n-2*d,n-2*d,0,0,n,n);
    if(shade){x.globalAlpha=a;x.fillStyle=shade;x.fillRect(0,0,n,n)}
    (await predict(m,c)).forEach((v,i)=>{lo[i]=Math.min(lo[i],v);hi[i]=Math.max(hi[i],v)});
  }
  return lo.map((v,i)=>[v,hi[i]]);
}
