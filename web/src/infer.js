import * as ort from "onnxruntime-web/wasm";
import {toScores,spread} from "./lib";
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
  const out=await s.run({[s.inputNames[0]]:new ort.Tensor("float32",x,[1,m.channels,n,n])});
  return toScores(Array.from(out[s.outputNames[0]].data),m.activation,m.thresholds);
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

// Sensitivity to mild, label-preserving changes: zoom, rotation and exposure (gamma).
const VARIANTS=[{zoom:1.06},{angle:5},{angle:-5},{gamma:.85},{gamma:1.18}];
export async function stability(m,canvas,base,onStep){
  const runs=[base];
  for(const [i,{zoom=1,angle=0,gamma=1}] of VARIANTS.entries()){
    const c=document.createElement("canvas");c.width=c.height=m.size;
    const x=c.getContext("2d"),h=m.size/2;
    x.translate(h,h);x.rotate(angle*Math.PI/180);x.scale(zoom,zoom);x.drawImage(canvas,-h,-h);
    if(gamma!==1){
      const d=x.getImageData(0,0,m.size,m.size);
      for(let j=0;j<d.data.length;j++) if(j%4<3) d.data[j]=255*(d.data[j]/255)**gamma;
      x.putImageData(d,0,0);
    }
    runs.push(await predict(m,c));onStep(i+1,VARIANTS.length);
  }
  return spread(runs);
}
