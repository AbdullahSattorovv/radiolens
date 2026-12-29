import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {prepare,predict,explain,stability,loadLocal,isColour} from "./infer";
import "./style.css";

const REPO="https://github.com/AbdullahSattorovv/radiolens";
// Mean Brier score over 30 stratified splits (see README).
const BENCH=[["Logistic regression",.0199],["MC-dropout residual MLP",.0232],["Logistic + Platt",.0256],["Gradient boosting + Platt",.03],["Random forest + isotonic",.0317]];
const pct=v=>(v*100).toFixed(1)+"%";
const nice=l=>l.replaceAll("_"," ");

// A score near the threshold that moves across it under perturbation needs a human.
function verdict(p,r){
  if(r&&r[0]<.5&&r[1]>=.5)return ["Unstable","warn"];
  return p>=.5?["Flagged","hot"]:["Below","low"];
}

function Heat({map,alpha}){
  const ref=useRef(null);
  useEffect(()=>{
    const x=ref.current.getContext("2d"),img=x.createImageData(7,7);
    map.forEach((v,i)=>img.data.set([255,Math.round(60+170*v),Math.round(120*(1-v)),Math.round(230*v)],i*4));
    x.putImageData(img,0,0);
  },[map]);
  return <canvas ref={ref} className="heat" width="7" height="7" style={{opacity:alpha}} aria-label="Evidence heatmap"/>;
}

function App(){
  const [m,setM]=useState(models[0]),[loaded,setLoaded]=useState({}),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [range,setRange]=useState(null),[map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState("");
  const [busy,setBusy]=useState(false),[alpha,setAlpha]=useState(.7),[info,setInfo]=useState({});
  const [light,setLight]=useState(1),[contrast,setContrast]=useState(1);
  const view=useRef(null),ready=!m.pending||loaded[m.id];
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=film.width;view.current.getContext("2d").drawImage(film,0,0)}},[film]);
  const reset=()=>{setFilm(null);setScores(null);setRange(null);setMap(null);setPick(null);setStatus("");setInfo({});setLight(1);setContrast(1)};

  async function weights(file){
    if(!file||busy)return;setBusy(true);setStatus("Checking the model file");
    try{await loadLocal(m,file);setLoaded(l=>({...l,[m.id]:file.name}));setStatus("")}
    catch(e){console.error(e);setStatus(`File does not match: needs input 1×${m.channels}×${m.size}×${m.size} and ${m.labels.length} outputs.`)}
    setBusy(false);
  }
  async function load(file){
    if(!file||busy||!ready)return;
    reset();setBusy(true);setStatus(m.pending?"Analyzing":"Analyzing. The first run downloads the model.");
    try{
      const c=await prepare(m,await createImageBitmap(file));setFilm(c);
      const start=performance.now(),s=await predict(m,c);
      setScores(s);setInfo({ms:Math.round(performance.now()-start),warn:m.channels===1&&isColour(c)});
      setStatus("Checking score stability");setRange(await stability(m,c,s));setStatus("");
    }catch(e){console.error(e);setStatus("Analysis failed. Use a PNG or JPEG and check your connection.")}
    setBusy(false);
  }
  const sample=async()=>{
    try{const r=await fetch(m.sample);if(!r.ok)throw r.status;load(await r.blob())}
    catch{setStatus("The sample could not be loaded.")}
  };
  async function show(k){
    if(busy)return;setBusy(true);setPick(k);setMap(null);
    try{setMap(await explain(m,film,k,scores[k],i=>setStatus(`Mapping evidence ${i}/49`)));setStatus("")}
    catch(e){console.error(e);setStatus("Heatmap failed. Select the finding again.")}
    setBusy(false);
  }
  function report(){
    const data={model:m.name,architecture:m.arch,weights:loaded[m.id]??m.source,created:new Date().toISOString(),
      findings:m.labels.map((l,i)=>({label:l,score:+scores[i].toFixed(4),range:range?.[i].map(v=>+v.toFixed(4))})),notice:"Research output. Not a diagnosis."};
    const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    a.download="radiolens-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const rows=scores&&m.labels.map((l,i)=>({l,i,p:scores[i]})).sort((a,b)=>b.p-a.p).slice(0,8);
  const flagged=m.thresholds&&scores?scores.filter(p=>p>=.5).length:null;

  return <>
    <header><a className="brand" href="./"><i/>radiolens</a><nav><a href="#card">Model card</a><a href="#benchmark">Benchmark</a><a href={REPO}>GitHub</a></nav></header>
    <main>
      <h1>Medical imaging AI, running entirely in your browser</h1>
      <p className="lede">Pick a model, open an image, and see what drove the score. Nothing is uploaded.</p>

      <div className="workspace">
      <aside aria-label="Model library">{[...new Set(models.map(x=>x.group))].map(g=>
        <div key={g} role="group" aria-label={g}><h3>{g}</h3>{models.filter(x=>x.group===g).map(x=>
          <button key={x.id} disabled={busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
            <b>{x.name}</b><span>{x.pending&&!loaded[x.id]?"Needs weights":x.arch.split(",")[0]}</span></button>)}</div>)}
      </aside>
      <div className="station">
        <section className="view" aria-label="Image viewer" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();if(ready)load(e.dataTransfer.files[0])}}>
          <div className={"film"+(busy&&!map?" scan":"")}>
            {film?<><canvas ref={view} style={{filter:`brightness(${light}) contrast(${contrast})`}} aria-label="Uploaded image"/>{map&&<Heat map={map} alpha={alpha}/>}</>
              :<>{m.sample&&<img src={m.sample} alt=""/>}
                <div className="start">
                  <label className="btn primary"><input type="file" accept={ready?"image/png,image/jpeg":".onnx"} disabled={busy} onChange={e=>{(ready?load:weights)(e.target.files[0]);e.target.value=""}}/>{ready?"Open image":"Load .onnx weights"}</label>
                  {m.sample&&<button className="btn" disabled={busy} onClick={sample}>Analyze sample</button>}
                  <span>{ready?m.input:`For ${m.input.toLowerCase()} models`}</span>
                </div></>}
          </div>
          {film&&<div className="tools">
            <label>Brightness<input type="range" min=".5" max="1.6" step=".05" value={light} onChange={e=>setLight(+e.target.value)}/></label>
            <label>Contrast<input type="range" min=".5" max="2" step=".05" value={contrast} onChange={e=>setContrast(+e.target.value)}/></label>
            {map&&<label>Heatmap<input type="range" min="0" max="1" step=".05" value={alpha} onChange={e=>setAlpha(+e.target.value)}/></label>}
            <button disabled={busy} onClick={reset}>New image</button>
          </div>}
        </section>

        <section className="panel" aria-label="Results">
          <h2>{flagged==null?m.name:flagged?`${flagged} finding${flagged>1?"s":""} flagged`:"No findings flagged"}</h2>
          <p role="status">{status||(rows?"Select a finding to see where the model looked.":ready?m.note:"Weights are not included for this model.")}</p>
          {info.warn&&<p className="warn">This image has colour and may not be an X-ray. Scores are unreliable.</p>}
          {rows?.map(r=>{const v=m.thresholds&&verdict(r.p,range?.[r.i]);return <button className={"row "+(v?v[1]:"")} key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
            <span>{nice(r.l)}</span>{v&&<small>{v[0]}</small>}<b>{r.p.toFixed(2)}</b>
            <span className="track"><em style={{width:pct(r.p)}}/>{range&&<u style={{left:pct(range[r.i][0]),width:pct(range[r.i][1]-range[r.i][0])}}/>}</span></button>})}
          {!rows&&<ul>{m.labels.map(l=><li key={l}>{nice(l)}</li>)}</ul>}
          {rows&&<><p className="fine">Scores are not disease probabilities.{m.thresholds&&" 0.50 is the flagging threshold."}</p>
            <button className="btn" disabled={busy} onClick={report}>Download report</button></>}
          {info.ms!=null&&<p className="fine">Inference took {info.ms} ms on this device.</p>}
        </section>
      </div>

      </div>

      <ol className="pipeline" aria-label="Inference pipeline">{["Preprocess","Inference","Stability check","Explanation"].map((n,i)=>{
        const done=[!!film,!!scores,!!range,!!map][i];
        return <li key={n} className={done?"done":busy&&[!film,film&&!scores,scores&&!range,pick!=null&&!map][i]?"now":""}>{n}</li>})}</ol>

      <section id="card"><h2>{m.name} model card</h2>
        <dl>{[["Architecture",m.arch],["Input",`${m.input}, ${m.size} px`],["Outputs",`${m.labels.length} classes`],["Evaluation",m.tested??"Not evaluated in this project"],["Source",m.source==="See NOTICE"?"Third-party, listed in NOTICE":m.source]].map(([k,v])=>
          <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      </section>

      <section id="benchmark">
        <div><h2>The simpler model won</h2><p>Brier score on Wisconsin breast cancer data, mean of 30 splits. Lower is better.</p></div>
        <table><tbody>{BENCH.map(([n,v])=>
          <tr key={n}><th scope="row">{n}</th><td><span style={{width:v/.0317*100+"%"}}/></td><td>{v.toFixed(4)}</td></tr>)}</tbody></table>
      </section>
    </main>
    <footer>Not a medical device. <a href={REPO+"/blob/main/NOTICE"}>Model and data credits</a></footer>
  </>;
}
createRoot(document.getElementById("root")).render(<App/>);
