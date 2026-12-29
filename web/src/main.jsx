import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain,loadLocal,isColour,stability} from "./infer";
import "./style.css";

const REPO="https://github.com/AbdullahSattorovv/radiolens";
// Mean Brier score over 30 stratified splits (see README).
const BENCH=[["Logistic regression",.0199],["MC-dropout residual MLP",.0232],["Logistic regression with Platt scaling",.0256],["Gradient boosting with Platt scaling",.0300],["Random forest with isotonic calibration",.0317]];

function App(){
  const [m,setM]=useState(models[0]),[loaded,setLoaded]=useState({}),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState(""),[busy,setBusy]=useState(false);
  const [alpha,setAlpha]=useState(.65),[range,setRange]=useState(null),[info,setInfo]=useState({});
  const view=useRef(null),ready=!m.pending||loaded[m.id];
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=film.width;view.current.getContext("2d").drawImage(film,0,0)}},[film]);
  const reset=()=>{setFilm(null);setScores(null);setMap(null);setPick(null);setStatus("");setInfo({});setRange(null)};

  async function weights(file){
    if(!file||busy)return;setBusy(true);setStatus("Checking the model file.");
    try{await loadLocal(m,file);setLoaded(l=>({...l,[m.id]:file.name}));setStatus("")}
    catch(e){console.error(e);setStatus(`That file did not match. It needs input 1×${m.channels}×${m.size}×${m.size} and ${m.labels.length} outputs.`)}
    setBusy(false);
  }
  async function load(file){
    if(!file||busy||!ready)return;
    reset();setBusy(true);setStatus(m.pending?"Analyzing.":"Analyzing. The first run downloads the model (about 28 MB).");
    try{
      const c=toCanvas(await createImageBitmap(file),m.size);setFilm(c);
      const start=performance.now(),s=await predict(m,c);
      setScores(s);setStatus("Checking stability.");setRange(await stability(m,c,s));setInfo({ms:Math.round(performance.now()-start),warn:m.channels===1&&isColour(c)});setStatus("");
    }catch(e){console.error(e);setStatus("Could not analyze this file. Use a PNG or JPEG image and check your connection.")}
    setBusy(false);
  }
  async function show(k){
    if(busy)return;setBusy(true);setPick(k);setMap(null);
    try{setMap(await explain(m,film,k,scores[k],i=>setStatus(`Mapping evidence: ${i} of 49`)));setStatus("")}
    catch(e){console.error(e);setStatus("The heatmap failed. Select the finding to try again.")}
    setBusy(false);
  }
  function report(){
    const data={model:m.name,architecture:m.arch,weights:loaded[m.id]??"bundled",created:new Date().toISOString(),
      stability:range&&Object.fromEntries(m.labels.map((l,i)=>[l,range[i]])),scores:Object.fromEntries(m.labels.map((l,i)=>[l,+scores[i].toFixed(4)])),notice:"Research output. Not a diagnosis."};
    const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    a.download="radiolens-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const rows=scores&&m.labels.map((l,i)=>({l,i,p:scores[i]})).filter(r=>r.l&&(!m.focus||m.focus.includes(r.l))).sort((a,b)=>b.p-a.p).slice(0,8);

  return <>
    <header className="top wrap"><strong>radiolens</strong><nav><a href="#results">Benchmark</a><a href={REPO}>GitHub</a></nav></header>
    <main className="wrap">
      <div className="intro"><h1>Medical image AI you can inspect</h1>
        <p>Pick a task and drop an image. It never leaves your device.</p></div>
      <div className="station">
        <nav className="tasks" aria-label="Diagnostic tasks">{[...new Set(models.map(x=>x.group))].map(g=><div key={g}><h2>{g}</h2>
          {models.filter(x=>x.group===g).map(x=><button key={x.id} disabled={busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
            {x.name}{x.pending&&!loaded[x.id]&&<small>needs model</small>}</button>)}</div>)}</nav>
        <div className={busy?"view busy":"view"}>
          {ready?<label className="film" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
            <input type="file" accept="image/png,image/jpeg" onChange={e=>{load(e.target.files[0]);e.target.value=""}}/>
            {film?<><canvas ref={view}/>{map&&<span className="heat">{map.map((v,i)=><i key={i} style={{opacity:v*alpha}}/>)}</span>}</>
              :<span className="hint"><b>Drop an image</b>{m.input}</span>}
          </label>
          :<label className="film"><input type="file" accept=".onnx" onChange={e=>{weights(e.target.files[0]);e.target.value=""}}/>
            <span className="hint"><b>No model installed</b>Choose an .onnx file to run this task.</span></label>}
          {map&&<label className="slider">Heatmap<input type="range" min="0" max="1" step=".05" value={alpha} onChange={e=>setAlpha(+e.target.value)}/></label>}
        </div>
        <section className="panel" aria-live="polite">
          <h2>{m.name}</h2>
          <p>{status||(rows?"Select a finding to see where the model looked.":m.note)}</p>
          {info.warn&&<p className="warn">This image has colour, so it may not be an X-ray. Do not rely on the scores.</p>}
          {rows?.map(r=><button className="row" key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
            <span>{r.l.replaceAll("_"," ")}</span><b>{r.p.toFixed(2)}</b>
            <span className="track"><em style={{width:r.p*100+"%"}} className={r.p>=.5?"high":""}/></span>
            {range&&<small>{range[r.i][1]-range[r.i][0]>.15?"Unstable":"Stable"}: {range[r.i][0].toFixed(2)} to {range[r.i][1].toFixed(2)}</small>}</button>)}
          {rows&&<><p className="fine">Research scores, not a diagnosis.</p><button className="save" onClick={report}>Download report</button></>}
          <p className="fine">{m.pending?"Model not installed":m.arch}. {m.size} px input.{info.ms!=null&&` Ran in ${info.ms} ms.`}</p>
        </section>
      </div>

      <section id="results" className="results">
        <div><h2>Simpler won</h2>
          <p>A separate tabular benchmark on the Wisconsin breast cancer dataset compares five models over 30 splits. Logistic regression had the lowest error and was selected 26 times.</p></div>
        <table><caption>Brier score, lower is better</caption><tbody>{BENCH.map(([n,v])=>
          <tr key={n}><th scope="row">{n}<span style={{width:v/.0317*100+"%"}}/></th><td>{v.toFixed(4)}</td></tr>)}</tbody></table>
      </section>
    </main>
    <footer className="wrap">Research demonstration, not a medical device. Do not use it to make clinical decisions. <a href={REPO+"/blob/main/NOTICE"}>Model credits</a></footer>
  </>;
}
createRoot(document.getElementById("root")).render(<App/>);
