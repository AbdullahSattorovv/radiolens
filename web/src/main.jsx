import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain,loadLocal,isColour} from "./infer";
import "./style.css";

const REPO="https://github.com/AbdullahSattorovv/radiolens";
// Mean Brier score over 30 stratified splits (see README).
const BENCH=[["Logistic regression",.0199],["MC-dropout residual MLP",.0232],["Logistic regression with Platt scaling",.0256],["Gradient boosting with Platt scaling",.0300],["Random forest with isotonic calibration",.0317]];

function App(){
  const [m,setM]=useState(models[0]),[loaded,setLoaded]=useState({}),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState(""),[busy,setBusy]=useState(false);
  const [alpha,setAlpha]=useState(.65),[info,setInfo]=useState({});
  const view=useRef(null),ready=!m.pending||loaded[m.id];
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=film.width;view.current.getContext("2d").drawImage(film,0,0)}},[film]);
  const reset=()=>{setFilm(null);setScores(null);setMap(null);setPick(null);setStatus("");setInfo({})};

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
      setScores(s);setInfo({ms:Math.round(performance.now()-start),warn:m.channels===1&&isColour(c)});setStatus("");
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
    const data={model:m.name,architecture:m.arch,weights:loaded[m.id]??m.source,created:new Date().toISOString(),
      scores:Object.fromEntries(m.labels.map((l,i)=>[l,+scores[i].toFixed(4)])),notice:"Research output. Not a diagnosis."};
    const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    a.download="radiolens-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const rows=scores&&m.labels.map((l,i)=>({l,i,p:scores[i]})).filter(r=>r.l).sort((a,b)=>b.p-a.p).slice(0,8);

  return <>
    <header className="top wrap"><strong>radiolens</strong><nav><a href="#results">Results</a><a href={REPO}>GitHub</a></nav></header>
    <main className="wrap">
      <h1>See what the model sees.</h1>
      <p className="lead">Run medical imaging models in your browser and check which regions drive each score. Your images stay on your device.</p>

      <div className="station">
        <div className="tabs" role="group" aria-label="Choose a model">{models.map(x=>
          <button key={x.id} disabled={busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
            <i className={!x.pending||loaded[x.id]?"on":""}/>{x.name}</button>)}</div>
        <div className="bench">
          <div className="view">
            {ready?<label className="film" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
              <input type="file" accept="image/png,image/jpeg" onChange={e=>{load(e.target.files[0]);e.target.value=""}}/>
              {film?<><canvas ref={view}/>{map&&<span className="heat">{map.map((v,i)=><i key={i} style={{opacity:v*alpha}}/>)}</span>}</>
                :<span className="hint"><b>Drop an image here</b>or click to choose: {m.input.toLowerCase()}</span>}
            </label>
            :<label className="film"><input type="file" accept=".onnx" onChange={e=>{weights(e.target.files[0]);e.target.value=""}}/>
              <span className="hint"><b>Load your model weights</b>Choose an .onnx file. It is read locally and never uploaded.</span></label>}
            {map&&<label className="slider">Heatmap strength<input type="range" min="0" max="1" step=".05" value={alpha} onChange={e=>setAlpha(+e.target.value)}/></label>}
          </div>
          <section className="panel" aria-live="polite">
            <h2>Findings</h2>
            <p>{status||(rows?"Select a finding to see the evidence for it.":m.note)}</p>
            {info.warn&&<p className="warn">This image has colour, so it may not be an X-ray. Treat the scores as unreliable.</p>}
            {rows?.map(r=><button className="row" key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
              <span>{r.l.replaceAll("_"," ")}</span><b>{r.p.toFixed(2)}</b><span className="track"><em style={{width:r.p*100+"%"}} className={r.p>=.5?"high":""}/></span></button>)}
            {rows&&<><p className="fine">Scores are not probabilities of disease, and the model returns them even for images that are not scans. {m.thresholds&&"Above 0.50 means past the model’s flagging threshold."}</p>
              <button className="save" onClick={report}>Download report</button></>}
            <dl>
              <dt>Architecture</dt><dd>{m.arch}</dd>
              <dt>Input</dt><dd>{m.input}, {m.size} px</dd>
              <dt>Weights</dt><dd>{loaded[m.id]??m.source}</dd>
              {info.ms!=null&&<><dt>Inference</dt><dd>{info.ms} ms on this device</dd></>}
            </dl>
          </section>
        </div>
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
