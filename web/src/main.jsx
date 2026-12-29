import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain,stability,loadLocal,isColour} from "./infer";
import "./style.css";

const REPO="https://github.com/AbdullahSattorovv/radiolens";
// Mean Brier score over 30 stratified splits (see README).
const BENCH=[["Logistic regression",.0199],["MC-dropout residual MLP",.0232],["Logistic + Platt",.0256],["Gradient boosting + Platt",.03],["Random forest + isotonic",.0317]];
const GROUPS=[...new Set(models.map(m=>m.group))];
const pct=v=>(v*100).toFixed(1)+"%";

function App(){
  const [m,setM]=useState(models[0]),[loaded,setLoaded]=useState({}),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [range,setRange]=useState(null),[map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState("");
  const [busy,setBusy]=useState(false),[alpha,setAlpha]=useState(.65),[info,setInfo]=useState({});
  const view=useRef(null),ready=!m.pending||loaded[m.id];
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=film.width;view.current.getContext("2d").drawImage(film,0,0)}},[film]);
  const reset=()=>{setFilm(null);setScores(null);setRange(null);setMap(null);setPick(null);setStatus("");setInfo({})};

  async function weights(file){
    if(!file||busy)return;setBusy(true);setStatus("Checking the model file");
    try{await loadLocal(m,file);setLoaded(l=>({...l,[m.id]:file.name}));setStatus("")}
    catch(e){console.error(e);setStatus(`File does not match: needs input 1×${m.channels}×${m.size}×${m.size} and ${m.labels.length} outputs.`)}
    setBusy(false);
  }
  async function load(file){
    if(!file||busy||!ready)return;
    reset();setBusy(true);setStatus(m.pending?"Analyzing":"Analyzing. First run downloads 28 MB.");
    try{
      const c=toCanvas(await createImageBitmap(file),m.size);setFilm(c);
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

  return <>
    <header><strong>radiolens</strong><span>Research use only. Not a medical device.</span><nav><a href="#benchmark">Benchmark</a><a href={REPO}>GitHub</a></nav></header>
    <main>
      <h1 className="sr">Medical image analysis in your browser</h1>
      <div className="station">
        <aside aria-label="Models">{GROUPS.map(g=><div key={g}><h2>{g}</h2>{models.filter(x=>x.group===g).map(x=>
          <button key={x.id} disabled={busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
            {x.name}{(!x.pending||loaded[x.id])&&<i title="Ready"/>}</button>)}</div>)}</aside>

        <section className="view" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
          <label className={"film"+(busy&&!map?" scan":"")}>
            <input type="file" accept={ready?"image/png,image/jpeg":".onnx"} onChange={e=>{(ready?load:weights)(e.target.files[0]);e.target.value=""}}/>
            {film?<><canvas ref={view}/>{map&&<span className="heat">{map.map((v,i)=><i key={i} style={{opacity:v*alpha}}/>)}</span>}</>
              :<span className="hint"><b>{ready?"Drop a scan":"Add model weights"}</b>{ready?m.input:"Choose an .onnx file. It stays on your device."}</span>}
          </label>
          <div className="tools">
            {map?<label>Heatmap<input type="range" min="0" max="1" step=".05" value={alpha} onChange={e=>setAlpha(+e.target.value)}/></label>
              :m.sample&&<button disabled={busy} onClick={sample}>Try a sample X-ray</button>}
            <span>Images never leave your device</span>
          </div>
        </section>

        <section className="panel">
          <h2>{m.name}</h2>
          <p role="status">{status||(rows?"Select a finding to see where the model looked.":ready?m.note:"Weights not included.")}</p>
          {info.warn&&<p className="warn">This image has colour and may not be an X-ray. Scores are unreliable.</p>}
          {rows?.map(r=><button className="row" key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
            <span>{r.l.replaceAll("_"," ")}</span><b>{r.p.toFixed(2)}</b>
            <span className="track"><em className={r.p>=.5?"high":""} style={{width:pct(r.p)}}/>
              {range&&<u style={{left:pct(range[r.i][0]),width:pct(range[r.i][1]-range[r.i][0])}}/>}</span></button>)}
          {!rows&&<ul>{m.labels.map(l=><li key={l}>{l.replaceAll("_"," ")}</li>)}</ul>}
          {rows&&<><p className="fine">Scores are not disease probabilities. The white line shows the range under small zoom and exposure changes.{m.thresholds&&" Above 0.50 is past the flagging threshold."}</p>
            <button className="save" disabled={busy} onClick={report}>Download report</button></>}
          <dl><dt>Model</dt><dd>{m.arch}</dd><dt>Input</dt><dd>{m.size} px</dd>
            {info.ms!=null&&<><dt>Inference</dt><dd>{info.ms} ms</dd></>}</dl>
        </section>
      </div>

      <section id="benchmark">
        <div><h2>Simpler won</h2><p>Wisconsin breast cancer data, 30 splits. Logistic regression was selected 26 times.</p></div>
        <table><caption>Brier score, lower is better</caption><tbody>{BENCH.map(([n,v])=>
          <tr key={n}><th scope="row">{n}</th><td><span style={{width:v/.0317*100+"%"}}/></td><td>{v.toFixed(4)}</td></tr>)}</tbody></table>
      </section>
    </main>
    <footer>Do not use for clinical decisions. <a href={REPO+"/blob/main/NOTICE"}>Model and data credits</a></footer>
  </>;
}
createRoot(document.getElementById("root")).render(<App/>);
