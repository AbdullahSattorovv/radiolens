import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain} from "./infer";
import "./style.css";

function App(){
  const [m,setM]=useState(models[0]),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState(""),[busy,setBusy]=useState(false);
  const view=useRef(null);
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=m.size;view.current.getContext("2d").drawImage(film,0,0)}},[film,m]);
  const reset=()=>{setFilm(null);setScores(null);setMap(null);setPick(null);setStatus("")};

  async function load(file){
    if(!file||busy||m.pending)return;
    reset();setBusy(true);setStatus("Analyzing. The first run downloads the model (about 28 MB).");
    try{
      const c=toCanvas(await createImageBitmap(file),m.size);setFilm(c);
      setScores(await predict(m,c));setStatus("");
    }catch(e){console.error(e);setStatus("Could not analyze this file. Use a PNG or JPEG image and check your connection.")}
    setBusy(false);
  }
  async function show(k){
    if(busy)return;setBusy(true);setPick(k);setMap(null);
    try{setMap(await explain(m,film,k,scores[k],i=>setStatus(`Mapping evidence: ${i} of 49`)));setStatus("")}
    catch(e){setStatus("The heatmap failed. Select the finding to try again.")}
    setBusy(false);
  }
  const rows=scores&&m.labels.map((l,i)=>({l,i,p:scores[i]})).filter(r=>r.l).sort((a,b)=>b.p-a.p).slice(0,8);

  return <main>
    <header><h1>MedSight AI</h1><p>Medical image analysis that runs in your browser. Your images never leave your device.</p></header>
    <nav aria-label="Choose a model">{models.map(x=>
      <button key={x.id} disabled={x.pending||busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
        {x.name}{x.pending&&<small>Coming soon</small>}</button>)}</nav>
    <div className="bench">
      <label className="film" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
        <input type="file" accept="image/png,image/jpeg" onChange={e=>{load(e.target.files[0]);e.target.value=""}}/>
        {film?<div className="stack"><canvas ref={view}/>{map&&<div className="heat">{map.map((v,i)=><i key={i} style={{opacity:v*.65}}/>)}</div>}</div>
          :<span>Drop a frontal chest X-ray here, or click to choose one</span>}
      </label>
      <section aria-live="polite">
        <h2>Findings</h2>
        <p>{status||(rows?"Select a finding to see which regions drive it.":m.note)}</p>
        {rows?.map(r=><button className="row" key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
          <span>{r.l.replaceAll("_"," ")}</span><b>{r.p.toFixed(2)}</b><em style={{width:r.p*100+"%"}} className={r.p>=.5?"high":""}/></button>)}
        {rows&&<p className="fine">Scores are model outputs, not probabilities of disease. Above 0.50 means past the model’s flagging threshold. The model always returns scores, even for images that are not chest X-rays.</p>}
      </section>
    </div>
    <footer>Research demonstration, not a medical device. Do not use it to make clinical decisions. <a href="https://github.com/AbdullahSattorovv/MedSight-AI">Source code and model credits</a></footer>
  </main>;
}
createRoot(document.getElementById("root")).render(<App/>);
