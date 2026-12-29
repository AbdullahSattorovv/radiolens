import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain,stability} from "./infer";
import {inputWarnings} from "./lib";
import Evidence from "./Evidence";
import "./style.css";

const m=models[0], REPO="https://github.com/AbdullahSattorovv/radiolens";
const nice=l=>l.replaceAll("_"," ");

function App(){
  const [film,setFilm]=useState(null),[scores,setScores]=useState(null),[warn,setWarn]=useState([]),[ms,setMs]=useState(0);
  const [map,setMap]=useState(null),[pick,setPick]=useState(null),[stab,setStab]=useState(null);
  const [status,setStatus]=useState(""),[busy,setBusy]=useState(false),[all,setAll]=useState(false);
  const [opacity,setOpacity]=useState(.6),[bright,setBright]=useState(1),[contrast,setContrast]=useState(1),[invert,setInvert]=useState(false);
  const view=useRef(null),heat=useRef(null);

  useEffect(()=>{if(film&&view.current)view.current.getContext("2d").drawImage(film,0,0)},[film]);
  useEffect(()=>{
    if(!map||!heat.current)return;
    const x=heat.current.getContext("2d"),d=x.createImageData(7,7);
    map.forEach((v,i)=>d.data.set([255,Math.round(90+150*v),40,Math.round(255*v)],4*i));
    x.putImageData(d,0,0);
  },[map]);

  async function run(task,fail){
    setBusy(true);
    try{await task();setStatus("")}catch(e){console.error(e);setStatus(fail)}
    setBusy(false);
  }
  function load(file){
    if(!file||busy)return;
    setFilm(null);setScores(null);setMap(null);setPick(null);setStab(null);setWarn([]);setAll(false);
    setStatus("Analyzing. The first run downloads the model (about 28 MB).");
    run(async()=>{
      const img=await createImageBitmap(file),c=toCanvas(img,m.size);
      setFilm(c);setWarn(inputWarnings(c.getContext("2d").getImageData(0,0,m.size,m.size).data,img.width,img.height));
      const t=performance.now();setScores(await predict(m,c));setMs(Math.round(performance.now()-t));
    },"Could not analyze this file. Use a PNG or JPEG image and check your connection.");
  }
  const show=k=>{setPick(k);setMap(null);run(async()=>setMap(await explain(m,film,k,scores[k],i=>setStatus(`Mapping evidence: ${i} of 49`))),"The heatmap failed. Select the finding to try again.")};
  const stress=()=>run(async()=>setStab(await stability(m,film,scores,(i,n)=>setStatus(`Stress test: ${i} of ${n}`))),"The stress test failed. Try again.");

  function save(){
    const report={model:"densenet121-res224-all (TorchXRayVision)",notForClinicalUse:true,inferenceMs:ms,inputWarnings:warn,
      findings:m.labels.map((l,i)=>l&&{finding:nice(l),score:scores[i],aboveOperatingPoint:scores[i]>=.5,perturbation:stab?.[i]??null}).filter(Boolean)};
    const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(report,null,2)],{type:"application/json"}));
    a.download="radiolens-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const ranked=scores?m.labels.map((l,i)=>({l,i,p:scores[i]})).filter(r=>r.l).sort((a,b)=>b.p-a.p):[];
  const flagged=ranked.filter(r=>r.p>=.5).length;

  return <main>
    <header><a className="brand" href="./">radiolens</a><a href={REPO}>View source</a></header>
    <div className="intro"><h1>Chest X-ray AI you can question</h1>
      <p>See what a DenseNet121 flags, which regions drive each score, and whether the score survives small changes to the image. Your image never leaves your device.</p></div>

    <div className="station">
      <div className="viewer">
        <label className="film" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
          <input type="file" accept="image/png,image/jpeg" onChange={e=>{load(e.target.files[0]);e.target.value=""}}/>
          {film?<div className="stack">
              <canvas ref={view} width={m.size} height={m.size} style={{filter:`brightness(${bright}) contrast(${contrast}) invert(${+invert})`}}/>
              {map&&<canvas ref={heat} width="7" height="7" style={{opacity}}/>}
            </div>
            :<span><strong>Open a frontal chest X-ray</strong>Drop a PNG or JPEG here, or click to choose</span>}
        </label>
        <div className="tools">
          <label>Brightness<input type="range" min=".5" max="1.6" step=".05" value={bright} onChange={e=>setBright(+e.target.value)}/></label>
          <label>Contrast<input type="range" min=".5" max="2" step=".05" value={contrast} onChange={e=>setContrast(+e.target.value)}/></label>
          <label>Heatmap<input type="range" min="0" max="1" step=".05" value={opacity} disabled={!map} onChange={e=>setOpacity(+e.target.value)}/></label>
          <button aria-pressed={invert} onClick={()=>setInvert(!invert)}>Invert</button>
        </div>
        <p className="fine">Display controls change the view only, not the model input.</p>
      </div>

      <section className="panel" aria-live="polite">
        <h2>Findings</h2>
        <p>{status||(scores?`${flagged} of ${ranked.length} above the operating point. Inference took ${ms} ms.`:"Scores appear here after you open an image.")}</p>
        {warn.map(w=><p className="warn" key={w}>{w}</p>)}
        {ranked.slice(0,all?99:7).map(r=>{const s=stab?.[r.i];return <button className="row" key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>show(r.i)}>
          <span>{nice(r.l)}</span><b>{r.p.toFixed(2)}</b>
          <span className="track"><em className={r.p>=.5?"high":""} style={{width:r.p*100+"%"}}/>{s&&<u style={{left:s.min*100+"%",width:(s.max-s.min)*100+"%"}}/>}</span>
          {s&&<small className={s.flips?"warn":""}>{s.min.toFixed(2)} to {s.max.toFixed(2)}{s.flips?", crosses the operating point":""}</small>}
        </button>})}
        {scores&&<>
          <div className="actions"><button onClick={stress} disabled={busy||!!stab}>Run stress test</button><button onClick={save} disabled={busy}>Download report</button>
            <button onClick={()=>setAll(!all)}>{all?"Show top 7":"Show all findings"}</button></div>
          <p className="fine">Select a finding to map its evidence. Scores are not probabilities of disease, and the model returns scores even for images that are not chest X-rays.</p></>}
      </section>
    </div>
    <Evidence/>
    <footer>Research demonstration, not a medical device. Do not use it to make clinical decisions. <a href={REPO+"/blob/main/MODEL_CARD.md"}>Model card</a></footer>
  </main>;
}
createRoot(document.getElementById("root")).render(<App/>);
