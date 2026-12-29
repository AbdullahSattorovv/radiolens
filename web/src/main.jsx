import React,{useState,useRef,useEffect} from "react";
import {createRoot} from "react-dom/client";
import models from "./models.json";
import {toCanvas,predict,explain,stability,loadLocal,isColour} from "./infer";
import "./style.css";

const REPO="https://github.com/AbdullahSattorovv/radiolens";
// Mean Brier score over 30 stratified splits (see README).
const BENCH=[["Logistic regression",.0199],["MC-dropout residual MLP",.0232],["Logistic + Platt",.0256],["Gradient boosting + Platt",.03],["Random forest + isotonic",.0317]];
const GROUPS=[...new Set(models.map(m=>m.group))];
const flag=(p,r)=>r&&r[0]<.5&&r[1]>=.5?"review":p>=.5?"flagged":"low";
const WORD={review:"Needs review",flagged:"Flagged",low:"Below threshold"};
const ZERO={rot:0,blur:0,noise:0};
function perturb(src,{rot,blur,noise}){
  const n=src.width,c=document.createElement("canvas");c.width=c.height=n;
  const x=c.getContext("2d");x.filter=`blur(${blur}px)`;
  x.translate(n/2,n/2);x.rotate(rot*Math.PI/180);x.drawImage(src,-n/2,-n/2);
  if(noise){const d=x.getImageData(0,0,n,n);let seed=7;
    for(let i=0;i<d.data.length;i+=4){seed=(seed*16807)%2147483647;const e=(seed/2147483647-.5)*noise;for(let k=0;k<3;k++)d.data[i+k]+=e}
    x.putImageData(d,0,0)}
  return c;
}
const pct=v=>(v*100).toFixed(1)+"%";

function App(){
  const [m,setM]=useState(models[0]),[loaded,setLoaded]=useState({}),[film,setFilm]=useState(null),[scores,setScores]=useState(null);
  const [range,setRange]=useState(null),[map,setMap]=useState(null),[pick,setPick]=useState(null),[status,setStatus]=useState("");
  const [busy,setBusy]=useState(false),[alpha,setAlpha]=useState(.65),[info,setInfo]=useState({});
  const [knob,setKnob]=useState(ZERO),[test,setTest]=useState(null),[inv,setInv]=useState(false);
  const view=useRef(null),ready=!m.pending||loaded[m.id];
  useEffect(()=>{if(film&&view.current){view.current.width=view.current.height=film.width;view.current.getContext("2d").drawImage(film,0,0)}},[film]);
  const reset=()=>{setFilm(null);setScores(null);setRange(null);setMap(null);setPick(null);setStatus("");setInfo({});setKnob(ZERO);setTest(null)};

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
      setStatus("Checking score stability");setRange(await stability(m,c,s));
      const top=s.indexOf(Math.max(...s));setPick(top);
      setMap(await explain(m,c,top,s[top],i=>setStatus(`Mapping evidence ${i}/49`)));setStatus("");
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
  async function probe(){
    if(busy)return;setBusy(true);setStatus("Rescoring");
    try{const c=perturb(film,knob);setTest({c,p:(await predict(m,c))[pick]});setStatus("")}
    catch(e){console.error(e);setStatus("Rescoring failed.")}
    setBusy(false);
  }
  function report(){
    const data={model:m.name,architecture:m.arch,weights:loaded[m.id]??m.source,created:new Date().toISOString(),
      findings:m.labels.map((l,i)=>({label:l,score:+scores[i].toFixed(4),status:WORD[flag(scores[i],range?.[i])],range:range?.[i].map(v=>+v.toFixed(4))})),notice:"Research output. Not a diagnosis."};
    const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:"application/json"}));
    a.download="radiolens-report.json";a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
  }
  const rows=scores&&m.labels.map((l,i)=>({l,i,p:scores[i]})).sort((a,b)=>b.p-a.p).slice(0,8);

  return <>
    <header><strong>radiolens</strong><nav><a href="#benchmark">Benchmark</a><a href={REPO}>GitHub</a></nav></header>
    <main>
      <div className="intro"><h1>See what the model sees</h1><p>Medical image AI that runs on your device.</p></div>
      <div className="tabs" role="group" aria-label="Models">{models.map(x=>
        <button key={x.id} disabled={busy} aria-pressed={x.id===m.id} onClick={()=>{setM(x);reset()}}>
          {x.name}<small>{!x.pending||loaded[x.id]?"Ready":"Load weights"}</small></button>)}</div>

      <div className="station">
        <section className="view" onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();load(e.dataTransfer.files[0])}}>
          <label className={"film"+(busy&&!map?" scan":"")}>
            <input type="file" accept={ready?"image/png,image/jpeg":".onnx"} onChange={e=>{(ready?load:weights)(e.target.files[0]);e.target.value=""}}/>
            {film?<><canvas ref={view} className={inv?"inv":""}/>{map&&<span className="heat">{map.map((v,i)=><i key={i} style={{opacity:v*alpha}}/>)}</span>}</>
              :<span className="hint"><b>{ready?"Drop a scan":"Add model weights"}</b>{ready?m.input:"Choose an .onnx file"}</span>}
          </label>
          <div className="tools">
            {m.sample&&<button disabled={busy} onClick={sample}>Try sample</button>}
            {film&&<button aria-pressed={inv} onClick={()=>setInv(!inv)}>Invert view</button>}
            {map&&<label>Heatmap<input type="range" min="0" max="1" step=".05" value={alpha} onChange={e=>setAlpha(+e.target.value)}/></label>}
          </div>
        </section>

        <section className="panel">
          <h2>{rows?"Findings":m.name}</h2>
          <p role="status">{status||(rows?"Select a finding to map its evidence.":ready?m.note:"No weights bundled. Load an ONNX file to run this model.")}</p>
          {info.warn&&<p className="warn">This looks like a colour image, not an X-ray. Scores are unreliable.</p>}
          {rows?.map(r=>{const f=flag(r.p,range?.[r.i]);return <button className={"row "+f} key={r.i} aria-pressed={pick===r.i} disabled={busy} onClick={()=>{setTest(null);show(r.i)}}>
            <span>{r.l.replaceAll("_"," ")}</span><small>{WORD[f]}</small><b>{r.p.toFixed(2)}</b>
            <span className="track"><em style={{width:pct(r.p)}}/>{range&&<u style={{left:pct(range[r.i][0]),width:pct(range[r.i][1]-range[r.i][0])}}/>}</span></button>})}
          {!rows&&<ul>{m.labels.map(l=><li key={l}>{l.replaceAll("_"," ")}</li>)}</ul>}
        </section>
      </div>

      {rows&&range&&pick!=null&&<section className="lab">
        <div><h2>Robustness test</h2><p>Degrade the image and rescore {m.labels[pick].replaceAll("_"," ")}.</p></div>
        <div className="knobs">{[["rot","Rotation",15],["blur","Blur",3],["noise","Noise",80]].map(([k,n,max])=>
          <label key={k}>{n}<input type="range" min="0" max={max} step={k==="blur"?.25:1} value={knob[k]} onChange={e=>{setKnob({...knob,[k]:+e.target.value});setTest(null)}}/></label>)}
          <button disabled={busy} onClick={probe}>Rescore</button></div>
        <output>{test?<>{scores[pick].toFixed(2)} to <b>{test.p.toFixed(2)}</b></>:scores[pick].toFixed(2)}</output>
      </section>}

      {rows&&<div className="meta"><span>{m.arch}, {m.size} px, {info.ms} ms</span>
        <span>Scores are not disease probabilities.</span><button disabled={busy} onClick={report}>Download report</button></div>}

      <section id="benchmark">
        <div><h2>The simpler model won</h2><p>Wisconsin breast cancer data, 30 splits. Logistic regression was selected 26 times.</p></div>
        <table><caption>Brier score, lower is better</caption><tbody>{BENCH.map(([n,v])=>
          <tr key={n}><th scope="row">{n}</th><td><span style={{width:v/.0317*100+"%"}}/></td><td>{v.toFixed(4)}</td></tr>)}</tbody></table>
      </section>
    </main>
    <footer>Research use only. Not a medical device. <a href={REPO+"/blob/main/NOTICE"}>Model and data credits</a></footer>
  </>;
}
createRoot(document.getElementById("root")).render(<App/>);
