import React from "react";
import bench from "../../artifacts/repeated_splits.json";

const NAMES={"LogisticRegression":"Logistic regression","LogisticRegression+Platt":"Logistic + Platt","RandomForest+Isotonic":"Random forest + isotonic"};
const pct=v=>(v*100).toFixed(1)+"%";

export default function Evidence(){
  const rows=Object.entries(bench.models),top=Math.max(...rows.map(([,v])=>v.brier.mean));
  const lr=bench.models.LogisticRegression;
  return <>
    <section className="band">
      <h2>How a result is produced</h2>
      <ol className="steps">
        <li><b>Preprocess</b>Center crop, resize to 224 px, scale to the training intensity range.</li>
        <li><b>Infer</b>DenseNet121 from TorchXRayVision runs on your device through ONNX Runtime Web.</li>
        <li><b>Threshold</b>Each score is rescaled so 0.50 is that finding’s operating point.</li>
        <li><b>Explain and stress</b>Occlusion maps show influential regions. Perturbations show unstable scores.</li>
      </ol>
    </section>
    <section className="band">
      <h2>Research benchmark: does the neural network earn its complexity?</h2>
      <p>A separate tabular study (Wisconsin Diagnostic Breast Cancer, {bench.seeds} stratified splits). It does not evaluate the X-ray model above. Lower Brier score is better.</p>
      <table><thead><tr><th>Model</th><th>Mean Brier score</th><th>AUROC</th><th>Selected</th></tr></thead><tbody>
        {rows.map(([k,v])=><tr key={k}><th scope="row">{NAMES[k]??k.replaceAll("_"," ")}</th>
          <td><i style={{width:v.brier.mean/top*60+"%"}}/>{v.brier.mean.toFixed(4)}</td><td>{v.auroc.mean.toFixed(4)}</td><td>{v.times_selected}/{bench.seeds}</td></tr>)}
      </tbody></table>
      <p><strong>Conformal coverage hides a class gap.</strong> With one shared threshold, logistic regression covers {pct(lr.marginal_malignant_coverage.mean)} of malignant and {pct(lr.marginal_benign_coverage.mean)} of benign cases. Per-class thresholds give {pct(lr.classwise_malignant_coverage.mean)} and {pct(lr.classwise_benign_coverage.mean)}.</p>
    </section>
  </>;
}
