# Web app

`npm install && npm run dev` to develop; `npm run build` writes the site to `../docs`.

## Add a model
1. Export it to ONNX (input NCHW) and save it as `public/models/<id>.onnx`.
2. In `src/models.json`, set its labels and preprocessing to match training, then remove `pending`.
3. Record its source and license in `../NOTICE`. Only use weights whose license allows it.
