"""Interactive demo for the whole project.

    python app.py          then open http://127.0.0.1:5000

Three things you can do:

  1  Predict a treatment   choose factors / genes yourself and see what the network
                           predicts, including combinations it never saw in training.
  2  Classify a cell       take a real cell and watch the optimistic model and the
                           honest model disagree.
  3  Results               every number from the project, with the ablation table.

Nothing is trained here. Every model is read from models/ and the data comes from
demo_cache.npz, so the whole app runs in about 100 MB.
"""
import os
import json
import threading

import numpy as np
import torch
import joblib
from flask import Flask, jsonify, request, Response

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import CVAE, MLP, DEVICE

HERE = os.path.dirname(os.path.abspath(__file__))
C = np.load(os.path.join(HERE, "demo_cache.npz"), allow_pickle=True)
MAN = json.load(open(os.path.join(HERE, "models", "MANIFEST.json")))
RESULTS = json.load(open(os.path.join(HERE, "results", "results.json")))
ABLATION = json.load(open(os.path.join(HERE, "results", "ablation.json")))
ERRORS = json.load(open(os.path.join(HERE, "results", "error_analysis.json")))

app = Flask(__name__)
_models, _lock = {}, threading.Lock()

YAM_FACTORS = [str(x) for x in C["yam_factors"]]
YAM_COMBS = [str(x) for x in C["yam_combs"]]
YAM_HELD = [str(x) for x in C["yam_heldout"]]
YAM_GENES = np.array([str(x) for x in C["yam_genes"]])
NOR_VOCAB = [str(x) for x in C["nor_vocab"]]
NOR_LABELS = [str(x) for x in C["nor_labels"]]
NOR_HELD = [str(x) for x in C["nor_heldout"]]
NOR_GENES = np.array([str(x) for x in C["nor_genes"]])


def get_model(name):
    with _lock:
        if name in _models:
            return _models[name]
        path = os.path.join(HERE, "models", name)
        info = MAN[name]
        if info["kind"] == "sklearn":
            m = joblib.load(path)
        else:
            blob = torch.load(path, map_location="cpu", weights_only=False)
            arch = blob.get("arch", info.get("arch", {}))
            if info["cls"] == "MLP":
                m = MLP(arch["g"], arch["n_class"])
            else:
                m = CVAE(arch["g"], cond_dim=arch.get("cond_dim", 0),
                         n_batch=arch.get("n_batch", 0))
            m.load_state_dict(blob["state_dict"])
            m.eval().to(DEVICE)
            m = (m, blob)
        _models[name] = m
        return m


@torch.no_grad()
def counterfactual(model_file, ctrl_lognorm, cond_vec):
    """Encode real control cells, force the chosen treatment, decode. Returns CP10K mean."""
    m, _ = get_model(model_file)
    X = torch.from_numpy(np.ascontiguousarray(ctrl_lognorm))
    c = torch.from_numpy(np.tile(cond_vec, (len(X), 1)).astype(np.float32))
    out = []
    for i in range(0, len(X), 256):
        mu, _lv = m.encode(X[i:i + 256].to(DEVICE))
        out.append((m.decode_scale(mu, c[i:i + 256].to(DEVICE)) * 1e4).cpu().numpy())
    return np.concatenate(out).mean(0)


def top_genes(shift, names, k=12):
    up = np.argsort(-shift)[:k]
    dn = np.argsort(shift)[:k]
    return ([{"gene": str(names[i]), "value": round(float(shift[i]), 3)} for i in up],
            [{"gene": str(names[i]), "value": round(float(shift[i]), 3)} for i in dn])


# =====================================================================
@app.post("/api/predict")
def api_predict():
    q = request.get_json(force=True)
    ds = q.get("dataset", "yamanaka")

    if ds == "yamanaka":
        chosen = [f for f in q.get("factors", []) if f in YAM_FACTORS]
        name = "".join(f for f in YAM_FACTORS if f in chosen) or "NT"
        cond = np.array([1.0 if f in chosen else 0.0 for f in YAM_FACTORS], np.float32)
        ctrl = C["yam_ctrl_lognorm"]
        ctrl_mean = C["yam_ctrl_mean"]
        genes = YAM_GENES
        model_file = ("yam_cvae_loco.pt" if q.get("model", "loco") == "loco"
                      else "yam_cvae.pt")
        held = name in YAM_HELD
        unseen = held if model_file == "yam_cvae_loco.pt" else False
        combs, reals = YAM_COMBS, C["yam_real_mean"]
        ncells = C["yam_n_cells"]
    else:
        chosen = [g for g in q.get("genes", []) if g in NOR_VOCAB]
        if not chosen:
            return jsonify(error="choose at least one gene"), 400
        name = "+".join(sorted(chosen))
        cond = np.zeros(len(NOR_VOCAB), np.float32)
        for g in chosen:
            cond[NOR_VOCAB.index(g)] = 1.0
        ctrl = C["nor_ctrl_lognorm"]
        ctrl_mean = C["nor_ctrl_mean"]
        genes = NOR_GENES
        model_file = "nor_cvae_loco.pt"
        held = name in NOR_HELD
        unseen = held
        combs, reals = NOR_LABELS, C["nor_real_mean"]
        ncells = C["nor_n_cells"]

    pred = counterfactual(model_file, ctrl, cond)
    shift = pred - ctrl_mean
    up, dn = top_genes(shift, genes)

    out = dict(combination=name, n_factors=len(chosen), model=model_file,
               unseen_by_model=bool(unseen), held_out_set=bool(held),
               top_up=up, top_down=dn,
               predicted_magnitude=round(float(np.linalg.norm(shift)), 2))

    if name in combs:
        i = combs.index(name)
        real_shift = reals[i] - ctrl_mean
        r = (0.0 if shift.std() < 1e-12 or real_shift.std() < 1e-12
             else float(np.corrcoef(shift, real_shift)[0, 1]))
        ru, rd = top_genes(real_shift, genes)
        out.update(has_truth=True, correlation=round(r, 4),
                   real_cells=int(ncells[i]),
                   real_magnitude=round(float(np.linalg.norm(real_shift)), 2),
                   real_up=ru, real_down=rd,
                   scatter=[[round(float(a), 3), round(float(b), 3)]
                            for a, b in zip(real_shift[::4], shift[::4])])
    else:
        out.update(has_truth=False,
                   note="No real cells with this exact combination, so there is nothing "
                        "to compare against. The prediction is still shown.")
    return jsonify(out)


@app.get("/api/cell")
def api_cell():
    i = int(request.args.get("i", -1))
    n = len(C["yam_sample_lognorm"])
    if i < 0:
        i = int(np.random.randint(n))
    i = max(0, min(i, n - 1))
    return jsonify(index=i, total=n,
                   age=str(C["yam_sample_age"][i]),
                   combination=str(C["yam_sample_comb"][i]),
                   library=str(C["yam_sample_lib"][i]))


@app.post("/api/classify")
def api_classify():
    i = int(request.get_json(force=True).get("index", 0))
    x = C["yam_sample_lognorm"][i:i + 1].astype(np.float32)
    truth = str(C["yam_sample_age"][i])
    rows = []
    for fname, label in (("yam_mlp_age_random.pt", "MLP, random split (optimistic)"),
                         ("yam_mlp_age_holdout_experiment_0.pt",
                          "MLP, never saw experiment 0 (honest)"),
                         ("yam_mlp_age_holdout_experiment_1.pt",
                          "MLP, never saw experiment 1 (honest)")):
        m, blob = get_model(fname)
        xs = (x - blob["scaler_mean"]) / np.maximum(blob["scaler_scale"], 1e-8)
        with torch.no_grad():
            p = torch.softmax(m(torch.from_numpy(xs.astype(np.float32)).to(DEVICE)), -1)
            p = p.cpu().numpy()[0]
        pred = ["Young", "Aged"][int(p.argmax())]
        rows.append(dict(model=label, file=fname, prediction=pred,
                         confidence=round(float(p.max()), 4), correct=bool(pred == truth),
                         trained_score=MAN[fname]["value"]))
    pl = get_model("yam_pca_logreg_age.joblib")
    pr = pl["clf"].predict(pl["pca"].transform(x))[0]
    rows.insert(0, dict(model="PCA + LogReg (not a neural network)",
                        file="yam_pca_logreg_age.joblib",
                        prediction=pl["classes"][int(pr)],
                        confidence=None,
                        correct=bool(pl["classes"][int(pr)] == truth),
                        trained_score=MAN["yam_pca_logreg_age.joblib"]["value"]))
    return jsonify(truth=truth, rows=rows)


@app.get("/api/meta")
def api_meta():
    return jsonify(
        factors=YAM_FACTORS, yam_heldout=YAM_HELD, yam_combs=YAM_COMBS,
        nor_vocab=NOR_VOCAB, nor_heldout=NOR_HELD,
        nor_pairs=[p for p in NOR_LABELS if "+" in p][:400],
        results=RESULTS, ablation=ABLATION,
        errors=ERRORS["per_combination"], tests=ERRORS["tests"],
        # the manifest entries already carry "file"; "classes" can be 237 long, so drop it
        models=[{"file": k, **{kk: vv for kk, vv in v.items()
                               if kk not in ("classes", "file")}}
                for k, v in sorted(MAN.items())])


@app.get("/")
def index():
    return Response(PAGE, mimetype="text/html")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Team 22 - model explorer</title>
<style>
 :root{--line:#ccc;--ink:#000;--mut:#555;--bg:#fff;--soft:#f4f4f4}
 *{box-sizing:border-box}
 body{margin:0;background:var(--bg);color:var(--ink);
      font:15px/1.55 Georgia,'Times New Roman',serif}
 .wrap{max-width:1080px;margin:0 auto;padding:22px 16px 60px}
 h1{font-size:23px;margin:0 0 2px}
 .sub{color:var(--mut);font-size:13.5px;margin-bottom:18px}
 .tabs{display:flex;gap:6px;border-bottom:2px solid var(--ink);margin-bottom:18px;
       flex-wrap:wrap}
 .tab{padding:8px 14px;cursor:pointer;border:1px solid var(--line);border-bottom:none;
      background:var(--soft);font-size:14px}
 .tab.on{background:var(--ink);color:#fff;border-color:var(--ink)}
 .panel{display:none}.panel.on{display:block}
 fieldset{border:1px solid var(--line);padding:12px 14px;margin:0 0 16px}
 legend{font-weight:bold;font-size:14px;padding:0 6px}
 label.chk{display:inline-block;margin:0 16px 8px 0;cursor:pointer;font-size:15px}
 button{font:inherit;font-size:14px;padding:7px 16px;border:1px solid var(--ink);
        background:var(--ink);color:#fff;cursor:pointer}
 button.alt{background:#fff;color:var(--ink)}
 button:disabled{opacity:.45;cursor:default}
 select,input[type=number]{font:inherit;font-size:14px;padding:5px;border:1px solid var(--line)}
 table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}
 th,td{text-align:left;padding:5px 8px;border-bottom:1px solid #e3e3e3;vertical-align:top}
 th{border-bottom:1.5px solid var(--ink);font-size:13px}
 td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
 .flag{display:inline-block;padding:3px 9px;border:1.5px solid var(--ink);font-size:12.5px;
       margin-right:8px}
 .flag.warn{background:var(--ink);color:#fff}
 .two{display:grid;grid-template-columns:1fr 1fr;gap:20px}
 @media(max-width:760px){.two{grid-template-columns:1fr}}
 .bar{height:9px;background:var(--ink);display:inline-block;vertical-align:middle}
 .bar.dn{background:#999}
 .muted{color:var(--mut);font-size:13px}
 .big{font-size:27px;font-weight:bold;font-variant-numeric:tabular-nums}
 .note{border-left:3px solid var(--ink);padding:7px 12px;background:var(--soft);
       font-size:13.5px;margin:10px 0}
 svg{max-width:430px;width:100%;height:auto;display:block;margin:0 auto}
 .pill{font-size:12px;border:1px solid var(--line);padding:2px 7px;margin-right:4px}
</style></head><body><div class="wrap">

<h1>Team 22 &mdash; model explorer</h1>
<div class="sub">Predicting the effect of unseen gene combinations. Nothing is trained
here: every model is loaded from disk.</div>

<div class="tabs">
  <div class="tab on" data-p="p1">1. Predict a treatment</div>
  <div class="tab" data-p="p2">2. Classify a real cell</div>
  <div class="tab" data-p="p3">3. All results</div>
  <div class="tab" data-p="p4">4. Ablation &amp; errors</div>
</div>

<!-- ============ 1 ============ -->
<div class="panel on" id="p1">
 <fieldset><legend>Choose a treatment yourself</legend>
  <div style="margin-bottom:10px">
   <label class="chk"><input type="radio" name="ds" value="yamanaka" checked> Yamanaka
     (4 factors)</label>
   <label class="chk"><input type="radio" name="ds" value="norman"> Norman (105 genes)</label>
  </div>

  <div id="yamBox">
   <div id="facs"></div>
   <div style="margin:8px 0">
    <label class="chk"><input type="radio" name="ym" value="loco" checked>
      use the model that held these combinations out</label>
    <label class="chk"><input type="radio" name="ym" value="full">
      use the model that saw everything</label>
   </div>
  </div>

  <div id="norBox" style="display:none">
   <div class="muted" style="margin-bottom:6px">Pick one or two genes. Pairs in
     <b>bold</b> were held out of training.</div>
   gene 1 <select id="g1"></select>
   &nbsp;&nbsp; gene 2 <select id="g2"></select>
   <div style="margin-top:8px" class="muted">Quick pick a held-out pair:
     <span id="quick"></span></div>
  </div>

  <div style="margin-top:12px">
   <button id="go">Predict</button>
   <span id="combname" class="muted" style="margin-left:12px"></span>
  </div>
 </fieldset>
 <div id="out1"></div>
</div>

<!-- ============ 2 ============ -->
<div class="panel" id="p2">
 <fieldset><legend>Take a real cell and ask four models</legend>
  <button id="rnd">Pick a random cell</button>
  <button class="alt" id="again" disabled>Ask the models</button>
  <span id="cellinfo" class="muted" style="margin-left:12px"></span>
 </fieldset>
 <div id="out2"></div>
</div>

<!-- ============ 3 ============ -->
<div class="panel" id="p3"><div id="out3"></div></div>

<!-- ============ 4 ============ -->
<div class="panel" id="p4"><div id="out4"></div></div>

<script>
const $=s=>document.querySelector(s), $$=s=>[...document.querySelectorAll(s)];
let META=null;

$$('.tab').forEach(t=>t.onclick=()=>{
  $$('.tab').forEach(x=>x.classList.remove('on'));
  $$('.panel').forEach(x=>x.classList.remove('on'));
  t.classList.add('on'); $('#'+t.dataset.p).classList.add('on');
});

function esc(s){return String(s).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));}
function fmt(v){return (v===null||v===undefined)?'':(typeof v==='number'?v:esc(v));}

function geneTable(title,rows,sign){
  const mx=Math.max(...rows.map(r=>Math.abs(r.value)),1e-9);
  return `<table><tr><th>${title}</th><th class="num">CP10K</th><th style="width:38%"></th></tr>`
   + rows.map(r=>`<tr><td>${esc(r.gene)}</td><td class="num">${r.value>0?'+':''}${r.value.toFixed(2)}</td>
      <td><span class="bar ${sign<0?'dn':''}" style="width:${Math.abs(r.value)/mx*100}%"></span></td></tr>`).join('')
   + `</table>`;
}

function scatterSVG(pts){
  if(!pts||!pts.length) return '';
  const W=430,H=330,P=44;
  // Equal axes, so the dashed diagonal means "perfect prediction". The limit comes from
  // a high percentile, not the maximum: a few very large real values would otherwise
  // squash every point into a thin band.
  const mags=pts.flat().map(Math.abs).sort((a,b)=>a-b);
  const lim=(mags[Math.floor(mags.length*0.98)]||1)*1.1;
  const sx=v=>P+(v+lim)/(2*lim)*(W-P-10), sy=v=>H-P-(v+lim)/(2*lim)*(H-P-16);
  let s=`<svg viewBox="0 0 ${W} ${H}" xmlns="http://www.w3.org/2000/svg">`;
  s+=`<line x1="${P}" y1="${sy(0)}" x2="${W-10}" y2="${sy(0)}" stroke="#bbb"/>`;
  s+=`<line x1="${sx(0)}" y1="16" x2="${sx(0)}" y2="${H-P}" stroke="#bbb"/>`;
  s+=`<line x1="${sx(-lim)}" y1="${sy(-lim)}" x2="${sx(lim)}" y2="${sy(lim)}"
       stroke="#000" stroke-dasharray="4 3"/>`;
  pts.forEach(p=>{s+=`<circle cx="${sx(p[0]).toFixed(1)}" cy="${sy(p[1]).toFixed(1)}" r="1.7"
       fill="#555" opacity=".55"/>`;});
  s+=`<text x="${W/2}" y="${H-8}" font-size="12" text-anchor="middle"
       font-family="Georgia,serif">real change (CP10K)</text>`;
  s+=`<text x="13" y="${H/2}" font-size="12" text-anchor="middle"
       font-family="Georgia,serif" transform="rotate(-90 13 ${H/2})">predicted change</text>`;
  s+=`</svg>`; return s;
}

async function predict(){
  const ds=$('input[name=ds]:checked').value;
  const body={dataset:ds};
  if(ds==='yamanaka'){
    body.factors=$$('#facs input:checked').map(c=>c.value);
    body.model=$('input[name=ym]:checked').value;
  }else{
    body.genes=[$('#g1').value,$('#g2').value].filter(v=>v&&v!=='-');
  }
  $('#go').disabled=true; $('#out1').innerHTML='<p class="muted">running the network...</p>';
  const r=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},
     body:JSON.stringify(body)});
  $('#go').disabled=false;
  const d=await r.json();
  if(d.error){$('#out1').innerHTML=`<p class="note">${esc(d.error)}</p>`;return;}

  let h=`<h3 style="margin:14px 0 6px">Treatment: ${esc(d.combination)}</h3>`;
  h+=d.unseen_by_model
    ? `<span class="flag warn">this model NEVER saw this combination</span>`
    : `<span class="flag">this combination was in training</span>`;
  h+=`<span class="flag">predicted size ${d.predicted_magnitude}</span>`;

  if(d.has_truth){
    h+=`<div class="two" style="margin-top:14px">
      <div><div class="muted">correlation with the real cells</div>
        <div class="big">${d.correlation>0?'+':''}${d.correlation.toFixed(3)}</div>
        <div class="muted">${d.real_cells} real cells carry this treatment<br>
          real effect size ${d.real_magnitude}, predicted ${d.predicted_magnitude}</div>
        <div class="note">${d.correlation>0.3?'The prediction follows the real change.':
          (d.correlation>0.1?'Weak agreement with reality.':
           'No real agreement &mdash; the model cannot predict this one.')}</div></div>
      <div>${scatterSVG(d.scatter)}</div></div>`;
  } else {
    h+=`<div class="note">${esc(d.note)}</div>`;
  }
  h+=`<div class="two" style="margin-top:6px">
       <div>${geneTable('genes the model turns UP',d.top_up,1)}</div>
       <div>${geneTable('genes the model turns DOWN',d.top_down,-1)}</div></div>`;
  if(d.has_truth){
    h+=`<div class="muted" style="margin-top:4px">For comparison, what really happens:</div>
        <div class="two"><div>${geneTable('really UP',d.real_up,1)}</div>
        <div>${geneTable('really DOWN',d.real_down,-1)}</div></div>`;
  }
  $('#out1').innerHTML=h;
}

function syncName(){
  const ds=$('input[name=ds]:checked').value;
  if(ds!=='yamanaka'){$('#combname').textContent='';return;}
  const f=$$('#facs input:checked').map(c=>c.value).join('')||'NT';
  const held=META.yam_heldout.includes(f);
  $('#combname').textContent=`combination: ${f}`+(held?'  (held out of the LOCO model)':'');
}

async function boot(){
  META=await (await fetch('/api/meta')).json();
  $('#facs').innerHTML=META.factors.map(f=>
    `<label class="chk"><input type="checkbox" value="${f}"> ${f}</label>`).join('');
  $$('#facs input').forEach(c=>c.onchange=syncName);
  $$('input[name=ds]').forEach(r=>r.onchange=()=>{
    const y=$('input[name=ds]:checked').value==='yamanaka';
    $('#yamBox').style.display=y?'':'none'; $('#norBox').style.display=y?'none':'';
    syncName();
  });
  const opts='<option value="-">-</option>'+META.nor_vocab.map(g=>`<option>${g}</option>`).join('');
  $('#g1').innerHTML=opts; $('#g2').innerHTML=opts;
  $('#quick').innerHTML=META.nor_heldout.map(p=>
    `<a href="#" class="pill" data-p="${p}">${p}</a>`).join(' ');
  $$('#quick a').forEach(a=>a.onclick=e=>{
    e.preventDefault(); const [x,y]=a.dataset.p.split('+');
    $('#g1').value=x; $('#g2').value=y||'-';
  });
  $('#go').onclick=predict; syncName();

  // tab 3
  const nice={balanced_accuracy:'balanced accuracy',explained_variance:'explained variance',
    pearson_r_mean_shift:'Pearson r',batch_probe_balanced_accuracy:'batch probe accuracy'};
  $('#out3').innerHTML=`<h3>Every experiment</h3><table>
    <tr><th>experiment</th><th>dataset</th><th>metric</th><th class="num">value</th>
    <th class="num">chance</th></tr>`+
    META.results.map(r=>`<tr><td>${esc(r.experiment)}</td><td>${esc(r.dataset||'')}</td>
      <td>${esc(nice[r.metric]||r.metric||'')}</td><td class="num">${fmt(r.value)}</td>
      <td class="num">${fmt(r.chance??'')}</td></tr>`).join('')+`</table>
    <h3>Saved models you can load</h3><table>
    <tr><th>file</th><th>model</th><th class="num">score</th></tr>`+
    META.models.map(m=>`<tr><td>${esc(m.file)}</td><td>${esc(m.model||'')}</td>
      <td class="num">${fmt(m.value)}</td></tr>`).join('')+`</table>`;

  // tab 4
  let g='',cur='';
  META.ablation.forEach(a=>{ if(a.group!==cur){cur=a.group;
      g+=`<tr><td colspan="4" style="padding-top:10px"><b>${esc(cur)}</b></td></tr>`;}
    g+=`<tr><td style="padding-left:16px">${esc(a.setting)}</td><td>${esc(a.metric)}</td>
        <td class="num">${fmt(a.value)}</td><td>${esc(a.direction)}</td></tr>`;});
  const t=META.tests;
  $('#out4').innerHTML=`<h3>Ablation &mdash; what each piece is worth</h3>
    <table><tr><th>setting</th><th>metric</th><th class="num">value</th>
    <th>direction</th></tr>${g}</table>
    <h3>Error analysis &mdash; which combinations fail, and why</h3>
    <div class="note">Across both datasets the score follows the signal-to-noise of the
      real effect (Spearman rho = ${t.both.snr.spearman_rho}, p = ${t.both.snr.p}) and
      <b>not</b> the number of cells (rho = ${t.both.n_cells.spearman_rho},
      p = ${t.both.n_cells.p}).</div>
    <table><tr><th>dataset</th><th>combination</th><th class="num">cells</th>
      <th class="num">effect size</th><th class="num">SNR</th>
      <th class="num">r achieved</th></tr>`+
    META.errors.map(e=>`<tr><td>${esc(e.dataset)}</td><td>${esc(e.combination)}</td>
      <td class="num">${e.n_cells}</td><td class="num">${e.effect_size}</td>
      <td class="num">${e.snr}</td>
      <td class="num">${e.r>0?'+':''}${Number(e.r).toFixed(3)}</td></tr>`).join('')+`</table>`;
}

// tab 2
let CUR=null;
$('#rnd').onclick=async()=>{
  const d=await (await fetch('/api/cell')).json(); CUR=d;
  $('#cellinfo').textContent=`cell #${d.index} of ${d.total} - really ${d.age}, `
    +`treatment ${d.combination}, library ${d.library}`;
  $('#again').disabled=false; $('#out2').innerHTML='';
};
$('#again').onclick=async()=>{
  $('#out2').innerHTML='<p class="muted">asking the models...</p>';
  const r=await fetch('/api/classify',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({index:CUR.index})});
  const d=await r.json();
  $('#out2').innerHTML=`<h3>The true answer is: ${esc(d.truth)}</h3><table>
   <tr><th>model</th><th>says</th><th class="num">confidence</th><th></th>
   <th class="num">its test score</th></tr>`+
   d.rows.map(x=>`<tr><td>${esc(x.model)}</td><td><b>${esc(x.prediction)}</b></td>
     <td class="num">${x.confidence===null?'-':x.confidence.toFixed(3)}</td>
     <td>${x.correct?'correct':'WRONG'}</td>
     <td class="num">${fmt(x.trained_score)}</td></tr>`).join('')+`</table>
   <div class="note">The first two models score about 0.98 on a random split. The honest
     models, which never saw one whole experiment, score much lower. Press the button a
     few times: you will find cells where the optimistic model is right and the honest
     one is wrong.</div>`;
};

boot();
</script></div></body></html>"""


if __name__ == "__main__":
    print("open  http://127.0.0.1:5000")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
