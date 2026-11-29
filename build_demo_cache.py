"""Precompute a small cache so the demo app does not need the full datasets.

Loading Norman normally costs about 700 MB. This machine often has under 500 MB free, so
the app must never do that. Everything the app actually needs is small:

  - a few hundred real control cells, to encode
  - the real mean profile of each combination, to compare a prediction against
  - gene names and the treatment vocabulary
  - a sample of labelled cells for the classifier demo

That is roughly 25 MB instead of 700 MB. Written once to demo_cache.npz.
"""
import os
import sys
import json

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import DATA, OBS, SEED, MSC_LIB, FACTORS, parse_norman

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "demo_cache.npz")

# ALL control cells are kept. Using a subsample changes the predicted mean enough to
# move the reported correlation (SOKM went 0.536 -> 0.450 with 600 cells), and the demo
# must reproduce the numbers in the report. The cost is about 80 MB, which is affordable.
N_CTRL = None
N_SAMPLE = 500        # labelled cells kept for the classifier demo
rng = np.random.RandomState(SEED)
blob = {}

# =====================================================================
# YAMANAKA
# =====================================================================
print("=== Yamanaka ===")
counts = np.load(os.path.join(DATA, "msc_screen__X_counts_hvg.npy")).astype(np.float32)
obs = pd.read_parquet(os.path.join(OBS, "msc_screen__obs.parquet"))
idx = "barcode" if "barcode" in obs.columns else "_index"
obs = obs.rename(columns={idx: "cell"}).reset_index(drop=True)
obs["library"] = obs["cell"].str.replace(r"^[ACGT]+", "", regex=True).map(MSC_LIB)
obs["comb"] = obs["combination_short"].astype(str)
obs["age"] = obs["age"].astype(str)

size = np.maximum(counts.sum(1), 1).astype(np.float32)
lognorm = np.log1p(counts / size[:, None] * 1e4).astype(np.float32)
cp10k = counts / size[:, None] * 1e4

comb = obs["comb"].to_numpy()
ctrl = np.where(comb == "NT")[0]
sel_ctrl = ctrl if N_CTRL is None else np.sort(
    rng.choice(ctrl, min(N_CTRL, len(ctrl)), replace=False))

combs = sorted(set(comb))
real_mean = np.stack([cp10k[comb == c].mean(0) for c in combs]).astype(np.float32)
n_cells = np.array([int((comb == c).sum()) for c in combs], dtype=np.int32)

sel_s = np.sort(rng.choice(len(obs), N_SAMPLE, replace=False))

def gene_names(path, n):
    """The two HVG files use different column names ('gene' vs 'symbol')."""
    d = pd.read_csv(path)
    col = "symbol" if "symbol" in d.columns else d.columns[-1]
    g = d[col].to_numpy()
    assert len(g) == n, f"{path}: expected {n} gene names, got {len(g)}"
    return g


genes = gene_names(os.path.join(DATA, "msc_screen__hvg_genes.csv"), counts.shape[1])

blob.update(
    yam_ctrl_lognorm=lognorm[sel_ctrl],
    yam_ctrl_mean=cp10k[ctrl].mean(0).astype(np.float32),
    yam_combs=np.array(combs, dtype=object),
    yam_real_mean=real_mean,
    yam_n_cells=n_cells,
    yam_sample_lognorm=lognorm[sel_s],
    yam_sample_age=obs["age"].to_numpy()[sel_s].astype(object),
    yam_sample_comb=comb[sel_s].astype(object),
    yam_sample_lib=obs["library"].to_numpy()[sel_s].astype(object),
    yam_genes=genes.astype(object),
    yam_factors=np.array(FACTORS, dtype=object),
    yam_heldout=np.array(["SOKM", "SOK", "OM", "SK", "M"], dtype=object),
)
print(f"  {len(combs)} combinations, {len(ctrl)} control cells "
      f"({len(sel_ctrl)} kept), {len(obs)} cells total")
del counts, lognorm, cp10k
import gc; gc.collect()

# =====================================================================
# NORMAN - memory-light: only the rows we need, via mmap
# =====================================================================
print("=== Norman ===")
meta = pd.read_parquet(os.path.join(DATA, "norman__meta.parquet")).reset_index(drop=True)
keep = meta["guide_identity"].notna().to_numpy()
keep &= meta["good_coverage"].fillna(False).infer_objects(copy=False).to_numpy().astype(bool)
rows = np.where(keep)[0]
meta = meta.iloc[rows].reset_index(drop=True)
r2 = np.random.RandomState(SEED)
sel = np.sort(r2.choice(len(meta), 45000, replace=False))
rows = rows[sel]
meta = meta.iloc[sel].reset_index(drop=True)
meta["pert"] = meta["guide_identity"].map(parse_norman)
meta["pert_name"] = meta["pert"].map(lambda s: "+".join(sorted(s)) if s else "CTRL")
vocab = sorted({g for s in meta["pert"] for g in s})
pname = meta["pert_name"].to_numpy()

heldout = (meta[meta["pert"].map(len) == 2]["pert_name"]
           .value_counts().head(10).index.tolist())

# every label with at least 20 cells gets a stored real mean
counts_by = pd.Series(pname).value_counts()
want = [p for p in counts_by.index if counts_by[p] >= 20]
need = sorted(set(["CTRL"] + want))

loc = np.where(np.isin(pname, need))[0]
glob = rows[loc]
order = np.argsort(glob)
big = np.load(os.path.join(DATA, "norman__X_counts_hvg.npy"), mmap_mode="r")
c = np.ascontiguousarray(big[glob[order]]).astype(np.float32)
inv = np.empty(len(order), dtype=np.int64); inv[order] = np.arange(len(order))
c = c[inv]
del big
sz = np.maximum(c.sum(1), 1).astype(np.float32)
cp = c / sz[:, None] * 1e4
sub = pname[loc]

nctrl = np.where(sub == "CTRL")[0]
sel_nc = nctrl if N_CTRL is None else np.sort(
    r2.choice(nctrl, min(N_CTRL, len(nctrl)), replace=False))
nor_ln = np.log1p(cp[sel_nc]).astype(np.float32)   # cp is already CP10K

labels = [p for p in need if p != "CTRL"]
nor_real = np.stack([cp[sub == p].mean(0) for p in labels]).astype(np.float32)
nor_n = np.array([int((sub == p).sum()) for p in labels], dtype=np.int32)

ngenes = gene_names(os.path.join(DATA, "norman__hvg_genes.csv"), cp.shape[1])

blob.update(
    nor_ctrl_lognorm=nor_ln,
    nor_ctrl_mean=cp[nctrl].mean(0).astype(np.float32),
    nor_labels=np.array(labels, dtype=object),
    nor_real_mean=nor_real,
    nor_n_cells=nor_n,
    nor_vocab=np.array(vocab, dtype=object),
    nor_genes=ngenes.astype(object),
    nor_heldout=np.array(heldout, dtype=object),
)
print(f"  {len(vocab)} perturbable genes, {len(labels)} labels with >=20 cells, "
      f"{len(nctrl)} control cells ({len(sel_nc)} kept)")

np.savez_compressed(OUT, **blob)
print(f"\nwrote {OUT}  ({os.path.getsize(OUT)/1e6:.1f} MB)")
