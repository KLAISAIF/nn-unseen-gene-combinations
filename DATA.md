# Getting the data

The raw single-cell data is **not in this repository**. It is several hundred megabytes
and it is public, so there is no reason to copy it into git.

Everything in `models/` and `demo_cache.npz` **is** in the repository, so you can run the
app, load every trained model and reproduce every number in the report **without the raw
data**. You only need the raw data if you want to retrain from scratch.

## What the code expects

Both paths are set at the top of `nn_lib.py`:

```python
DATA = r"C:\study\Thesis\audit\data\nn"
OBS  = r"C:\study\Thesis\audit\data\obs"
```

Change those two lines to wherever you put the files.

## Files needed in `DATA`

| file | what it is | size |
|---|---|---|
| `msc_screen__X_counts_hvg.npy` | Yamanaka counts, 10,021 x 2,000 | 76 MB |
| `msc_screen__hvg_genes.csv` | the 2,000 gene names | small |
| `norman__X_counts_hvg.npy` | Norman counts, 111,445 x 2,000, int16 | 426 MB |
| `norman__meta.parquet` | Norman cell metadata and guide labels | small |
| `norman__hvg_genes.csv` | the 2,000 gene names | small |

## Files needed in `OBS`

| file | what it is |
|---|---|
| `msc_screen__obs.parquet` | Yamanaka cell metadata: barcode, age, combination |

## Where it comes from

| dataset | accession | link |
|---|---|---|
| Yamanaka | **GSE176206** | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE176206 |
| Norman | **GSE133344** | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE133344 |

The `.npy` files above are not the raw downloads. They are the result of a preprocessing
step that selects the 2,000 highly variable genes and writes a dense matrix. Ask Saif for
the preprocessed files — copying them from a USB stick is far faster than re-downloading
and re-running the pipeline.

## What you can do without the raw data

| task | needs raw data? |
|---|---|
| run the demo app (`python app.py`) | no |
| load any trained model (`python load_models.py`) | no |
| rebuild the figures | **partly** - figure 8 needs it |
| rerun the ablation (`python ablation.py`) | **yes** |
| rerun the error analysis | **yes** |
| rebuild the report and slides | no |
| retrain anything | **yes** |
