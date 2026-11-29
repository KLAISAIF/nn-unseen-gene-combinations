"""Turn results/results.json into the table you present."""
import json, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
P = os.path.join(HERE, "results", "results.json")
if not os.path.exists(P):
    raise SystemExit("No results yet — run: python run_all.py")

rows = json.load(open(P))
df = pd.DataFrame(rows)
pd.set_option("display.width", 200)
pd.set_option("display.max_colwidth", 40)

cols = [c for c in ["experiment", "model", "dataset", "task", "split",
                    "metric", "value", "chance", "minutes"] if c in df.columns]
main = df[cols].sort_values(["dataset", "model"], ascending=[False, True])

print("\n" + "=" * 100)
print("ALL EXPERIMENTS")
print("=" * 100)
print(main.to_string(index=False))

lines = ["# Results\n", "## All experiments\n", main.to_markdown(index=False), "\n"]


def get(exp, field="value"):
    r = [x for x in rows if x.get("experiment") == exp]
    return r[0].get(field) if r else None


print("\n" + "=" * 100)
print("HEADLINE NUMBERS FOR THE PRESENTATION")
print("=" * 100)

head = [
    ("Baseline (PCA + LogReg), age", get("yam_1_pca_logreg_age_random"), "accuracy"),
    ("MLP, age, random split", get("yam_2_mlp_age_random"), "accuracy  <- headline"),
    ("MLP, age, leave-one-library-out", get("yam_2_mlp_age_grouped"), "accuracy  <- honest"),
    ("MLP, 16 combinations (chance 0.063)", get("yam_2_mlp_combination"), "accuracy"),
    ("VAE reconstruction", get("yam_3_vae"), "explained variance"),
    ("CVAE reconstruction", get("yam_4_cvae"), "explained variance"),
    ("CVAE batch leakage (before adversarial)", get("yam_4_cvae", "batch_probe"), "probe accuracy"),
    ("CVAE batch leakage (after adversarial)", get("yam_5_cvae_adversarial"), "probe accuracy  <- key"),
    ("  ... age kept after adversarial", get("yam_5_cvae_adversarial", "age_probe"), "probe accuracy"),
    ("Held-out combination, NORMAN", get("nor_4_cvae_heldout_combination"), "correlation  <- works"),
    ("Held-out combination, YAMANAKA", get("yam_4_cvae_heldout_combination"), "correlation  <- fails"),
]
w = max(len(h[0]) for h in head)
print(f"{'result'.ljust(w)}   value   note")
print("-" * (w + 40))
for name, val, note in head:
    v = "   --  " if val is None else f"{val:7.4f}"
    print(f"{name.ljust(w)} {v}   {note}")

lines += ["## Headline numbers\n", "| Result | Value | Note |", "|---|---|---|"]
for name, val, note in head:
    lines.append(f"| {name} | {'--' if val is None else val} | {note} |")

a, b = get("nor_4_cvae_heldout_combination"), get("yam_4_cvae_heldout_combination")
if a is not None and b is not None:
    msg = (f"\nThe finding: the same model and the same code reach r = {a:.3f} on Norman "
           f"(290 combinations, clean labels, real controls) and r = {b:.3f} on Yamanaka "
           f"(15 combinations, depth-dependent labels, contaminated controls).")
    print("\n" + "=" * 100 + msg)
    lines += ["\n## The finding\n", msg.strip()]

for e in ("yam_4_cvae_heldout_combination", "nor_4_cvae_heldout_combination"):
    pc = get(e, "per_combination")
    if pc:
        print(f"\nper-combination ({e}):")
        print("  " + "  ".join(f"{k}={v}" for k, v in pc.items()))

out = os.path.join(HERE, "results", "summary.md")
open(out, "w", encoding="utf-8").write("\n".join(str(x) for x in lines))
print(f"\nwrote {out}")
