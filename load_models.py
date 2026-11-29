"""Load any trained model from models/ and use it - no retraining, ever.

Every model in models/ is stored together with everything needed to rebuild and use it:
the weights, the constructor arguments, and - for the classifiers - the scaling statistics
fitted on their training set. A classifier saved without its scaler is useless, so they are
always stored side by side.

Command line:

    python load_models.py                 list every saved model
    python load_models.py <name>          show one model in detail
    python load_models.py --demo          load a classifier and predict on real cells

In code:

    from load_models import load, catalogue, predict
    m, info = load("yam_mlp_age_random.pt")
    labels  = predict(m, X, info)         # X is (cells, 2000) log-normalised
"""
import os
import sys
import json

import numpy as np
import torch
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from nn_lib import CVAE, MLP, DEVICE

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
MANIFEST = os.path.join(MODELS, "MANIFEST.json")


def catalogue():
    """Everything that is saved, as a dict keyed by file name."""
    if not os.path.exists(MANIFEST):
        raise FileNotFoundError(
            f"{MANIFEST} not found - run `python save_all_models.py` first.")
    return json.load(open(MANIFEST))


def load(name):
    """Rebuild a saved model. Returns (model, info).

    For a torch model `info` carries the scaler when one is needed; for a scikit-learn
    model the returned object is the fitted pipeline dict itself.
    """
    cat = catalogue()
    if name not in cat:
        close = [k for k in cat if name.lower() in k.lower()]
        raise KeyError(f"{name!r} is not in the manifest. "
                       + (f"Did you mean: {close}?" if close else f"Known: {list(cat)}"))
    info = dict(cat[name])
    path = os.path.join(MODELS, name)

    if info.get("kind") == "sklearn":
        return joblib.load(path), info

    blob = torch.load(path, map_location="cpu", weights_only=False)
    arch = blob.get("arch", info.get("arch", {}))
    if info.get("cls") == "MLP":
        model = MLP(arch["g"], arch["n_class"])
    else:
        model = CVAE(arch["g"], cond_dim=arch.get("cond_dim", 0),
                     n_batch=arch.get("n_batch", 0))
    model.load_state_dict(blob["state_dict"] if "state_dict" in blob else blob)
    model.eval().to(DEVICE)
    if "scaler_mean" in blob:
        info["scaler_mean"] = np.asarray(blob["scaler_mean"], dtype=np.float32)
        info["scaler_scale"] = np.asarray(blob["scaler_scale"], dtype=np.float32)
    return model, info


@torch.no_grad()
def predict(model, X, info, batch=512, return_proba=False):
    """Class predictions from a saved classifier, applying its own scaler."""
    X = np.asarray(X, dtype=np.float32)
    if info.get("kind") == "sklearn":
        raise TypeError("for a scikit-learn model use: m['clf'].predict(m['pca'].transform(X))")
    if info.get("needs_scaler"):
        if "scaler_mean" not in info:
            raise RuntimeError(f"{info['file']} needs a scaler but none was stored")
        X = (X - info["scaler_mean"]) / np.maximum(info["scaler_scale"], 1e-8)
    out = []
    for i in range(0, len(X), batch):
        logits = model(torch.from_numpy(X[i:i + batch]).to(DEVICE))
        out.append(torch.softmax(logits, -1).cpu().numpy() if return_proba
                   else logits.argmax(1).cpu().numpy())
    out = np.concatenate(out)
    if return_proba or "classes" not in info:
        return out
    return np.asarray(info["classes"], dtype=object)[out]


@torch.no_grad()
def counterfactual(model, X_control, cond_vector, batch=512):
    """Ask a conditional VAE: what would these control cells look like under `cond_vector`?

    Returns depth-normalised expression (counts per 10,000), which is what every
    comparison in this project uses.
    """
    X_control = np.asarray(X_control, dtype=np.float32)
    c = np.tile(np.asarray(cond_vector, dtype=np.float32), (len(X_control), 1))
    out = []
    for i in range(0, len(X_control), batch):
        mu, _ = model.encode(torch.from_numpy(X_control[i:i + batch]).to(DEVICE))
        cc = torch.from_numpy(c[i:i + batch]).to(DEVICE)
        out.append((model.decode_scale(mu, cc) * 1e4).cpu().numpy())
    return np.concatenate(out)


def _show(cat, keys=None):
    keys = keys or sorted(cat)
    print(f"{'file':44s}{'model':30s}{'metric':26s}{'value':>8s}")
    print("-" * 110)
    for k in keys:
        e = cat[k]
        print(f"{k:44s}{str(e.get('model','')):30s}"
              f"{str(e.get('metric','') or ''):26s}{str(e.get('value','')):>8s}")
    tot = sum(os.path.getsize(os.path.join(MODELS, k)) for k in keys
              if os.path.exists(os.path.join(MODELS, k)))
    print("-" * 110)
    print(f"{len(keys)} models, {tot/1e6:.0f} MB on disk - nothing needs retraining")


if __name__ == "__main__":
    cat = catalogue()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    if "--demo" in sys.argv:
        from nn_lib import load_yamanaka
        print("loading the age classifier and 200 real cells ...\n")
        m, info = load("yam_mlp_age_random.pt")
        yam = load_yamanaka("msc_screen")
        rng = np.random.RandomState(0)
        sel = rng.choice(len(yam), 200, replace=False)
        pred = predict(m, yam.lognorm[sel], info)
        true = yam.meta["age"].to_numpy()[sel]
        acc = float((pred == true).mean())
        print(f"  model      : {info['file']}")
        print(f"  trained at : {info['value']} balanced accuracy")
        print(f"  on 200 cells loaded fresh: {acc:.3f} agreement with the real label")
        print(f"  first ten predictions: {list(pred[:10])}")
        print("\nno training happened - the model was read from disk.")
    elif args:
        name = args[0]
        key = name if name in cat else next((k for k in cat if name.lower() in k.lower()), None)
        if key is None:
            print(f"{name!r} not found.\n")
            _show(cat)
            sys.exit(1)
        print(json.dumps(cat[key], indent=2))
    else:
        _show(cat)
