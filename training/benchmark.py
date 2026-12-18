"""Benchmark RF / SVM / GRU / Transformer on landmark clips and export the GRU for the browser.

Data layout: <data>/<SIGN>/<signer>_<nn>.npz   (signer = text before the first underscore)

  python benchmark.py --smoke                                  # synthetic data, checks the pipeline only
  python benchmark.py --data ../data/landmarks --test-signers s3 --models rf,svm --learning-curve
  python benchmark.py --data ../data/landmarks --test-signers s3,incTest --out ../runs/run1

IMPORTANT: --smoke numbers are meaningless (synthetic data). Real numbers need real clips and a
signer-independent test set (--test-signers). Without it the script falls back to a random split and says so.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import (FEATURE_DIM, SPEC_VERSION, augment_raw, clip_to_sequence, summary_features)
from make_synthetic import make as make_synthetic


# ----------------------------------------------------------------------------- data
def load_clips(root):
    root = Path(root)
    labels = sorted(d.name for d in root.iterdir() if d.is_dir())
    clips = []
    for li, lab in enumerate(labels):
        for f in sorted((root / lab).glob("*.npz")):
            z = np.load(f)
            clips.append(dict(raw={k: z[k] for k in ("pose", "left", "right")}, y=li,
                              signer=f.stem.split("_")[0], name=f"{lab}/{f.name}"))
    return labels, clips


def split_clips(clips, test_signers, val_frac, seed):
    ids = np.arange(len(clips))
    note = "signer-independent"
    if test_signers:
        te = [i for i in ids if clips[i]["signer"] in test_signers]
        rest = [i for i in ids if clips[i]["signer"] not in test_signers]
        if not te:
            raise SystemExit(f"no clips for test signers {test_signers}; signers present: "
                             f"{sorted({c['signer'] for c in clips})}")
    else:
        y = [c["y"] for c in clips]
        try:
            rest, te = train_test_split(ids, test_size=0.2, random_state=seed, stratify=y)
        except ValueError:
            rest, te = train_test_split(ids, test_size=0.2, random_state=seed)
        note = "RANDOM split (NOT signer-independent: accuracy will be optimistic)"
    yr = [clips[i]["y"] for i in rest]
    try:
        tr, va = train_test_split(rest, test_size=val_frac, random_state=seed, stratify=yr)
    except ValueError:
        tr, va = train_test_split(rest, test_size=val_frac, random_state=seed)
    return list(tr), list(va), list(te), note


def build(clips, idx, T, n_aug, rng, mirror_p):
    X, y = [], []
    for i in idx:
        c = clips[i]
        X.append(clip_to_sequence(c["raw"], T)); y.append(c["y"])
        for _ in range(n_aug):
            X.append(clip_to_sequence(augment_raw(c["raw"], rng, mirror_p), T)); y.append(c["y"])
    return np.stack(X).astype(np.float32), np.array(y)


# ----------------------------------------------------------------------------- metrics
def evaluate(name, y_true, y_pred, labels, out, extra):
    res = dict(model=name, accuracy=float(accuracy_score(y_true, y_pred)),
               macro_f1=float(f1_score(y_true, y_pred, average="macro")), **extra)
    cm = confusion_matrix(y_true, y_pred, labels=range(len(labels)))
    np.savetxt(out / f"confusion_{name}.csv", cm, fmt="%d", delimiter=",", header=",".join(labels), comments="")
    print(f"{name:12s} acc={res['accuracy']:.3f} f1={res['macro_f1']:.3f} "
          f"train={extra['train_s']:.1f}s infer={extra['infer_ms']:.2f} ms/clip")
    return res


def timed_infer(fn, sample, n=30):
    fn(sample)
    t = time.perf_counter()
    for _ in range(n):
        fn(sample)
    return (time.perf_counter() - t) / n * 1000


# ----------------------------------------------------------------------------- classical
def run_classical(kind, Xtr, ytr, Xte, yte, labels, out, seed):
    S = lambda X: np.stack([summary_features(s) for s in X])
    model = (RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed) if kind == "rf"
             else make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10, gamma="scale")))
    t = time.time(); model.fit(S(Xtr), ytr); train_s = time.time() - t
    pred = model.predict(S(Xte))
    ms = timed_infer(lambda s: model.predict(S(s[None])), Xte[0])
    return evaluate(kind, yte, pred, labels, out, dict(train_s=train_s, infer_ms=ms))


# ----------------------------------------------------------------------------- torch (untested in the sandbox)
def run_torch(kind, Xtr, ytr, Xva, yva, Xte, yte, labels, out, epochs, seed, T, export_json):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    F = Xtr.shape[2]; C = len(labels); H = 96
    flat = Xtr.reshape(-1, F)
    # round now so the exported JSON and the training normalisation are identical; floor std so constant columns never divide by ~0
    mean, std = np.round(flat.mean(0), 5), np.maximum(np.round(flat.std(0), 5), 1e-3)
    tt = lambda X: torch.tensor((X - mean) / std, dtype=torch.float32)

    class GRUNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(F, H); s.drop = nn.Dropout(0.2)
            s.gru = nn.GRU(H, H, batch_first=True); s.out = nn.Linear(H, C)
        def forward(s, x):
            h, _ = s.gru(s.drop(torch.relu(s.inp(x))))
            return s.out(h[:, -1])

    class TfNet(nn.Module):
        def __init__(s):
            super().__init__()
            s.inp = nn.Linear(F, H); s.pos = nn.Parameter(torch.zeros(1, T, H))
            layer = nn.TransformerEncoderLayer(H, 4, H * 2, dropout=0.2, batch_first=True)
            s.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False); s.out = nn.Linear(H, C)
        def forward(s, x):
            return s.out(s.enc(torch.relu(s.inp(x)) + s.pos).mean(1))

    model = GRUNet() if kind == "gru" else TfNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss()
    xtr, ytr_t, xva, yva_t = tt(Xtr), torch.tensor(ytr), tt(Xva), torch.tensor(yva)
    best, best_state, bad = -1, None, 0
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 64):
            b = perm[i:i + 64]
            opt.zero_grad(); lossf(model(xtr[b]), ytr_t[b]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(xva).argmax(1) == yva_t).float().mean().item()
        if acc > best:
            best, bad = acc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 12:
                break
    train_s = time.time() - t0
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        pred = model(tt(Xte)).argmax(1).numpy()
        one = tt(Xte[:1])
        ms = timed_infer(lambda _: model(one), None)
    res = evaluate(kind, yte, pred, labels, out, dict(train_s=train_s, infer_ms=ms, best_val_acc=best))
    if kind == "gru" and export_json:
        sd = {k: v.numpy() for k, v in model.state_dict().items()}
        r = lambda a: np.round(a, 5).tolist()
        # reference logits computed by PyTorch from the ROUNDED weights, so JS must match to ~1e-4
        rounded = {k: torch.tensor(np.round(v, 5)) for k, v in sd.items()}
        model.load_state_dict(rounded)
        with torch.no_grad():
            ref = model(tt(Xte[:1]))[0].numpy()
        (out / "gru_weights.json").write_text(json.dumps(dict(
            spec=SPEC_VERSION, T=T, feature_dim=F, hidden=H, labels=labels, gate_order=["r", "z", "n"],
            mean=r(mean), std=r(std),
            inp_w=r(sd["inp.weight"]), inp_b=r(sd["inp.bias"]),
            w_ih=r(sd["gru.weight_ih_l0"]), w_hh=r(sd["gru.weight_hh_l0"]),
            b_ih=r(sd["gru.bias_ih_l0"]), b_hh=r(sd["gru.bias_hh_l0"]),
            out_w=r(sd["out.weight"]), out_b=r(sd["out.bias"]),
            check=dict(input=Xte[0].tolist(), logits=ref.tolist()))))
        print("exported", out / "gru_weights.json")
    return res


# ----------------------------------------------------------------------------- learning curve
def learning_curve(clips, pool, te, labels, T, n_aug, mirror_p, sizes, kinds, out, seed):
    """Accuracy vs real training clips per sign, on one fixed test set."""
    rng = np.random.default_rng(seed)
    by = {}
    for i in pool:
        by.setdefault(clips[i]["y"], []).append(i)
    avail = min(len(v) for v in by.values())
    Xte, yte = build(clips, te, T, 0, rng, 0)
    rows = []
    for n in sizes:
        if n > avail:
            print(f"curve: skipping {n} clips/sign (only {avail} available in the smallest class)")
            continue
        sel = [i for v in by.values() for i in rng.permutation(v)[:n]]
        Xtr, ytr = build(clips, sel, T, n_aug, rng, mirror_p)
        for k in kinds:
            r = run_classical(k, Xtr, ytr, Xte, yte, labels, out, seed)
            rows.append(dict(model=k, real_clips_per_sign=n, with_augmentation=n * (1 + n_aug),
                             accuracy=r["accuracy"], macro_f1=r["macro_f1"]))
    (out / "learning_curve.json").write_text(json.dumps(rows, indent=2))
    with open(out / "learning_curve.csv", "w") as f:
        f.write("model,real_clips_per_sign,with_augmentation,accuracy,macro_f1\n")
        for r in rows:
            f.write(f"{r['model']},{r['real_clips_per_sign']},{r['with_augmentation']},{r['accuracy']:.4f},{r['macro_f1']:.4f}\n")
    print("saved", out / "learning_curve.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/landmarks")
    ap.add_argument("--out", default="")
    ap.add_argument("--test-signers", default="")
    ap.add_argument("--models", default="rf,svm,gru,transformer")
    ap.add_argument("--T", type=int, default=30)
    ap.add_argument("--aug", type=int, default=5)
    ap.add_argument("--mirror-p", type=float, default=0.2)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--sizes", default="5,10,20,40,80")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    out = Path(a.out or ("../results/smoke" if a.smoke else "../results")); out.mkdir(parents=True, exist_ok=True)
    if a.smoke:
        tmp = tempfile.mkdtemp(); make_synthetic(tmp, n_signs=6, signers=("s1", "s2", "s3"), clips=12); a.data = tmp
        a.test_signers = "s3"; a.aug = min(a.aug, 2); a.epochs = min(a.epochs, 15)
        print("SMOKE MODE: synthetic data, results are NOT meaningful")
    labels, clips = load_clips(a.data)
    ts = [s for s in a.test_signers.split(",") if s]
    tr, va, te, note = split_clips(clips, ts, a.val_frac, a.seed)
    print(f"{len(labels)} signs, {len(clips)} clips -> train {len(tr)} / val {len(va)} / test {len(te)} [{note}]")
    (out / "labels.json").write_text(json.dumps(labels))
    if a.learning_curve:
        kinds = [m for m in a.models.split(",") if m in ("rf", "svm")] or ["rf"]
        learning_curve(clips, tr + va, te, labels, a.T, a.aug, a.mirror_p,
                       [int(x) for x in a.sizes.split(",")], kinds, out, a.seed)
        return
    rng = np.random.default_rng(a.seed)
    Xtr, ytr = build(clips, tr, a.T, a.aug, rng, a.mirror_p)
    Xva, yva = build(clips, va, a.T, 0, rng, 0)
    Xte, yte = build(clips, te, a.T, 0, rng, 0)
    assert Xtr.shape[2] == FEATURE_DIM
    results = []
    for m in [m for m in a.models.split(",") if m]:
        if m in ("rf", "svm"):
            results.append(run_classical(m, np.concatenate([Xtr, Xva]), np.concatenate([ytr, yva]), Xte, yte, labels, out, a.seed))
        else:
            try:
                import torch  # noqa: F401
            except ImportError:
                print(f"{m}: skipped (PyTorch not installed)"); continue
            results.append(run_torch(m, Xtr, ytr, Xva, yva, Xte, yte, labels, out, a.epochs, a.seed, a.T, True))
    (out / "results.json").write_text(json.dumps(dict(split=note, n_train=len(tr), n_val=len(va), n_test=len(te),
                                                      labels=labels, results=results), indent=2))
    print("saved", out / "results.json")


if __name__ == "__main__":
    main()
