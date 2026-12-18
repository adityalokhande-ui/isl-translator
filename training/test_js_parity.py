"""Checks that the browser code (web/js) reproduces the Python features and a GRU forward pass.
Run: python test_js_parity.py   (needs Node.js on PATH)"""
import json, pathlib, subprocess, tempfile
import numpy as np
from features import FEATURE_DIM, clip_to_sequence
from make_synthetic import make

ROOT = pathlib.Path(__file__).resolve().parent.parent
tmp = pathlib.Path(tempfile.mkdtemp())


def nn(a):  # NaN -> None so JSON stays valid
    o = a.astype(object); o[np.isnan(a)] = None
    return o.tolist()


def node(script, path):
    r = subprocess.run(["node", str(ROOT / "web" / "tests" / script), str(path)], capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())
    assert r.returncode == 0, f"{script} failed"


# 1) feature parity, including awkward frames (missing pose, missing elbow, half-missing hand)
make(tmp / "syn", n_signs=2, signers=("s1",), clips=1)
z = np.load(next((tmp / "syn" / "SIGN1").glob("*.npz")))
raw = {k: z[k].copy() for k in ("pose", "left", "right")}
raw["pose"][5] = np.nan; raw["pose"][8, 13] = np.nan
first_hand = next(t for t in range(len(raw["left"])) if not np.isnan(raw["left"][t]).any() or not np.isnan(raw["right"][t]).any())
raw["right"][first_hand + 4, 3, 1] = np.nan
exp = clip_to_sequence(raw, 30)
(tmp / "feat.json").write_text(json.dumps({"raw": {k: nn(v) for k, v in raw.items()}, "expected": exp.tolist()}))
node("parity_features.js", tmp / "feat.json")

# 2) GRU forward parity (reference = PyTorch nn.GRU equations, gate order r,z,n)
rng = np.random.default_rng(0)
H, C, T = 24, 5, 30
W = lambda *s: rng.normal(0, 0.2, s)
m = dict(spec="v1", T=T, feature_dim=FEATURE_DIM, hidden=H, labels=[f"S{i}" for i in range(C)], gate_order=["r", "z", "n"],
         mean=W(FEATURE_DIM).tolist(), std=(np.abs(W(FEATURE_DIM)) + 0.5).tolist(), inp_w=W(H, FEATURE_DIM).tolist(),
         inp_b=W(H).tolist(), w_ih=W(3 * H, H).tolist(), w_hh=W(3 * H, H).tolist(), b_ih=W(3 * H).tolist(),
         b_hh=W(3 * H).tolist(), out_w=W(C, H).tolist(), out_b=W(C).tolist())
A = lambda k: np.array(m[k])
sig = lambda v: 1 / (1 + np.exp(-v))
h = np.zeros(H); x = exp
for t in range(T):
    u = np.maximum(0, A("inp_w") @ ((x[t] - A("mean")) / A("std")) + A("inp_b"))
    gi, gh = A("w_ih") @ u + A("b_ih"), A("w_hh") @ h + A("b_hh")
    r, zg = sig(gi[:H] + gh[:H]), sig(gi[H:2 * H] + gh[H:2 * H])
    n = np.tanh(gi[2 * H:] + r * gh[2 * H:]); h = (1 - zg) * n + zg * h
logits = A("out_w") @ h + A("out_b")
m["check"] = dict(input=x.tolist(), logits=logits.tolist())
(tmp / "gru.json").write_text(json.dumps(m))
node("check_gru.js", tmp / "gru.json")
print("JS parity OK")
