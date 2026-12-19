import sys, json
from pathlib import Path
import numpy as np


def load(p):
    m = json.loads(p.read_text())
    return m, np.fromfile(str(p) + ".logits.f32", np.float32).reshape(
        -1, m["n_vocab"]
    ).astype(float)


for p in sorted(Path(sys.argv[1]).glob("*.json")):
    m, x = load(p)
    n, y = load(Path(sys.argv[2]) / p.name)
    assert m["prompt"] + m["generated"] == n["prompt"] and x.shape == y.shape and np.isfinite(y).all()

    def logp(a):
        a = a - a.max(axis=1, keepdims=True)
        return a - np.log(np.exp(a).sum(axis=1, keepdims=True))

    a, b = logp(x), logp(y)
    print(
        p.name,
        "rows",
        len(x),
        "argmax_matches",
        sum(x.argmax(1) == y.argmax(1)),
        "MAE",
        np.abs(x - y).mean(),
        "max_abs",
        np.abs(x - y).max(),
        "mean_KL",
        ((a - b) * np.exp(a)).sum(1).mean(),
    )
