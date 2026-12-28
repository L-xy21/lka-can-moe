"""Report aggregates. No identifiers, individual scores or training data in the output."""
from collections import Counter
import csv
import math
from pathlib import Path


def cm(y, pred):
    counts = Counter(zip(map(int, y), map(int, pred), strict=True))
    if set(counts).difference({(0, 0), (0, 1), (1, 0), (1, 1)}):
        raise ValueError("Expected binary labels and decisions")
    return dict(tn=counts[0, 0], fp=counts[0, 1], fn=counts[1, 0], tp=counts[1, 1])


def pooled(items):
    total = Counter()
    for c in items:
        total.update(c)
    return dict(total)


def f1(c):
    return 2*c["tp"] / max(1, 2*c["tp"] + c["fp"] + c["fn"])


def describe(data):
    y, sizes = data["label"], data["rows"]
    return dict(files=int(data["files"]), excluded=int(data["files"])-len(y),
                records=len(set(data["record"])), frames=len(y),
                normal=len(y)-int(sum(y)), anomaly=int(sum(y)),
                min_rows=int(min(sizes)), max_rows=int(max(sizes)),
                single=sum(int(n == 1) for n in sizes))


def exclusion(data, decisions):
    """Remove every record with a fixed-to-gate correction. No refit."""
    y, rec = data["label"], data["record"]
    group = {int(r) for r, a, b, t in zip(rec, decisions["fixed"], decisions["gate"], y,
                                          strict=True) if a != t and b == t}
    keep = [i for i, r in enumerate(rec) if r not in group]
    return dict(removed=len(group), remaining=len(keep), **{
        k: cm((y[i] for i in keep), (decisions[k][i] for i in keep)) for k in ("gate", "fixed")})


def blend_sweep(y, p1, p2):
    """Nine interior SVM weights. Every cutoff is inclusive. Resolve ties near 0.50."""
    y = list(map(int, y))
    a, b = list(p1), list(p2)
    for i in range(1, 10):
        w = i / 10
        bins = [[0]*101 for _ in range(2)]
        for t, u, v in zip(y, a, b, strict=True):
            s = w*u + (1-w)*v
            if not 0 <= s <= 1:
                raise ValueError("Invalid probability")
            bins[t][math.floor(s*100+1e-10)] += 1
        fp, tp = map(sum, bins)
        neg, pos = fp, tp
        for j in range(1, 100):
            fp -= bins[0][j-1]
            tp -= bins[1][j-1]
            yield dict(svm_weight=w, threshold=j/100, tn=neg-fp, fp=fp, fn=pos-tp, tp=tp)


def choose_blend(rows):
    return max(rows, key=lambda row: (round(f1(row), 12), -abs(row["threshold"]-.50)))


def write_table(path, rows):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    rows = iter(rows)
    first = next(rows)
    with path.open("w", encoding="utf8", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        out.writeheader()
        out.writerow(first)
        out.writerows(rows)
