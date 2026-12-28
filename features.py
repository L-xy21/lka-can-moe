"""Read the current CAN window. Labels and timestamps never enter the feature matrix."""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

SCALARS = (
    "op_ll_left_prob op_ll_right_prob op_lane_left_prob op_lane_right_prob "
    "body_roll_angle body_pitch_angle op_curvature_desired op_curvature_actual "
    "rcm_yaw_rate vEgo rcm_lateral_accel op_state_steer_torque"
).split()
ARRAYS = "op_left_roadedge op_right_roadedge e2e_position_x e2e_position_y e2e_position_z".split()
INPUTS = SCALARS + ARRAYS + ["op_state_steer_angle"]  # angle is for the LR baseline only
GATE_NAMES = ["center", "path", "width", "gap", "control", "torque"]


def clean(a):
    return a[np.isfinite(a)]


def mean(a):
    a = clean(a)
    return a.mean() if a.size else np.nan


def sd(a, ddof=0):
    a = clean(a)
    return a.std(ddof=ddof) if a.size > 1 else np.nan


def change(a):
    k = max(1, len(a) // 6)
    return abs(mean(a[-k:]) - mean(a[:k])) if len(a) > 1 else np.nan


def logit_mean(a):
    v = np.clip(a, 1e-5, 1 - 1e-5)
    return mean(np.log(v) - np.log1p(-v))


def decode(s):
    try:
        a = np.asarray(json.loads(s), dtype=float)
        if a.shape == (33,) and np.isfinite(a).all():
            return a
    except (TypeError, ValueError):
        pass
    return np.full(33, np.nan)


def profile(a):
    valid = a[np.isfinite(a).all(axis=1)]
    return valid.mean(axis=0) if len(valid) else np.full(33, np.nan)


def features(data):
    """Return both expert inputs, six candidate changes and two LR representations."""
    if data.empty:
        raise ValueError("Empty window")
    a, b, u, w, roll, pitch, kd, ka, yaw, speed, acc, torque = (
        data[SCALARS].apply(pd.to_numeric, errors="coerce").to_numpy(float).T
    )
    # Sample times, then aggregate the same spatial index across valid arrays.
    ix = np.unique(np.rint(np.linspace(0, len(data) - 1, min(15, len(data)))).astype(int))
    l, r, x, y, z = [np.stack([decode(s) for s in data[name].iloc[ix]]) for name in ARRAYS]
    left, right, px, py, pz = map(profile, (l, r, x, y, z))
    center, width = (left + right) / 2, right - left
    c, p, d = center[0], py[0], width[0]
    cmd, turn = (kd - ka) * speed**2, ka * speed * speed
    al, ar, ul, ur = map(logit_mean, (a, b, u, w))
    head = [c, p, al, ar, ul, ur, d]
    motion = list(map(mean, [speed, turn, cmd, acc - yaw * speed, torque, roll]))
    delta = [np.diff(t[:17]) for t in (width, center, py, pz)]
    aux = [mean(a), mean(b), mean(u), mean(w), px[0], pz[0], mean(pitch), mean(acc)]
    svm = np.concatenate([head, *delta, motion, aux])
    relative = [2*c/d if d > 0 else np.nan, c-p, d/2-c, d/2+c, al-ar, ul-ur]
    # Keep the historical convention: a wholly missing segment sums to zero.
    coarse = [np.nansum(f[k:k+8]) for f in delta[:3] for k in (0, 8)]
    tree = np.array(head + relative + motion + coarse + [sd(torque), sd(turn)], dtype="float32")
    mid = (l[:, 0] + r[:, 0]) / 2
    channels = [mid, y[:, 0], r[:, 0] - l[:, 0], mid - y[:, 0], cmd, torque]
    gate = np.log1p(list(map(change, channels)))
    angle = pd.to_numeric(data["op_state_steer_angle"], errors="coerce").to_numpy(float)
    signals = [clean(v) for v in (a, b, torque, angle, kd, ka, speed, acc)]
    lr = np.array([mean(t) for t in signals] + [sd(t, 1) for t in signals]
                  + [t.min() if t.size else np.nan for t in signals]
                  + [t.max() if t.size else np.nan for t in signals])
    return svm, tree, gate, lr


def read_file(path):
    try:
        frame = pd.read_csv(path, usecols=INPUTS + ["LKA_error", "unix_time", "easternTime"])
    except pd.errors.EmptyDataError:
        return None
    err = clean(pd.to_numeric(frame["LKA_error"], errors="coerce").to_numpy(float))
    if not len(err):
        return None
    h, x, g, lr = features(frame[INPUTS])
    return dict(h=h, x=x, g=g, lr=lr, single=len(frame) == 1, rows=len(frame), label=int(err.mean() >= .25),
                # The threshold flag is for post-hoc analysis only.
                crossing=bool(err.min() < .25 <= err.max()), record=int(path.parent.name[6:]),
                frame=int(path.stem[4:]), day=str(frame.easternTime.iloc[0])[:10],
                start=frame.unix_time.iloc[0] / 1e9)


def record_keys(records):
    """Preserve historical lexical ordering when sklearn sorts group identifiers."""
    return np.array([f"record{int(r)}" for r in records])


def split_ids(data):
    """Balance the two label counts over five folds, assigning one record at a time."""
    group, y = data["record"], data["label"]
    counts = {r: np.bincount(y[group == r], minlength=2) for r in np.unique(group)}
    total = np.bincount(y, minlength=2)
    bins = np.zeros((5, 2), dtype=int)
    folds = np.empty(len(y), int)
    for r in sorted(counts, key=lambda r: (-max(counts[r] / total), "record" + str(r))):
        c = counts[r]
        cost = ((2*bins*c + c**2) / total**2).sum(axis=1)
        chosen = cost.argmin()
        bins[chosen] += c
        folds[group == r] = chosen + 1
    starts = {r: data["start"][group == r].min() for r in counts}
    blocks = np.empty(len(y), int)
    block, prev = 0, -np.inf
    for r in sorted(starts, key=starts.get):
        if starts[r] - prev > 900:
            block += 1
        blocks[group == r] = block
        prev = starts[r]
        assert len(np.unique(data["day"][group == r])) == 1
    return folds, blocks


def extract(root, split, workers):
    files = sorted((root / split).glob("record*/can_*.csv"),
                   key=lambda p: (int(p.parent.name[6:]), int(p.stem[4:])))
    if not files:
        raise FileNotFoundError(f"No CAN files under {root / split}")
    with ThreadPoolExecutor(workers) as pool:
        rows = [row for row in pool.map(read_file, files) if row is not None]
    out = {key: np.stack([row[key] for row in rows]) for key in rows[0]}
    if split == "Train":
        out["fold"], out["block"] = split_ids(out)
    out.pop("start")
    out["files"] = np.array(len(files))
    print(split, len(files), "files;", len(rows), "valid;", out["label"].sum(), "abnormal",
          flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder containing Train/ and Test/")
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.work.mkdir(parents=True, exist_ok=True)
    for split in ("Train", "Test"):
        np.savez_compressed(args.work / (split + ".npz"), **extract(args.root, split, args.workers))
