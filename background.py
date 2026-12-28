"""Optional team comparison from Section 2.2, restricted to eligible training sequences."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from report_stats import cm

CHANNELS = ("op_ll_left_prob op_ll_right_prob op_state_steer_torque op_state_steer_angle "
            "op_curvature_desired op_curvature_actual vEgo rcm_lateral_accel").split()


def sequence(frame):
    z = frame[["Time", *CHANNELS]].apply(pd.to_numeric, errors="coerce")
    z = z.replace([np.inf, -np.inf], np.nan).dropna().sort_values("Time").drop_duplicates("Time")
    times = z.Time.to_numpy()
    if len(times) < 32 or np.ptp(times) < .30 or np.diff(times).max() > .10+1e-8:
        return None
    t = np.linspace(times[0], times[-1], 64)
    return np.stack([np.interp(t, times, z[col]) for col in CHANNELS]).astype("float32")


def conv(x, y, tr, va, channels, kernel, epochs, seed, select=False):
    import torch
    from torch import nn
    from report_stats import f1

    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    mean = x[tr].mean((0, 2), keepdims=True)
    sd = x[tr].std((0, 2), keepdims=True)
    z = torch.from_numpy((x-mean)/np.maximum(sd, 1e-7))
    target = torch.from_numpy(y.astype("float32"))
    model = nn.Sequential(
        nn.Conv1d(8, channels, kernel, padding=kernel//2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(channels, 2*channels, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool1d(1),
        nn.Flatten(), nn.Dropout(.25), nn.Linear(2*channels, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=.002, weight_decay=1e-4)
    criterion = nn.BCEWithLogitsLoss()
    best, chosen = -1., 0
    for epoch in range(1, epochs+1):
        model.train()
        order = rng.permutation(tr)
        for offset in range(0, len(order), 64):
            ids = order[offset:offset+64]
            optimizer.zero_grad()
            criterion(model(z[ids]).flatten(), target[ids]).backward()
            optimizer.step()
        if select or epoch == epochs:
            model.eval()
            with torch.no_grad():
                pred = torch.sigmoid(model(z[va]).flatten()).numpy() > .5
            if not select:
                return pred
            score = f1(cm(y[va], pred))
            if score > best:
                best, chosen = score, epoch
            if epoch-chosen >= 6:
                break
    return best, chosen, channels, kernel


def compare(x, stats, y, folds):
    predictions = {k: np.zeros(len(y), bool) for k in ("rf", "cnn")}
    for k in range(1, 6):
        tr, va = np.flatnonzero(folds != k), np.flatnonzero(folds == k)
        stop = k % 5 + 1
        inner = np.flatnonzero((folds != k) & (folds != stop))
        check = np.flatnonzero(folds == stop)
        candidates = [conv(x, y, inner, check, width, kernel, 35, 42+k, True)
                      for width, kernel in [(12, 3), (24, 5)]]
        _, epochs, width, kernel = max(candidates, key=lambda t: t[0])
        predictions["cnn"][va] = conv(x, y, tr, va, width, kernel, epochs, 42+k)
        forest = make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(),
                               RandomForestClassifier(n_estimators=96, min_samples_leaf=2,
                                                      random_state=42, n_jobs=1))
        forest.fit(stats[tr], y[tr])
        predictions["rf"][va] = forest.predict_proba(stats[va])[:, 1] > .5
    return {key: cm(y, values) for key, values in predictions.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    with np.load(args.work/"Train.npz", allow_pickle=False) as pack:
        data = dict(pack)
    kept, samples = [], []
    for i, (record, frame) in enumerate(zip(data["record"], data["frame"])):
        path = args.root/"Train"/f"record{record}"/f"can_{frame:04d}.csv"
        window = sequence(pd.read_csv(path, usecols=["Time", *CHANNELS]))
        if window is not None:
            kept.append(i)
            samples.append(window)
    # The team used four consecutive statistics per signal, instead of eight per statistic.
    stats = data["lr"][kept].reshape(-1, 4, 8).transpose(0, 2, 1).reshape(-1, 32)
    result = compare(np.stack(samples), stats, data["label"][kept], data["fold"][kept])
    (args.work/"background.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(result)
