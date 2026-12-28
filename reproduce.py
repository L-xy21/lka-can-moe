"""Optional reproduction from local course data. Does not access any network."""
import argparse
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from models import CUT, CHOSEN, PRIOR, baseline, expert, evaluate_split
from features import GATE_NAMES, record_keys
from report_stats import describe, exclusion, blend_sweep, write_table


def counts(y, pred):
    tn, fp, fn, tp = np.bincount(2*y + pred.astype(int), minlength=4)
    return {k: int(v) for k, v in zip(("tn", "fp", "fn", "tp"), (tn, fp, fn, tp))}


def f1(c):
    return 2*c["tp"] / max(1, 2*c["tp"]+c["fp"]+c["fn"])


def decisions(scores):
    return {k: a >= (0 if k in ("svm", "xgb") else CUT) for k, a in scores.items()}


def splits(data, mode):
    groups = data[mode]
    for key in np.unique(groups):
        yield key, np.flatnonzero(groups != key), np.flatnonzero(groups == key)


def study_features(data, lr_log=None):
    y = data["label"]
    result = {}
    for fold, tr, va in splits(data, "fold"):
        for dim in (8, 32):
            result.setdefault(f"lr{dim}", np.zeros_like(y, bool))[va] = baseline(
                data, tr, va, dim, fold, lr_log)
        for dim in (13, 19, 61, 27, 85):
            for name in ("svm", "xgb"):
                score = expert(data, tr, data, va, name, dim)
                result.setdefault(f"{name}{dim}", np.zeros_like(y, bool))[va] = score >= 0
    return {k: counts(y, v) for k, v in result.items()}


def log_split(log, mode, split, data, va, scores, params):
    row = dict(mode=mode, split=split, records=len(set(data["record"][va])),
               selected="+".join(GATE_NAMES[i] for i in params["local"]))
    for key in ("fixed", "reselect", "gate"):
        c = counts(data["label"][va], scores[key] >= CUT)
        row.update({key+"_"+name: value for name, value in c.items()})
    log.append(row)


def validate(data, mode, log):
    y = data["label"]
    pred = {}
    seen = np.zeros_like(y)
    for number, (_, tr, va) in enumerate(splits(data, mode), 1):
        scores, params = evaluate_split(data, tr, data, va)
        log_split(log, mode, number, data, va, scores, params)
        seen[va] += 1
        for k, cls in decisions(scores).items():
            pred.setdefault(k, np.zeros_like(y, bool))[va] = cls
    assert (seen == 1).all()
    return {k: round(f1(counts(y, arr)), 8) for k, arr in pred.items()}


def repeated(data, log):
    y = data["label"]
    groups = GroupShuffleSplit(n_splits=40, test_size=.25, random_state=71426)
    results = {k: [] for k in ("fixed", "gate", "reselect")}
    matches = 0
    for tr, va in groups.split(y, groups=record_keys(data["record"])):
        s, p = evaluate_split(data, tr, data, va)
        log_split(log, "repeat", len(results["fixed"])+1, data, va, s, p)
        matches += int(p["local"] == CHOSEN)
        for k in results:
            results[k].append(f1(counts(y[va], s[k] >= CUT)))
    return {**{k: round(float(np.mean(v)), 8) for k, v in results.items()},
            "same_pair": matches}


def evaluate(train, test, work, local_cases):
    tr, va = np.arange(len(train["label"])), np.arange(len(test["label"]))
    s, p = evaluate_split(train, tr, test, va, ablate=True)
    y = test["label"]
    pred = decisions(s)
    output = {k: counts(y, a) for k, a in pred.items() if k != "reselect"}
    check = test["crossing"]
    mistakes = pred["gate"] != y
    corrected = (pred["fixed"] != y) & ~mistakes
    diagnostics = {
        "crossed": counts(y[check], pred["gate"][check]),
        "other": counts(y[~check], pred["gate"][~check]),
        "corrected": int(corrected.sum()),
        "records_corrected": int(np.unique(test["record"][corrected]).size),
        "new_errors": int(((pred["fixed"] == y) & mistakes).sum()),
    }
    print("Selected pair", p["local"], "coefficients", p["beta"])
    report = {"train": describe(train), "test": describe(test),
              "exclusion": exclusion(test, pred),
              "gate": {"prior": PRIOR, "threshold": CUT, "signals": GATE_NAMES,
                       "slopes": {k: p["slopes"][k] for k in ("gate", "path", "control")},
                       **{k: p[k] for k in ("calibration", "center", "scale")}}}
    (work/"report.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    write_table(work/"blend.csv", blend_sweep(train["label"], *p["inner_prob"].T))
    if local_cases:
        changed = pred["fixed"] != pred["gate"]
        for i in np.flatnonzero(changed):
            before, after = s["fixed"][i], s["gate"][i]
            print("Local change", int(test["record"][i]), int(test["frame"][i]),
                  "expert probabilities", p["prob"][i], "XGB weight", 1-p["w"][i],
                  "fixed / gate", before, after, "corrected", bool(corrected[i]))
    return output, diagnostics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=Path("work"))
    ap.add_argument("--include-repeats", action="store_true",
                    help="Also reproduce all 40 group holdouts (slower)")
    ap.add_argument("--local-cases", action="store_true",
                    help="Print changed frame scores locally for Section 6.1")
    args = ap.parse_args()
    with np.load(args.work / "Train.npz", allow_pickle=False) as pack:
        train = dict(pack)
    lr_log, validation_log = [], []
    result = {"features": study_features(train, lr_log)}
    write_table(args.work/"lr.csv", lr_log)
    for mode in ("fold", "day", "block"):
        result[mode] = validate(train, mode, validation_log)
        print(mode, result[mode], flush=True)
    if args.include_repeats:
        result["repeat"] = repeated(train, validation_log)
    write_table(args.work/"validation.csv", validation_log)
    with np.load(args.work / "Test.npz", allow_pickle=False) as pack:
        test = dict(pack)
    result["test"], result["errors"] = evaluate(train, test, args.work, args.local_cases)
    target = args.work / "reproduced.json"
    target.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print("Saved", target)


if __name__ == "__main__":
    main()
