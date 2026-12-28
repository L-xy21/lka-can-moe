"""Read the archived counts with the standard library. This never fits a model."""
import argparse
import json
from pathlib import Path


def metrics(c):
    tn, fp, fn, tp = (c[k] for k in ("tn", "fp", "fn", "tp"))
    return ((tn+tp)/(tn+fp+fn+tp), tp/(tp+fp), tp/(tp+fn), 2*tp/(2*tp+fp+fn))


def compare(stored, new, path=""):
    if isinstance(new, dict):
        for key in stored:
            if key not in new and key == "repeat" and not path:
                print("40 holdouts skipped")
                continue
            compare(stored[key], new[key], f"{path}/{key}")
    elif abs(stored-new) > 1e-6:
        raise ValueError(f"Mismatch {path}: archive {stored}, reproduced {new}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    data = json.loads(Path(__file__).with_name("results.json").read_text(encoding="utf8"))
    for name, total, positive in (("features", 2409, 1098), ("test", 473, 98)):
        print(f"{name:12}   Acc    Precision  Recall      F1      FP  FN")
        for method, c in data[name].items():
            assert sum(c.values()) == total and c["fn"]+c["tp"] == positive
            print(f"{method:12}", *(f"{v:8.2%}" for v in metrics(c)), f"  {c['fp']:4} {c['fn']:3}")
    for mode in ("fold", "day", "block", "repeat"):
        print(mode, " F1  ", "  ".join(f"{k} {data[mode][k]:.2%}"
                                        for k in ("fixed", "reselect", "gate")))
    d = data["errors"]
    for term, n in data["test"]["gate"].items():
        assert d["crossed"][term]+d["other"][term] == n
    for k in ("crossed", "other"):
        c = d[k]
        print(k, "error rate", f"{(c['fp']+c['fn'])/sum(c.values()):.2%}")
    err = lambda k: data["test"][k]["fp"]+data["test"][k]["fn"]
    assert err("fixed") - err("gate") == d["corrected"] - d["new_errors"]
    if args.compare:
        compare(data, json.loads(args.compare.read_text(encoding="utf8")))
        print("Matches archived results.")


if __name__ == "__main__":
    main()
