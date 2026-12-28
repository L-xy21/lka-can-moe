"""Verify aggregate evidence for the English report. Standard library, no training."""
import argparse
import csv
import json
from math import isclose, log
from pathlib import Path

from report_stats import choose_blend, f1, pooled

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"


def read(path):
    with path.open(encoding="utf8") as source:
        return list(csv.DictReader(source))


def counts(row, prefix=""):
    return {k: int(row[prefix+k]) for k in ("tn", "fp", "fn", "tp")}


def adjusted(row, prefix):
    c = counts(row, prefix)
    recall = c["tp"]/(c["tp"]+c["fn"])
    fpr = c["fp"]/(c["fp"]+c["tn"])
    return 2*recall/(1+recall+3*fpr)


def same(a, b, path=""):
    if isinstance(a, dict):
        for key, value in a.items():
            same(value, b[key], path+"/"+key)
    elif isinstance(a, list):
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            same(x, y, path+"/"+str(i))
    elif isinstance(a, (float, int)):
        if not isclose(a, float(b), rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"{path}: {a} != {b}")
    elif a != b:
        raise ValueError(f"{path}: {a} != {b}")


def audit(work=None):
    data = json.loads((ROOT/"results.json").read_text(encoding="utf8"))
    report = json.loads((EVIDENCE/"report.json").read_text(encoding="utf8"))
    for split, method in (("train", data["features"]["lr8"]), ("test", data["test"]["gate"])):
        d = report[split]
        assert d["files"] - d["excluded"] == d["frames"] == sum(method.values())
        assert d["normal"] == method["tn"] + method["fp"]
        assert d["anomaly"] == method["fn"] + method["tp"]
        print("Table 1", split, d, f'{d["anomaly"]/d["frames"]:.2%}')
        assert report["lane_check"][split] == {"eligible":d["frames"], "matching":d["frames"]}
    positions = report["illustrative_positions"]
    changes = [round(b-a, 2) for a, b in zip(positions, positions[1:])]
    assert changes == [.05]*4+[-.05]*4
    print("Table 3 (illustrative only)", changes, "net", positions[-1]-positions[0])
    g = report["gate"]
    assert len(g["signals"]) == len(g["center"]) == len(g["scale"]) == 6
    assert all(x > 0 for x in g["scale"])
    print("Section 3.2 intercept and slopes", log(g["prior"]/(1-g["prior"])), g["slopes"])
    lr, svm, tree, blend, val = [read(EVIDENCE/(n+".csv")) for n in
                                ("lr", "svm", "tree", "blend", "validation")]
    assert list(map(len, (lr, svm, tree, blend, val))) == [10, 576, 180, 891, 56]
    for dim in ("8", "32"):
        sub = [q for q in lr if q["dim"] == dim]
        assert pooled(map(counts, sub)) == data["features"]["lr"+dim]
        print("LR", dim, "selected C by fold", [q["C"] for q in sub])
    for subset, columns in [(svm, ("C","gamma","weight")), (tree, ("family","depth","weight","rounds")),
                            (blend, ("svm_weight","threshold"))]:
        assert len({tuple(q[c] for c in columns) for q in subset}) == len(subset)
        for q in subset:
            for prefix in (("fold_", "day_") if subset is tree else ("",)):
                c = counts(q, prefix)
                assert min(c.values()) >= 0 and c["tp"]+c["fn"] == 1098 and c["fp"]+c["tn"] == 1311
    selected = [q for q in svm if tuple(float(q[key]) for key in ("C","gamma","weight"))
                == (100, .0005, 1.25)]
    assert len(selected) == 1 and counts(selected[0]) == data["features"]["svm85"]
    top = max(tree, key=lambda r: adjusted(r, "fold_")+adjusted(r, "day_"))
    assert (top["family"], int(top["depth"]), float(top["weight"]), int(top["rounds"])) == (
        "relative", 4, 1.5, 200)
    grids = [dict(svm_weight=float(r["svm_weight"]), threshold=float(r["threshold"]),
                  **counts(r)) for r in blend]
    best = choose_blend(grids)
    assert best["svm_weight"] == g["prior"] and best["threshold"] == g["threshold"]
    print("Sections 4.2-4.3", len(svm), "SVM cases,", len(tree), "tree cases,",
          len(blend), "blends. Training search winner", best, f"F1 {f1(best):.2%}")
    for mode, n in (("fold", 5), ("day", 4), ("block", 7), ("repeat", 40)):
        rows = [q for q in val if q["mode"] == mode]
        assert list(map(int, (q["split"] for q in rows))) == list(range(1, n+1))
        if mode == "repeat":
            assert all(int(r["records"]) == 43 for r in rows)
            assert sum(r["selected"] == "path+control" for r in rows) == data["repeat"]["same_pair"]
        else:
            assert sum(int(r["records"]) for r in rows) == report["train"]["records"]
        for method in ("fixed", "reselect"):
            cms = [counts(q, method+"_") for q in rows]
            if mode != "repeat":
                assert sum(pooled(cms).values()) == report["train"]["frames"]
            score = sum(map(f1, cms))/n if mode == "repeat" else f1(pooled(cms))
            same(score, data[mode][method], mode+"/"+method)
        print("Table 6", mode, n, "splits, fixed / reselected verified. Fixed pair (summary)",
              f'{data[mode]["gate"]:.2%}')
    exclusion = report["exclusion"]
    assert exclusion["removed"] == data["errors"]["records_corrected"] == 1
    assert all(sum(exclusion[k].values()) == exclusion["remaining"] for k in ("fixed", "gate"))
    assert data["errors"]["crossed"]["fn"] == data["test"]["gate"]["fn"]
    print("Section 6.1 after removing the corrected record", exclusion["remaining"],
          *(f"{f1(exclusion[k]):.2%}" for k in ("fixed","gate")))
    print("Table 7", data["test"]["gate"])
    if work:
        current = json.loads((work/"report.json").read_text(encoding="utf8"))
        same({k:report[k] for k in ("train","test","gate","exclusion")}, current, "report")
        for name, archived, keys in [
            ("lr", lr, ["dim","fold"]), ("validation", val, ["mode","split"]),
            ("blend", blend, ["svm_weight","threshold"]),
            ("svm", svm, ["C","gamma","weight"]), ("tree", tree, ["family","depth","weight","rounds"])]:
            path = work/(name+".csv")
            if name in ("svm","tree") and not path.exists():
                print("Optional search not supplied", name)
                continue
            def index(row):
                return tuple(row[k] if k in ("mode","family") else float(row[k]) for k in keys)
            new = read(path)
            lookup = {index(q):q for q in new}
            if name == "validation" and not any(q["mode"]=="repeat" for q in new):
                archived = [q for q in archived if q["mode"]!="repeat"]
                print("Repeated holdouts not supplied")
            assert len(new) == len(lookup) == len(archived)
            for row in archived:
                actual = lookup[index(row)]
                for k,v in row.items():
                    same(v if k in ("mode","family","selected") else float(v),
                         actual[k], f"{name}/{index(row)}/{k}")
        if (work/"background.json").exists():
            same(report["background"], json.loads((work/"background.json").read_text(encoding="utf8")))
        print("Supplied evidence matches.")
    print("Aggregate checks complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, help="Compare locally generated aggregates")
    audit(parser.parse_args().work)
