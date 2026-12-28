"""Independent Section 1 leakage diagnostic. Never imported by the training pipeline."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd


def audit_split(path):
    fields = ["op_left_laneline", "op_right_laneline", "LKA_error"]
    valid = matches = compared = unequal = 0
    for file in path.glob("record*/can_*.csv"):
        try:
            data = pd.read_csv(file, usecols=fields)
        except pd.errors.EmptyDataError:
            continue
        data = data[fields].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
        left, right, error = data.mean()
        if not np.isfinite(error):
            continue
        valid += 1
        if np.isfinite([left, right]).all() and ((left+right)/2 >= .25) == (error >= .25):
            matches += 1
        a, b, e = data.dropna().to_numpy().T
        compared += len(e)
        unequal += int((~np.isclose((a+b)/2, e, rtol=1e-10, atol=1e-10)).sum())
    if not valid:
        raise ValueError("Missing CAN data or no eligible frames")
    return dict(eligible=valid, matching=matches, comparable_rows=compared, unequal_rows=unequal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    for name in ("Train", "Test"):
        print(name, audit_split(args.root/name))
