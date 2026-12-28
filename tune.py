"""Optional Section 4.3 search. Only the Train cache is read."""
import argparse
from itertools import product
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist
from sklearn.svm import SVC
import xgboost as xgb

from report_stats import cm, write_table
from reproduce import splits

C_VALUES = [10, 30, 60, 100, 150, 250, 500, 1000]
GAMMAS = [.0001, .00025, .0005, .001, .002, .005]
NORMAL = [.75, .85, .95, 1., 1.05, 1.10, 1.15, 1.20, 1.25, 1.30, 1.4, 1.5]
# Each depth was paired with one (min_child_weight, lambda, alpha) tuple.
STRUCTURES = [(1, 6, 5, 0), (2, 8, 5, 0), (3, 18, 15, .5), (4, 8, 10, 0)]
ROUNDS = (40, 100, 200)


def search_view(h):
    """Restore column order of the original SVM search, with 64 differences at [6:70]."""
    return np.c_[h[:, [0, 1, 4, 5, 2, 3]], h[:, 23:39], h[:, 7:23], h[:, 39:71],
                 h[:, [6, 81, 82, 77, 78, 79, 80, 76, 83, 74, 73, 72, 71, 84, 75]]]


def svm_grid(data):
    y, h = data["label"], search_view(data["h"])
    if not np.isfinite(h).all():
        raise ValueError("Expected complete arrays for the original search")
    predictions = {p:np.zeros(len(y), bool) for p in product(C_VALUES, GAMMAS, NORMAL)}
    for _, tr, va in splits(data, "fold"):
        z = StandardScaler().fit(h[tr]).transform(h)
        z[:, 6:70] *= .5
        z = np.arcsinh(z)
        d_train = cdist(z[tr], z[tr], "sqeuclidean")
        d_val = cdist(z[va], z[tr], "sqeuclidean")
        for gamma in GAMMAS:
            gram = np.exp(-gamma*d_train)
            query = np.exp(-gamma*d_val)
            for c, weight in product(C_VALUES, NORMAL):
                model = SVC(C=c, kernel="precomputed")
                model.fit(gram, y[tr], sample_weight=np.where(y[tr]==0, weight, 1.))
                margin = query[:, model.support_] @ model.dual_coef_[0] + model.intercept_[0]
                predictions[c, gamma, weight][va] = margin >= 0
    for (c, gamma, weight), pred in predictions.items():
        yield dict(C=c, gamma=gamma, weight=weight, **cm(y, pred))


def tree_inputs(data):
    h, x = data["h"], data["x"]
    sections = h[:, 7:71].reshape(-1, 16, 4).sum(axis=-1)
    base = np.c_[h[:, :7], sections, h[:, 71:77]]
    return dict(level=h[:, :7], rich=np.c_[base, h[:, 77:81]], dense=h,
                dynamic=np.c_[base, x[:, -2:]], relative=x[:, :25])


def tree_grid(data):
    y = data["label"]
    for (name, values), config, weight in product(tree_inputs(data).items(), STRUCTURES,
                                                  (1., 1.25, 1.5)):
        depth, child, l2, l1 = config
        params = dict(objective="binary:logistic", eval_metric="logloss", seed=42,
                      nthread=1, tree_method="hist", max_bin=128, max_depth=depth,
                      min_child_weight=child, reg_lambda=l2, reg_alpha=l1, eta=.06,
                      subsample=.9, colsample_bytree=.85)
        rows = [dict(family=name, dim=values.shape[1], depth=depth, child=child, l2=l2,
                     l1=l1, weight=weight, rounds=n) for n in ROUNDS]
        for mode in ("fold", "day"):
            pred = np.zeros((len(ROUNDS), len(y)), bool)
            for _, tr, va in splits(data, mode):
                wt = np.where(y[tr] == 0, weight, 1.)
                train = xgb.DMatrix(values[tr], label=y[tr], weight=wt, nthread=1)
                held = xgb.DMatrix(values[va], nthread=1)
                model = xgb.train(params, train, num_boost_round=max(ROUNDS))
                for i, n in enumerate(ROUNDS):
                    pred[i, va] = model.predict(held, iteration_range=(0, n)) >= .5
            for row, decisions in zip(rows, pred):
                row.update({mode+"_"+k: v for k, v in cm(y, decisions).items()})
        yield from rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grid", choices=["svm", "tree"])
    parser.add_argument("--work", type=Path, default=Path("work"))
    args = parser.parse_args()
    with np.load(args.work/"Train.npz", allow_pickle=False) as pack:
        train = dict(pack)
    rows = svm_grid(train) if args.grid == "svm" else tree_grid(train)
    write_table(args.work/(args.grid+".csv"), rows)
