"""Final experts, fold-only calibration and a two-coefficient mixture."""
import numpy as np
import xgboost as xgb
from features import record_keys
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

CUT = 0.56
PRIOR = 0.60
# Indices within the six changes, not within the raw CAN vector.
CHOSEN = (1, 4)


def view(data, dim):
    """Return identical feature columns for both algorithms in the ablation."""
    h, x = data["h"], data["x"]
    shared = np.c_[h[:, :7], h[:, 71:77]]
    if dim == 85:
        return h, slice(7, 71)
    if dim == 27:
        return x.astype(float), slice(19, 25)
    if dim == 13:
        return shared, slice(0, 0)
    if dim == 19:
        coarse = np.nansum(h[:, 7:55].reshape(-1, 6, 8), axis=-1)
        return np.c_[shared, coarse], slice(13, 19)
    if dim == 61:
        return np.c_[shared, h[:, 7:55]], slice(13, 61)
    raise ValueError(dim)


def baseline(data, idx, val, dim, fold, log=None):
    """Eight means or 32 statistics. Choose C by inner group ROC AUC."""
    x, y, groups = data["lr"][:, :dim], data["label"], record_keys(data["record"])
    model = make_pipeline(SimpleImputer(strategy="median"), VarianceThreshold(),
                          StandardScaler(), LogisticRegression(max_iter=5000))
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=20261125 + int(fold))
    search = GridSearchCV(model, {"logisticregression__C": [.01, .1, 1, 10, 100]},
                          scoring="roc_auc", cv=inner, error_score="raise")
    search.fit(x[idx], y[idx], groups=groups[idx])
    pred = search.predict_proba(x[val])[:, 1] >= .5
    if log is not None:
        from report_stats import cm
        log.append(dict(dim=dim, fold=int(fold), C=search.best_params_["logisticregression__C"],
                        **cm(y[val], pred)))
    return pred


def case_weights(y, single):
    """Match each sampling group's class proportions to the training fold."""
    weight = np.ones(len(y))
    for group in (single, ~single):
        if len(np.unique(y[group])) != 2:
            continue
        for cls in (0, 1):
            cell = group & (y == cls)
            weight[cell] = group.sum() * (y == cls).mean() / cell.sum()
    return (weight / weight.mean()) * np.where(y == 0, 1.5, 1.0)


def expert(train, idx, valid, val, name, dim):
    """Fit on idx only and return the raw margin on val."""
    a, spatial = view(train, dim)
    b = a if valid is train else view(valid, dim)[0]
    x, v, y = a[idx], b[val], train["label"][idx]
    if name == "svm":
        imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        x = imputer.fit_transform(x)
        scaler = StandardScaler().fit(x)
        scale = np.ones(dim)
        scale[spatial] = .5
        tr = np.arcsinh(scaler.transform(x) * scale)
        va = np.arcsinh(scaler.transform(imputer.transform(v)) * scale)
        model = SVC(C=100, gamma=.0005, class_weight={0: 1.25, 1: 1.})
        return model.fit(tr, y).decision_function(va)
    if name != "xgb":
        raise ValueError(name)
    params = dict(objective="binary:logistic", eval_metric="logloss", nthread=1,
                  seed=42, tree_method="hist", max_bin=128, max_depth=4,
                  min_child_weight=8., reg_lambda=10., reg_alpha=0.,
                  eta=.06, subsample=.9, colsample_bytree=.85)
    dtrain = xgb.DMatrix(x.astype("float32"), label=y,
                         weight=case_weights(y, train["single"][idx]), nthread=1)
    tree = xgb.train(params, dtrain, num_boost_round=200)
    return tree.predict(xgb.DMatrix(v.astype("float32"), nthread=1),
                        output_margin=True).astype(float)


def margins(train, idx, valid, val):
    return np.column_stack([expert(train, idx, valid, val, "svm", 85),
                            expert(train, idx, valid, val, "xgb", 27)])


def inner_scores(train, idx):
    """Exclude both the outer holdout and each inner fold from the base fit."""
    fold = train["fold"][idx]
    raw = np.full((len(idx), 2), np.nan)
    for f in np.unique(fold):
        ok = fold == f
        raw[ok] = margins(train, idx[~ok], train, idx[ok])
    if not np.isfinite(raw).all():
        raise ValueError("Incomplete OOF margins")
    return raw


def calibrate(y, inner, outer, parameters=None):
    both = np.vstack([inner, outer])
    prob = []
    for j in range(2):
        model = LogisticRegression(C=1, max_iter=300, tol=1e-8)
        model.fit(inner[:, [j]], y)
        if parameters is not None:
            parameters.append([float(model.coef_[0, 0]), float(model.intercept_[0])])
        prob.append(model.predict_proba(both[:, [j]])[:, 1])
    return np.column_stack(prob)


def standardize(tr, va):
    mu = np.nanmean(tr, axis=0)
    sigma = np.maximum(np.nanstd(tr, axis=0), 1e-8)
    v = np.vstack([tr, va])
    return np.where(np.isfinite(v), np.clip((v - mu) / sigma, -3, 3), 0.)


def fit_gate(prob, z, y, penalty=2.):
    """Minimize the summed Bernoulli loss plus penalty/2 times squared norm."""
    h, x = prob.T
    diff = h - x

    def objective(beta):
        w = expit(np.log(1.5) + z @ beta)
        p = np.clip(x + w*diff, 1e-9, 1-1e-9)
        ce = -np.sum(y*np.log(p) + (1-y)*np.log1p(-p))
        grad = z.T @ ((p-y)/(p*(1-p)) * diff * w * (1-w))
        return ce + .5*penalty*(beta @ beta), grad + penalty*beta

    result = minimize(objective, np.zeros(z.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success and np.max(np.abs(result.jac)) > 1e-4:
        raise RuntimeError(result.message)
    return result.x


def combine(prob, z, beta):
    w = expit(np.log(1.5) + z @ beta)
    return prob[:, 1] + w*(prob[:, 0]-prob[:, 1]), w


def evaluate_split(train, idx, valid, val, ablate=False):
    """Compute both retrospective fixed-column and fold-local selection results."""
    if np.intersect1d(train["record"][idx], valid["record"][val]).size:
        raise ValueError("Record leakage")
    raw = margins(train, idx, valid, val)
    y = train["label"][idx]
    calibration = []
    probs = calibrate(y, inner_scores(train, idx), raw, calibration)
    z = standardize(train["g"][idx], valid["g"][val])
    n = len(idx)
    six = fit_gate(probs[:n], z[:n], y)
    local = tuple(sorted(np.argsort(-np.abs(six))[:2].tolist()))
    cols = {"gate": CHOSEN, "reselect": local}
    if ablate:
        cols.update(path=(1,), control=(4,))
    score = {"svm": raw[:, 0], "xgb": raw[:, 1], "fixed": probs[n:] @ [.6, .4]}
    params = {"local": local, "slopes": {}, "calibration": calibration}
    if ablate:
        params["center"] = np.nanmean(train["g"][idx], axis=0).tolist()
        params["scale"] = np.nanstd(train["g"][idx], axis=0).tolist()
        params["inner_prob"] = probs[:n]
    for key, ix in cols.items():
        beta = fit_gate(probs[:n], z[:n, ix], y)
        params["slopes"][key] = beta.tolist()
        score[key], weight = combine(probs[n:], z[n:, ix], beta)
        if key == "gate":
            params.update(beta=beta.tolist(), w=weight, prob=probs[n:])
    return score, params
