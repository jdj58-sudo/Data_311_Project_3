"""Four ways to build prediction intervals around a fitted model.

Every method is calibrated on the TRAINING set only, using leave-one-out
(LOO) residuals, so the selection set can be used to compare methods and
the assessment set stays untouched until the very end.

Each function returns (lower, upper) arrays for the rows in X_new.
"""
import numpy as np
from scipy import stats
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import QuantileRegressor
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from shared import CATEGORICAL, NUMERIC, PREDICTORS, RESPONSE


def loo_residuals(model, train):
    X, y = train[PREDICTORS], train[RESPONSE]
    pred = cross_val_predict(clone(model), X, y, cv=LeaveOneOut())
    return y.to_numpy() - pred


def conformal_quantile(scores, alpha):
    """The ceil((n+1)(1-alpha))-th smallest score (split-conformal rule)."""
    s = np.sort(np.asarray(scores))
    n = len(s)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:  # not enough calibration points for this alpha
        return np.inf
    return s[k - 1]


def interval_t(model, train, X_new, alpha=0.10):
    """t-based: yhat +/- t * s * sqrt(1 + 1/n), s = SD of LOO residuals."""
    r = loo_residuals(model, train)
    n = len(r)
    half = stats.t.ppf(1 - alpha / 2, n - 1) * r.std(ddof=1) * np.sqrt(1 + 1 / n)
    yhat = model.predict(X_new[PREDICTORS])
    return yhat - half, yhat + half


def interval_quantile(model, train, X_new, alpha=0.10):
    """Quantile: yhat + [alpha/2, 1-alpha/2] empirical quantiles of LOO residuals."""
    r = loo_residuals(model, train)
    yhat = model.predict(X_new[PREDICTORS])
    return yhat + np.quantile(r, alpha / 2), yhat + np.quantile(r, 1 - alpha / 2)


def interval_conformal(model, train, X_new, alpha=0.10):
    """Conformal (jackknife): yhat +/- conformal quantile of |LOO residuals|."""
    q = conformal_quantile(np.abs(loo_residuals(model, train)), alpha)
    yhat = model.predict(X_new[PREDICTORS])
    return yhat - q, yhat + q


def _quantile_model(q):
    prep = ColumnTransformer([
        ("num", "passthrough", NUMERIC),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL),
    ])
    return Pipeline([("prep", prep),
                     ("model", QuantileRegressor(quantile=q, alpha=0.0, solver="highs"))])


def interval_cqr(model, train, X_new, alpha=0.10):
    """Conformalized quantile regression (CQR): linear quantile regressions
    for the alpha/2 and 1-alpha/2 quantiles, widened by a conformal
    correction computed from LOO scores. (Does not use `model`.)"""
    X, y = train[PREDICTORS], train[RESPONSE].to_numpy()
    lo_m, hi_m = _quantile_model(alpha / 2), _quantile_model(1 - alpha / 2)
    lo_oof = cross_val_predict(lo_m, X, y, cv=LeaveOneOut())
    hi_oof = cross_val_predict(hi_m, X, y, cv=LeaveOneOut())
    q = conformal_quantile(np.maximum(lo_oof - y, y - hi_oof), alpha)
    lo_m.fit(X, y)
    hi_m.fit(X, y)
    return lo_m.predict(X_new[PREDICTORS]) - q, hi_m.predict(X_new[PREDICTORS]) + q


METHODS = {
    "t-based": interval_t,
    "Quantile": interval_quantile,
    "Conformal": interval_conformal,
    "CQR": interval_cqr,
}

DESCRIPTIONS = {
    "t-based": "ŷ ± t·s·√(1+1/n), s = SD of LOO residuals",
    "Quantile": "ŷ + 5th / 95th percentiles of LOO residuals",
    "Conformal": "ŷ ± conformal quantile of abs. LOO residuals",
    "CQR": "Quantile regression bands + conformal correction",
}
