"""Logistic reliability score (numpy/scipy) and institution-level Conformal Risk Control."""
import numpy as np
from scipy.optimize import minimize


def fit(X, y, l2=1.0):
    X, y = np.asarray(X, float), np.asarray(y, float)
    mu, sd = X.mean(axis=0), X.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]

    def loss(w):
        z = Z @ w
        value = np.sum(np.logaddexp(0, z) - y * z) + 0.5 * l2 * w[1:] @ w[1:]
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        grad = Z.T @ (p - y)
        grad[1:] += l2 * w[1:]
        return value, grad

    w = minimize(loss, np.zeros(Z.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 2000}).x
    return {'mu': mu.tolist(), 'sd': sd.tolist(), 'w': w.tolist()}


def score(model, X):
    """Logit of P(event fully correct); logits avoid ties from saturation."""
    if not len(X):
        return np.zeros(0)
    Z = (np.asarray(X, float) - model['mu']) / model['sd']
    w = np.asarray(model['w'])
    return w[0] + Z @ w[1:]


def institution_losses(per_institution, threshold):
    """per_institution: list of (scores, wrong_flags, reference_count)."""
    return np.array([min(1.0, sum(1 for s, w in zip(scores, wrong) if w and s >= threshold) / max(1, ref))
                     for scores, wrong, ref in per_institution])


def crc_threshold(per_institution, alpha):
    """Smallest (widest) threshold with n/(n+1)*Rhat + 1/(n+1) <= alpha; inf = accept nothing."""
    n = len(per_institution)
    if 1 / (n + 1) > alpha:
        return float('inf')
    wrong = sorted({float(s) for scores, flags, _ in per_institution for s, w in zip(scores, flags) if w},
                   reverse=True)
    ok = lambda t: n / (n + 1) * institution_losses(per_institution, t).mean() + 1 / (n + 1) <= alpha
    if not wrong:
        return float('-inf')
    # loss only changes at wrong-event scores; the widest threshold sits just above the first violating one
    previous = float('inf')
    for s in wrong:
        if not ok(s):
            return float(np.nextafter(s, np.inf))
        previous = s
    return float('-inf') if ok(float('-inf')) else previous
