import numpy as np, pandas as pd
import fastmodels as F

EPS = 1e-9

def build_hazard_features(Y, obs, term_idx, t):
    rows = []
    for i in range(Y.shape[0]):
        if not obs[i, t - 1]: continue
        hist = Y[i, :t][obs[i, :t]]
        if len(hist) == 0: continue
        nz = np.flatnonzero(hist > 0)
        gap = len(hist) - 1 - nz[-1] if len(nz) else len(hist)
        rows.append((i, gap, float(np.mean(hist[-3:])), int(term_idx[i] < t) if term_idx[i] == term_idx[i] else 0))
    return rows

def fit_hazard(Y, obs, term_idx, t_end):
    X, yv = [], []
    for t in range(6, t_end):
        for i, gap, lvl, exp_ in build_hazard_features(Y, obs, term_idx, t):
            if not obs[i, t]: continue
            X.append([1.0, min(gap, 12), np.log1p(lvl), exp_])
            yv.append(1.0 if Y[i, t] > 0 else 0.0)
    if len(yv) < 40: return None
    X = np.asarray(X); yv = np.asarray(yv)
    b = np.zeros(X.shape[1]); b[0] = np.log(max(yv.mean(), .01) / max(1 - yv.mean(), .01))
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        Wd = np.clip(p * (1 - p), 1e-6, None)
        try:
            H = X.T @ (X * Wd[:, None]) + 1e-4 * np.eye(X.shape[1])
            step = np.linalg.solve(H, X.T @ (yv - p))
        except np.linalg.LinAlgError: break
        b += step
        if np.max(np.abs(step)) < 1e-7: break
    return b

def survival(beta, gap, lvl, term_expired_h):
    if beta is None: return np.ones(len(term_expired_h))
    out, g = [], gap
    p_prev = 1.0
    for h, exp_ in enumerate(term_expired_h, start=1):
        x = np.array([1.0, min(g + 0, 12), np.log1p(lvl), float(exp_)])
        p = 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        p_prev *= p
        out.append(p_prev)
        g = min(g + (1 - p), 12)
    return np.array(out)

def new_entrant_rate(Y, obs, first_idx, city_of, t, window=12):
    out = {}
    for c in set(city_of):
        v = []
        for s in range(max(t - window, 1), t):
            m = [i for i in range(Y.shape[0]) if city_of[i] == c and first_idx[i] == s]
            v.append(sum(Y[i, s] for i in m if obs[i, s]))
        out[c] = float(np.mean(v)) if v else 0.0
    return out

def mv_weights(E, kw=None, nonneg=True, prior=None):
    E = np.asarray(E, float)
    E = E[np.isfinite(E).all(axis=1)]
    n, M = E.shape if E.ndim == 2 else (0, 1)
    w0 = np.full(max(M,1), 1.0/max(M,1)) if prior is None else np.asarray(prior, float)
    if n < 3: return w0.copy(), 1.0
    if kw is not None:
        kw = np.asarray(kw, float)[-n:] if len(kw) >= n else np.ones(n)
        kw = kw / kw.sum()
        n_eff = 1.0 / np.sum(kw**2)
        E = E * np.sqrt(kw * n)[:, None]
    else:
        n_eff = n
    Sig = shrink_cov(E)
    one = np.ones(M)
    try:
        z = np.linalg.solve(Sig + 1e-9*np.trace(Sig)/M*np.eye(M), one)
    except np.linalg.LinAlgError:
        return w0.copy(), 1.0
    w = z / z.sum() if abs(z.sum()) > EPS else np.full(M, 1.0/M)
    if nonneg and (w < 0).any():
        w = np.clip(w, 0, None)
        w = w / w.sum() if w.sum() > EPS else np.full(M, 1.0/M)
    if 5 <= n <= 80:
        Wj = np.empty((n, M))
        for k in range(n):
            Ek = np.delete(E, k, axis=0)
            Sk = shrink_cov(Ek)
            try: zk = np.linalg.solve(Sk + 1e-9*np.trace(Sk)/M*np.eye(M), one)
            except np.linalg.LinAlgError: zk = one.copy()
            wk = zk/zk.sum() if abs(zk.sum()) > EPS else np.full(M, 1.0/M)
            if nonneg and (wk < 0).any():
                wk = np.clip(wk, 0, None); wk = wk/wk.sum() if wk.sum() > EPS else np.full(M,1.0/M)
            Wj[k] = wk
        v = ((n - 1) / n) * np.sum((Wj - Wj.mean(0))**2, axis=0)
        d2 = float(np.sum((w - w0)**2))
        lam = float(np.clip(np.sum(v) / d2, 0.0, 1.0)) if d2 > EPS else 1.0
    else:
        lam = M / (M + n_eff)
    return (1 - lam) * w + lam * w0, float(lam)

def combo_weights(err_hist, models, lam):
    M = len(models)
    mse = np.array([np.mean(err_hist.get(m, [np.nan]) or [np.nan]) for m in models], float)
    if np.all(~np.isfinite(mse)) or np.nanmax(mse) <= 0:
        return np.full(M, 1 / M)
    mse = np.where(np.isfinite(mse) & (mse > 0), mse, np.nanmax(mse[np.isfinite(mse)]) * 10)
    inv = 1 / mse
    return (1 - lam) * inv / inv.sum() + lam / M

def shrink_cov(E):
    n, p = E.shape
    if n < 3: return np.diag(np.var(E, axis=0) + EPS)
    S = np.cov(E, rowvar=False, ddof=1)
    D = np.diag(np.diag(S))
    Ec = E - E.mean(0)
    sd = np.sqrt(np.diag(S)) + EPS
    R = S / np.outer(sd, sd)
    Z = Ec / sd
    ZZ = np.einsum('ki,kj->kij', Z, Z)
    var_r = ((ZZ - R) ** 2).sum(axis=0) * (n / ((n - 1) ** 3))
    off = ~np.eye(p, dtype=bool)
    denom = np.sum(R[off] ** 2)
    lam = np.clip(np.sum(var_r[off]) / denom, 0, 1) if denom > EPS else 1.0
    return lam * D + (1 - lam) * S

def mint(S_mat, yhat, W):
    p = W.shape[0]
    Wi = np.linalg.pinv(W + 1e-6 * np.trace(W) / p * np.eye(p))
    A = S_mat.T @ Wi @ S_mat
    G = np.linalg.solve(A + 1e-8 * np.eye(A.shape[0]), S_mat.T @ Wi)
    return S_mat @ (G @ yhat)

def pava(y, w=None):
    y = np.asarray(y, float).copy()
    n = len(y); w = np.ones(n) if w is None else np.asarray(w, float).copy()
    lvl, wt, cnt = [], [], []
    for i in range(n):
        lvl.append(y[i]); wt.append(w[i]); cnt.append(1)
        while len(lvl) > 1 and lvl[-2] > lvl[-1]:
            v2, w2, c2 = lvl.pop(), wt.pop(), cnt.pop()
            v1, w1, c1 = lvl.pop(), wt.pop(), cnt.pop()
            lvl.append((v1 * w1 + v2 * w2) / (w1 + w2)); wt.append(w1 + w2); cnt.append(c1 + c2)
    out = []
    for v, c in zip(lvl, cnt): out += [v] * c
    return np.array(out)

def blend_cov(E, n_struct, n0=None):
    p = n_struct + 1
    if n0 is None: n0 = float(p)
    Wstruct = np.diag(np.r_[n_struct, np.ones(n_struct)].astype(float))
    n = 0 if E is None or len(E) == 0 else len(E)
    if n < 4: return Wstruct
    Ws = shrink_cov(np.asarray(E))
    Wstruct = Wstruct * (np.trace(Ws) / np.trace(Wstruct))
    g = n0 / (n0 + n)
    return (1 - g) * Ws + g * Wstruct

def conformal_q(scores, alpha):
    s = np.asarray([x for x in scores if np.isfinite(x)])
    if len(s) < 5: return np.nan
    n = len(s)
    k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return float(np.sort(s)[k - 1])

def cusum_break(resid, k=0.5, hlim=5.0):
    r = np.asarray(resid, float)
    r = r[np.isfinite(r)]
    if len(r) < 8: return None
    z = (r - np.median(r)) / (1.4826 * np.median(np.abs(r - np.median(r))) + EPS)
    sp = sm = 0.0; last = None
    for i, v in enumerate(z):
        sp = max(0.0, sp + v - k); sm = max(0.0, sm - v - k)
        if sp > hlim or sm > hlim: last = i; sp = sm = 0.0
    return last

def fit_retention(Y, obs, term_idx, t_end, use_term=False):
    X, yv = [], []
    n = Y.shape[0]
    for t in range(6, t_end):
        for i in range(n):
            if not obs[i, t - 1]: continue
            hist = Y[i, :t][obs[i, :t]]
            if len(hist) == 0: continue
            nz = np.flatnonzero(hist > 0)
            gap = len(hist) - 1 - nz[-1] if len(nz) else len(hist)
            te = term_idx[i]
            exp_ = 1.0 if (te == te and t >= te) else 0.0
            f = [1.0, min(gap, 12), np.log1p(float(np.mean(hist[-3:]))), min(len(hist), 36) / 12.0]
            if use_term: f.append(exp_)
            X.append(f)
            yv.append(1.0 if obs[i, t] else 0.0)
    if len(yv) < 60: return None
    X = np.asarray(X); yv = np.asarray(yv)
    ridge = 2.0
    b = np.zeros(X.shape[1]); b[0] = np.log(max(yv.mean(), .01) / max(1 - yv.mean(), .01))
    P = np.eye(X.shape[1]) * ridge; P[0, 0] = 1e-4
    for _ in range(60):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        Wd = np.clip(p * (1 - p), 1e-6, None)
        try:
            H = X.T @ (X * Wd[:, None]) + P
            step = np.linalg.solve(H, X.T @ (yv - p) - P @ b)
        except np.linalg.LinAlgError: break
        step = np.clip(step, -1.0, 1.0)
        b += step
        if np.max(np.abs(step)) < 1e-7: break
    return b

def retention(beta, gap, lvl, tenure, term_expired_h):
    if beta is None: return np.ones(len(term_expired_h))
    use_term = len(beta) == 5
    out, r = [], 1.0
    for h, exp_ in enumerate(term_expired_h, start=1):
        x = [1.0, min(gap, 12), np.log1p(lvl), min(tenure + h, 36) / 12.0]
        if use_term: x.append(float(exp_))
        x = np.array(x)
        r *= 1 / (1 + np.exp(-np.clip(x @ beta, -30, 30)))
        out.append(r)
    return np.array(out)
