import os
ADI_CUT=float(os.environ.get("ADI_CUT",1.32))
CV2_CUT=float(os.environ.get("CV2_CUT",0.49))
ALPHA_INT=float(os.environ.get("ALPHA_INT",0.1))
NOSEG=os.environ.get("NOSEG","0")=="1"
import numpy as np
EPS = 1e-9
A_GRID = np.round(np.arange(0.05, 0.96, 0.05), 2)
B_GRID = np.array([0.02, 0.05, 0.1, 0.2, 0.35])
P_GRID = np.array([0.80, 0.90, 0.95, 0.98])

def _ses_sse(y, a):
    l = y[0]; sse = 0.0
    for t in range(1, len(y)):
        e = y[t] - l; sse += e * e; l += a * e
    return sse, l

def ses_fit(y):
    best = (np.inf, A_GRID[0], y[0])
    for a in A_GRID:
        sse, l = _ses_sse(y, a)
        if sse < best[0]: best = (sse, a, l)
    return best[1], best[2]

def ses(y, h):
    _, l = ses_fit(y); return np.repeat(l, h)

def _holt_sse(y, a, b, phi):
    l = y[0]; t_ = y[1] - y[0] if len(y) > 1 else 0.0; sse = 0.0
    for t in range(1, len(y)):
        f = l + phi * t_
        e = y[t] - f; sse += e * e
        l = f + a * e; t_ = phi * t_ + b * e
    return sse, l, t_

def holt_damped(y, h):
    if len(y) < 5: return ses(y, h)
    best = (np.inf, None)
    for a in A_GRID[::2]:
        for b in B_GRID:
            for p in P_GRID:
                sse, l, t_ = _holt_sse(y, a, b, p)
                if sse < best[0]: best = (sse, (l, t_, p))
    l, t_, p = best[1]
    return np.array([l + t_ * sum(p ** j for j in range(1, i + 2)) for i in range(h)])

def theta(y, h):
    n = len(y)
    if n < 4: return np.repeat(y[-3:].mean(), h)
    a, l = ses_fit(y)
    b = np.polyfit(np.arange(n), y, 1)[0]
    corr = 0.5 * b * (np.arange(1, h + 1) - 1 + (1 - (1 - a) ** n) / max(a, EPS))
    return l + corr

def naive(y, h):  return np.repeat(y[-1], h)
def meank(y, h, k=3): return np.repeat(y[-k:].mean(), h)
def drift(y, h):
    n = len(y)
    if n < 2: return naive(y, h)
    return y[-1] + (y[-1] - y[0]) / (n - 1) * np.arange(1, h + 1)
def snaive(y, h, m=12):
    if len(y) < m: return meank(y, h)
    return np.array([y[-m + (i % m)] for i in range(h)])

def _croston_core(y, a, sba_corr):
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0: return 0.0
    z = y[nz[0]]; p = 1.0; q = 1
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0:
            z += a * (y[t] - z); p += a * (q - p); q = 1
        else: q += 1
    f = z / max(p, EPS)
    return f * (1 - a / 2) if sba_corr else f

def croston(y, h, a=None):
    a=ALPHA_INT if a is None else a
    return np.repeat(_croston_core(y, a, False), h)
def sba(y, h, a=None):
    a=ALPHA_INT if a is None else a
    return np.repeat(_croston_core(y, a, True), h)

def tsb(y, h, a=None, b=0.05):
    a=ALPHA_INT if a is None else a
    nz = np.flatnonzero(y > 0)
    if len(nz) == 0: return np.zeros(h)
    z = y[nz[0]]; p = 1.0 / max(nz[0] + 1, 1)
    for t in range(nz[0] + 1, len(y)):
        if y[t] > 0: z += a * (y[t] - z); p += b * (1 - p)
        else: p += b * (0 - p)
    return np.repeat(z * p, h)

def adida(y, h):
    n = len(y); nz = np.flatnonzero(y > 0)
    m = int(np.clip(round(n / max(len(nz), 1)), 1, 12))
    if m <= 1 or n < 3 * m: return ses(y, h)
    k = n // m
    agg = np.array([y[n - (i + 1) * m: n - i * m].sum() for i in range(k)][::-1])
    return np.repeat(max(ses(agg, 1)[0] / m, 0.0), h)

def stl_ses(y, h, m=12):
    n = len(y)
    if n < 2 * m + 2: return ses(y, h)
    tr = np.convolve(y, np.ones(m) / m, mode='same')
    det = y - tr
    idx = np.array([np.nanmean(det[i::m]) if len(det[i::m]) else 0.0 for i in range(m)])
    idx -= idx.mean()
    ph = np.array([idx[(n + i) % m] for i in range(h)])
    des = y - np.array([idx[i % m] for i in range(n)])
    return ses(des, h) + ph

def sbc_class(y, adi_cut=None, cv2_cut=None):
    adi_cut=ADI_CUT if adi_cut is None else adi_cut
    cv2_cut=CV2_CUT if cv2_cut is None else cv2_cut
    if NOSEG: return 'smooth' if (y>0).mean()>0.6 else 'lumpy'
    nz = y[y > 0]
    if len(nz) < 2: return 'lumpy'
    adi = len(y) / len(nz)
    cv2 = (nz.std(ddof=1) / max(nz.mean(), EPS)) ** 2
    if adi < adi_cut:  return 'smooth' if cv2 < cv2_cut else 'erratic'
    return 'intermittent' if cv2 < cv2_cut else 'lumpy'

FN = dict(naive=naive, meank=meank, drift=drift, snaive=snaive, ses=ses,
          holt_damped=holt_damped, theta=theta, croston=croston, sba=sba,
          tsb=tsb, adida=adida, stl_ses=stl_ses)

POOL = {
 'smooth':       ['ses','holt_damped','theta','stl_ses','meank'],
 'erratic':      ['ses','theta','meank','naive','holt_damped'],
 'intermittent': ['croston','sba','tsb','adida','meank'],
 'lumpy':        ['croston','sba','tsb','adida','meank'],
}
POOL_AGG = ['naive','ses','holt_damped','theta','stl_ses','drift','meank','snaive']

def fc(name, y, h):
    f = np.asarray(FN[name](np.asarray(y, float), h), float)
    return np.clip(np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
