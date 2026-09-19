import numpy as np, pandas as pd, pickle, warnings, time, os
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

S = pickle.load(open('state.pkl','rb'))
CORE, dates, obs, Y = S['CORE'], S['dates'], S['obs'], S['Y']
city, term_idx, first_idx = S['city'], S['term_idx'], S['first_idx']
city_series, city_obsmask = S['city_series'], S['city_obsmask']
tot_series, tot_obs = S['tot_series'], S['tot_obs']
T = len(dates); H = 12; HS = [1,3,6,12]; NMIN = 10
LAMS = np.round(np.arange(0,1.01,0.1),2)

def scale_series(v,m):
    y=v[m]; return max(np.mean(np.abs(np.diff(y))),1e-6) if len(y)>1 else 1.0
node_scale = np.array([scale_series(Y[i],obs[i]) for i in range(len(Y))])
agg_scale = {c: scale_series(city_series[c],city_obsmask[c]) for c in CORE}
agg_scale['__TOTAL__'] = scale_series(tot_series,tot_obs)
city_idx = {c:j for j,c in enumerate(CORE)}
cityj = np.array([city_idx[c] for c in city])

R = pd.read_csv('base_node.csv')
NODE = {}
for cls, g in R.groupby('cls'):
    models = F.POOL[cls]
    w = g.pivot_table(index=['i','t','h'], columns='model', values='yhat').reindex(columns=models)
    a = g.groupby(['i','t','h']).y.first()
    ii = w.index.get_level_values('i').values; tt = w.index.get_level_values('t').values
    hh = w.index.get_level_values('h').values
    NODE[cls] = dict(models=models, I=ii, T=tt, Hh=hh, OBS=tt+hh-1,
                     ACT=a.values, SC=node_scale[ii], YH=w.values)
    NODE[cls]['E'] = (NODE[cls]['YH'] - NODE[cls]['ACT'][:,None]) / NODE[cls]['SC'][:,None]

A = pd.read_csv('base_agg.csv')
AGG = {}
for unit, g in A.groupby('unit'):
    w = g.pivot_table(index=['t','h'], columns='model', values='yhat').reindex(columns=F.POOL_AGG)
    a = g.groupby(['t','h']).y.first()
    tt = w.index.get_level_values('t').values; hh = w.index.get_level_values('h').values
    sc = agg_scale[unit]
    AGG[unit] = dict(T=tt, Hh=hh, OBS=tt+hh-1, ACT=a.values, YH=w.values, SC=sc,
                     E=(w.values - a.values[:,None])/sc)

TAU = float(os.environ.get('TAU',2.0))

def weights_from(E, sel, models, kw=None):
    M = len(models)
    if sel.sum() < 3: return np.full(M,1/M), 1.0
    Es = E[sel]; k = None if kw is None else kw[sel]
    good = np.isfinite(Es).all(axis=1)
    Es = Es[good]; k = None if k is None else k[good]
    if len(Es) < 3: return np.full(M,1/M), 1.0
    return K.mv_weights(Es, k)

def _weights_from_old(E, sel, models, kw=None):
    M = len(models)
    if sel.sum() < 3: return np.full(M,1/M), 1.0
    Es = E[sel]; k = np.ones(len(Es)) if kw is None else kw[sel]
    good = np.isfinite(Es).all(axis=1)
    Es, k = Es[good], k[good]
    if len(Es) < 3 or k.sum() <= 0: return np.full(M,1/M), 1.0
    k = k / k.sum()
    mse = (k[:,None]*Es**2).sum(axis=0)
    mse = np.where(mse>0, mse, np.max(mse)*10+1e-9)
    inv = 1/mse
    best, bw, bl = np.inf, np.full(M,1/M), 1.0
    for lam in LAMS:
        w = (1-lam)*inv/inv.sum() + lam/M
        v = float(np.sum(k*(Es@w)**2))
        if v < best: best, bw, bl = v, w, lam
    return bw, bl

t_start = time.time()
origins = sorted(set(R.t.unique()))
out_rows = []; node_rows = []; wlog = []
hz = {}
for t in origins:
    Wm = {}
    for cls, D in NODE.items():
        past = D['OBS'] < t
        for h in range(1,H+1):
            sel = past.copy()
            kw = np.exp(-np.abs(D['Hh'] - h)/TAU)
            if (past & (D['Hh']==h)).sum() >= NMIN:
                sel = past & (D['Hh']==h); kw = np.ones_like(kw)
            w,lam = weights_from(D['E'], sel, D['models'], kw)
            Wm[(cls,h)] = w
            if h in HS: wlog.append(dict(t=t,level='node',unit=cls,h=h,lam=lam,
                                         **{m:float(w[j]) for j,m in enumerate(D['models'])}))
    Wa = {}
    for unit, D in AGG.items():
        past = D['OBS'] < t
        for h in range(1,H+1):
            sel = past.copy()
            kw = np.exp(-np.abs(D['Hh'] - h)/TAU)
            if (past & (D['Hh']==h)).sum() >= 6:
                sel = past & (D['Hh']==h); kw = np.ones_like(kw)
            w,lam = weights_from(D['E'], sel, F.POOL_AGG, kw)
            Wa[(unit,h)] = w
            if h in HS: wlog.append(dict(t=t,level='agg',unit=unit,h=h,lam=lam,
                                         **{m:float(w[j]) for j,m in enumerate(F.POOL_AGG)}))

    if t not in hz: hz[t] = K.fit_hazard(Y, obs, term_idx, t)
    beta = hz[t]
    nu = K.new_entrant_rate(Y, obs, first_idx, city, t)

    bu = np.zeros((len(CORE),H)); bu_ns = np.zeros((len(CORE),H)); bu_eq = np.zeros((len(CORE),H))
    gap_c, lvl_c = {}, {}
    for cls, D in NODE.items():
        cur = D['T']==t
        if not cur.any(): continue
        Ii, Hi, Yh, Ai, Sci = D['I'][cur], D['Hh'][cur], D['YH'][cur], D['ACT'][cur], D['SC'][cur]
        yc = np.empty(len(Ii)); yq = np.nan_to_num(Yh).mean(axis=1)
        for h in range(1,H+1):
            m = Hi==h
            if m.any(): yc[m] = np.nan_to_num(Yh[m]) @ Wm[(cls,h)]
        for i in np.unique(Ii):
            if i not in gap_c:
                hist = Y[i,:t][obs[i,:t]]
                nz = np.flatnonzero(hist>0)
                gap_c[i] = len(hist)-1-nz[-1] if len(nz) else len(hist)
                lvl_c[i] = float(np.mean(hist[-3:]))
        pis = np.ones(len(Ii))
        if beta is not None:
            for k in range(len(Ii)):
                i,h = Ii[k], Hi[k]
                te = term_idx[i]
                exp_ = (not np.isnan(te)) and (t+h-1 >= te)
                pis[k] = K.survival(beta, gap_c[i], lvl_c[i], [exp_]*h)[h-1]
        for k in range(len(Ii)):
            j = cityj[Ii[k]]; h = Hi[k]
            bu[j,h-1] += yc[k]*pis[k]; bu_ns[j,h-1] += yc[k]; bu_eq[j,h-1] += yq[k]*pis[k]
            node_rows.append((Ii[k], t, h, cls, yc[k], yc[k]*pis[k], Ai[k], Sci[k]))
    elig = set()
    for cls,D in NODE.items(): elig |= set(D['I'][D['T']==t])
    for i in range(len(Y)):
        if i in elig or not obs[i,t-1]: continue
        hist = Y[i,:t][obs[i,:t]]
        if len(hist)==0: continue
        v = float(np.mean(hist[-3:]))
        bu[cityj[i]] += v; bu_ns[cityj[i]] += v; bu_eq[cityj[i]] += v
    for c in CORE:
        bu[city_idx[c]] += nu.get(c,0.0); bu_ns[city_idx[c]] += nu.get(c,0.0); bu_eq[city_idx[c]] += nu.get(c,0.0)

    th_raw, th_w = {}, {}
    for h in HS:
        same = [r for r in out_rows if r['unit'] in CORE and r['obs_at']<t and r['h']==h]
        if len(same) >= 6: prev, kk = same, np.ones(len(same))
        else:
            prev = [r for r in out_rows if r['unit'] in CORE and r['obs_at']<t]
            kk = np.array([np.exp(-abs(r['h']-h)/TAU) for r in prev]) if prev else np.array([])
        if len(prev) >= 6:
            eBU = np.array([(r['bu']-r['act'])/r['sc'] for r in prev])
            eD  = np.array([(r['dir']-r['act'])/r['sc'] for r in prev])
            w2,lam2 = K.mv_weights(np.c_[eBU,eD], kk, prior=np.array([1.0,0.0]))
            th_raw[h]=float(w2[0]); th_w[h]=float(len(same)) if len(same)>=6 else 1.0
            wlog.append(dict(t=t,level='theta',unit='city',h=h,lam=lam2,bu=float(w2[0])))
        else:
            th_raw[h]=1.0; th_w[h]=0.5
    th_mono = K.pava([th_raw[h] for h in HS], [th_w[h] for h in HS])
    TH = {h: float(th_mono[j]) for j,h in enumerate(HS)}

    for h in HS:
        if t+h-1 >= T: continue
        ok = True; yD = {}; act = {}; yEQ = {}
        for u in list(CORE)+['__TOTAL__']:
            D = AGG.get(u)
            m = (D['T']==t)&(D['Hh']==h) if D is not None else None
            if D is None or not m.any(): ok=False; break
            yD[u] = float(np.nan_to_num(D['YH'][m][0]) @ Wa[(u,h)])
            act[u] = float(D['ACT'][m][0])
            yEQ[u] = float(np.nan_to_num(D['YH'][m][0]).mean())
        if not ok: continue
        th = TH[h]
        base = np.array([th*bu[city_idx[c],h-1] + (1-th)*yD[c] for c in CORE])
        base_ns = np.array([th*bu_ns[city_idx[c],h-1] + (1-th)*yD[c] for c in CORE])
        base_eq = np.array([0.5*bu_eq[city_idx[c],h-1] + 0.5*yEQ[c] for c in CORE])
        top    = th*bu[:,h-1].sum()    + (1-th)*yD['__TOTAL__']
        top_ns = th*bu_ns[:,h-1].sum()  + (1-th)*yD['__TOTAL__']
        top_eq = 0.5*bu_eq[:,h-1].sum() + 0.5*yEQ['__TOTAL__']
        yvec = np.r_[top, base]
        yvec_ns = np.r_[top_ns, base_ns]
        yvec_eq = np.r_[top_eq, base_eq]
        Smat = np.vstack([np.ones((1,len(CORE))), np.eye(len(CORE))])
        ph = [r for r in out_rows if r['h']==h and r['obs_at']<t]
        E=[]
        for tt in sorted({r['t'] for r in ph}):
            rr={r['unit']:r for r in ph if r['t']==tt}
            if len(rr)==len(CORE)+1:
                E.append([rr['__TOTAL__']['base']-rr['__TOTAL__']['act']]+
                         [rr[c]['base']-rr[c]['act'] for c in CORE])
        Wcov = K.blend_cov(E, len(CORE))
        rec = K.mint(Smat, yvec, Wcov)
        rec_ns = K.mint(Smat, yvec_ns, Wcov)
        rec_eq = K.mint(Smat, yvec_eq, Wcov)
        for j,u in enumerate(['__TOTAL__']+CORE):
            out_rows.append(dict(unit=u,t=t,h=h,obs_at=t+h-1,act=act[u],sc=agg_scale[u],
                bu=(bu[:,h-1].sum() if u=='__TOTAL__' else bu[city_idx[u],h-1]),
                bu_nosurv=(bu_ns[:,h-1].sum() if u=='__TOTAL__' else bu_ns[city_idx[u],h-1]),
                dir=yD[u], dir_eq=yEQ[u], base=yvec[j], ksia=max(rec[j],0.0),
                ksia_noL0=max(rec_ns[j],0.0), ksia_noL3=max(rec_eq[j],0.0),
                ksia_noL4=max(yvec[j],0.0), theta=th))

O=pd.DataFrame(out_rows); N=pd.DataFrame(node_rows,columns=['i','t','h','cls','y_comb','y_surv','act','sc'])
O.to_csv('res_agg.csv',index=False); N.to_csv('res_node.csv',index=False)
pd.DataFrame(wlog).to_csv('weights_log.csv',index=False)
print(f'{time.time()-t_start:.0f}s | агрегатных оценок {len(O)} | узловых {len(N):,}')
print(O.groupby(['h']).size().to_string())
print(O.groupby(['unit','h']).size().unstack().to_string())
