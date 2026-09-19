import numpy as np, pandas as pd, time, pickle
import fastmodels as F

H = 12
L_MIN_NODE, L_MIN_AGG = 12, 15
CORE = ['Астана','Тараз','Алматы','Актобе','Кокшетау','Шымкент']

W = pd.read_csv('wide_kg.csv', index_col=0); W.columns = pd.to_datetime(W.columns)
M = pd.read_csv('meta.csv', index_col=0, parse_dates=['term_end','first_obs','last_obs'])
M = M.loc[W.index]
dates = W.columns
obs = W.notna().values
Y = np.nan_to_num(W.values, nan=0.0)
city = M.region.values
keep = np.isin(city, CORE)
Y, obs, city, M = Y[keep], obs[keep], city[keep], M[keep]
nodes = M.index.values
term_idx = np.array([np.searchsorted(dates, pd.Timestamp(te).to_period('M').to_timestamp())
                     if pd.notna(te) else np.nan for te in M.term_end])
first_idx = obs.argmax(axis=1)
T = len(dates)
print(f'узлов {len(nodes)}, периодов {T}, городов {len(set(city))}')

city_series, city_obsmask = {}, {}
for c in CORE:
    m = city == c
    v = np.where(obs[m], Y[m], 0.0).sum(axis=0)
    o = obs[m].any(axis=0)
    city_series[c] = v; city_obsmask[c] = o
tot_obs = np.all([city_obsmask[c] for c in CORE], axis=0)
tot_series = np.sum([city_series[c] for c in CORE], axis=0)
print('итоговый ряд наблюдаем с', dates[tot_obs.argmax()].date(), 'по', dates[::-1][tot_obs[::-1].argmax()].date())

recs = []
arecs = []
t0 = time.time()
origins = range(L_MIN_NODE, T)
for t in origins:
    for i in range(len(nodes)):
        if not obs[i, t - 1]: continue
        hist_mask = obs[i, :t]
        if hist_mask.sum() < L_MIN_NODE: continue
        y = Y[i, :t][hist_mask]
        cls = F.sbc_class(y)
        pool = F.POOL[cls]
        hh = min(H, T - t)
        f = {m: F.fc(m, y, hh) for m in pool}
        for k in range(hh):
            if not obs[i, t + k]: continue
            for m in pool:
                recs.append((i, t, k + 1, cls, m, f[m][k], Y[i, t + k]))
    for name, ser, om in ([(c, city_series[c], city_obsmask[c]) for c in CORE]
                          + [('__TOTAL__', tot_series, tot_obs)]):
        hm = om[:t]
        if hm.sum() < L_MIN_AGG: continue
        y = ser[:t][hm]
        hh = min(H, T - t)
        f = {m: F.fc(m, y, hh) for m in F.POOL_AGG}
        for k in range(hh):
            if not om[t + k]: continue
            for m in F.POOL_AGG:
                arecs.append((name, t, k + 1, m, f[m][k], ser[t + k]))
    if (t - L_MIN_NODE) % 8 == 0:
        print(f'  origin {t}/{T}  {time.time()-t0:.0f}s  node-rows={len(recs)}')

R = pd.DataFrame(recs, columns=['i','t','h','cls','model','yhat','y'])
A = pd.DataFrame(arecs, columns=['unit','t','h','model','yhat','y'])
R.to_parquet if False else R.to_csv('base_node.csv', index=False)
A.to_csv('base_agg.csv', index=False)
pickle.dump(dict(nodes=nodes, city=city, dates=dates, obs=obs, Y=Y, term_idx=term_idx,
                 first_idx=first_idx, CORE=CORE, city_series=city_series,
                 city_obsmask=city_obsmask, tot_series=tot_series, tot_obs=tot_obs),
            open('state.pkl','wb'))
print(f'готово за {time.time()-t0:.0f}s | узловых записей {len(R):,} | агрегатных {len(A):,}')
