import numpy as np, pandas as pd, warnings
from scipy import stats
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

O = pd.read_csv('res_agg.csv').rename(columns={'theta':'theta_w'})
A = pd.read_csv('base_agg.csv')
HS=[1,3,6,12]; CORE=[c for c in O.unit.unique() if c!='__TOTAL__']

piv = A.pivot_table(index=['unit','t','h'], columns='model', values='yhat')
O = O.set_index(['unit','t','h']).join(piv, how='left').reset_index()
O['ens_eq'] = O[F.POOL_AGG].mean(axis=1)
inv = []
Ai = A.copy(); Ai['obs_at']=Ai.t+Ai.h-1
for r in O.itertuples():
    past = Ai[(Ai.unit==r.unit)&(Ai.obs_at<r.t)]
    if len(past) < 20: inv.append(np.nan); continue
    mse = past.assign(e2=(past.yhat-past.y)**2).groupby('model').e2.mean().reindex(F.POOL_AGG)
    w = (1/mse); w=w/w.sum()
    inv.append(float(np.nansum(getattr(r,'_asdict')()[m] if False else
              np.array([getattr(r,m) for m in F.POOL_AGG]) * w.values)))
O['ens_invmse'] = inv
O.to_csv('res_agg_full.csv', index=False)

METHODS = {
 'Naive':'naive','Сезонно-наивный':'snaive','Дрейф':'drift','Среднее за 3 мес':'meank',
 'SES':'ses','Holt (затух. тренд)':'holt_damped','Theta':'theta','STL+SES':'stl_ses',
 'Ансамбль равных весов':'ens_eq','Ансамбль 1/MSE (без сжатия)':'ens_invmse',
 'Bottom-up без слоя L0':'bu_nosurv','Bottom-up с контрактным слоем':'bu',
 'Without L0 (no survival weighting)':'ksia_noL0',
 'Without L3 (equal weights)':'ksia_noL3',
 'Without L4 (no reconciliation)':'ksia_noL4',
 'Full configuration':'ksia',
}

def tbl(df, level_name):
    rows=[]
    for nm,col in METHODS.items():
        r={'Метод':nm}
        for h in HS:
            g=df[(df.h==h)&df[col].notna()]
            if not len(g): r[f'MASE h={h}']=np.nan; continue
            r[f'MASE h={h}'] = np.mean(np.abs(g[col]-g.act)/g.sc)
            r[f'RMSSE h={h}'] = np.sqrt(np.mean(((g[col]-g.act)/g.sc)**2))
        rows.append(r)
    t=pd.DataFrame(rows).set_index('Метод')
    t.columns.name=level_name
    return t

TOT = O[O.unit=='__TOTAL__']; CIT = O[O.unit!='__TOTAL__']
tt, tc = tbl(TOT,'итог'), tbl(CIT,'города')

def dm(e1, e2, h, power=2):
    d = np.abs(e1)**power - np.abs(e2)**power
    d = d[np.isfinite(d)]; n=len(d)
    if n < 5: return np.nan, np.nan
    dbar=d.mean()
    g=[np.mean((d[:n-k]-dbar)*(d[k:]-dbar)) for k in range(h)]
    var=(g[0]+2*sum(g[1:]))/n
    if var<=0: return np.nan, np.nan
    stat=dbar/np.sqrt(var)
    corr=np.sqrt(max((n+1-2*h+h*(h-1)/n)/n,1e-9))
    stat*=corr
    return stat, 2*(1-stats.t.cdf(abs(stat), n-1))

print('='*100); print('ТАБЛИЦА 1. Точность на итоговом ряде (6 городов), MASE / RMSSE')
print(tt.round(3).to_string())
print(); print('='*100); print('ТАБЛИЦА 2. Точность на уровне городов (объединённо по 6 городам)')
print(tc.round(3).to_string())

print(); print('='*100); print('ТАБЛИЦА 3. Тест Диболда–Мариано: метод против эталонов (уровень городов)')
rows=[]
for nm,col in METHODS.items():
    if col=='ksia': continue
    r={'Эталон':nm}
    for h in HS:
        g=CIT[(CIT.h==h)&CIT[col].notna()]
        s,p = dm((g[col]-g.act)/g.sc, (g.ksia-g.act)/g.sc, h)
        r[f'DM h={h}']=s; r[f'p h={h}']=p
    rows.append(r)
DM=pd.DataFrame(rows).set_index('Эталон')
print(DM.round(3).to_string())
print('\nDM > 0 и p < 0.05 => метод статистически точнее эталона')

print(); print('='*100); print('ТАБЛИЦА 4. Критерий Уилкоксона по 6 городам (MASE метода vs эталон)')
rows=[]
for nm,col in METHODS.items():
    if col=='ksia': continue
    r={'Эталон':nm}
    for h in HS:
        a=[];b=[]
        for c in CORE:
            g=CIT[(CIT.h==h)&(CIT.unit==c)&CIT[col].notna()]
            if len(g)<3: continue
            a.append(np.mean(np.abs(g[col]-g.act)/g.sc)); b.append(np.mean(np.abs(g.ksia-g.act)/g.sc))
        if len(a)>=5:
            try: st,p=stats.wilcoxon(a,b); r[f'p h={h}']=p
            except Exception: r[f'p h={h}']=np.nan
            r[f'выигрышей h={h}']=int(sum(np.array(a)>np.array(b)))
    rows.append(r)
print(pd.DataFrame(rows).set_index('Эталон').round(3).to_string())

tt.to_csv('tab_total.csv'); tc.to_csv('tab_city.csv'); DM.to_csv('tab_dm.csv')
