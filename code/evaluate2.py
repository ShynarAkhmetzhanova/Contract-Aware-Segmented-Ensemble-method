import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
import ksia as K, fastmodels as F

O = pd.read_csv('res_agg_full.csv')
HS=[1,3,6,12]; CORE=[c for c in O.unit.unique() if c!='__TOTAL__']

def conformal_eval(col, alpha):
    rows=[]
    for unit, g in O.groupby('unit'):
        g=g.sort_values(['h','t'])
        for h in HS:
            gh=g[g.h==h].sort_values('t')
            for r in gh.itertuples():
                past = O[(O.unit==unit)&(O.h==h)&(O.obs_at<r.t)]
                if len(past)<5:
                    past = O[(O.unit==unit)&(O.h<=h)&(O.obs_at<r.t)]
                if len(past)<5: continue
                s = np.abs(past[col]-past.act)/past.sc
                q = K.conformal_q(s, alpha)
                if not np.isfinite(q): continue
                lo, hi = max(r.__getattribute__(col)-q*r.sc,0), r.__getattribute__(col)+q*r.sc
                covg = int(lo <= r.act <= hi)
                w = hi-lo
                msis = (w + (2/alpha)*max(lo-r.act,0) + (2/alpha)*max(r.act-hi,0))/r.sc
                rows.append(dict(unit=unit,h=h,t=r.t,covg=covg,width=w/r.sc,msis=msis))
    return pd.DataFrame(rows)

print('='*100); print('ТАБЛИЦА 5. Качество интервальных прогнозов (конформные интервалы)')
res=[]
for col,nm in [('ksia','Full configuration'),('bu','Bottom-up с контрактным слоем'),('naive','Naive')]:
    for a,lvl in [(0.20,'80%'),(0.05,'95%')]:
        d=conformal_eval(col,a)
        if not len(d): continue
        for h in HS:
            dh=d[d.h==h]
            if not len(dh): continue
            res.append(dict(Метод=nm, Уровень=lvl, h=h,
                            Покрытие=dh.covg.mean(), Ширина=dh.width.mean(), MSIS=dh.msis.mean()))
PI=pd.DataFrame(res)
print(PI.pivot_table(index=['Метод','Уровень'],columns='h',values=['Покрытие','MSIS']).round(3).to_string())
PI.to_csv('tab_pi.csv',index=False)

N = pd.read_csv('res_node.csv')
N['mase_comb']=np.abs(N.y_comb-N.act)/N.sc
N['mase_surv']=np.abs(N.y_surv-N.act)/N.sc
print(); print('='*100); print('ТАБЛИЦА 6. Точность на уровне договоров по сегментам (ADI/CV²), MASE')
t=N[N.h.isin(HS)].pivot_table(index='cls',columns='h',values='mase_comb',aggfunc='mean')
cnt=N[N.h==1].groupby('cls').i.nunique()
vol=pd.read_csv('res_node.csv').groupby('cls').act.sum(); vol=vol/vol.sum()
t.insert(0,'Договоров',cnt); t.insert(1,'Доля объёма',vol.round(3))
print(t.round(3).to_string())
t.to_csv('tab_seg.csv')

W=pd.read_csv('weights_log.csv')
print(); print('='*100); print('ТАБЛИЦА 7. Оценённые веса и интенсивность сжатия')
th=W[W.level=='theta'].groupby('h').agg(theta_bu=('bu','mean'), lam=('lam','mean'))
print('Вес bottom-up θ_h и интенсивность сжатия λ:'); print(th.round(3).to_string())
mw=W[W.level=='node'].groupby(['unit','h'])[[c for c in W.columns if c in F.FN]].mean()
print(); print('Средние веса моделей внутри сегментов (h=1 и h=12):')
print(mw.loc[(slice(None),[1,12]),:].round(3).dropna(axis=1,how='all').to_string())
aw=W[W.level=='agg'].groupby('h')[[c for c in W.columns if c in F.FN]].mean()
print(); print('Средние веса моделей на агрегатном уровне:'); print(aw.round(3).to_string())
th.to_csv('tab_theta.csv'); mw.to_csv('tab_modelweights.csv')
