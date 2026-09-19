import numpy as np, pandas as pd, pickle, warnings, time
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

S=pickle.load(open('state.pkl','rb'))
Y,obs,city,dates,CORE=S['Y'],S['obs'],S['city'],S['dates'],S['CORE']
term_idx,first_idx=S['term_idx'],S['first_idx']
city_series,city_obsmask=S['city_series'],S['city_obsmask']
tot_series,tot_obs=S['tot_series'],S['tot_obs']
T=len(dates); H=12; HS=[1,3,6,12]; L_MIN=12
city_idx={c:j for j,c in enumerate(CORE)}
cityj=np.array([city_idx[c] for c in city])

def scale_series(v,m):
    y=v[m]; return max(np.mean(np.abs(np.diff(y))),1e-6) if len(y)>1 else 1.0
agg_scale={c:scale_series(city_series[c],city_obsmask[c]) for c in CORE}
agg_scale['__TOTAL__']=scale_series(tot_series,tot_obs)

R=pd.read_csv('res_agg.csv')
origins=sorted(R.t.unique())
print('начальных точек:',len(origins),'| диапазон',min(origins),'-',max(origins))

rows=[]
t0=time.time()
for t in origins:
    beta=K.fit_hazard(Y,obs,term_idx,t)
    nu=K.new_entrant_rate(Y,obs,first_idx,city,t)
    acc={k:np.zeros((len(CORE),H)) for k in
         ['naive','naive_pi','ses','ses_pi','mean3','mean3_pi','mean3_pi_nonu']}
    n_term_known=0; n_active=0; n_tail=0
    for i in range(len(Y)):
        if not obs[i,t-1]: continue
        hm=obs[i,:t]
        y=Y[i,:t][hm]; j=cityj[i]
        if hm.sum()<L_MIN:
            if len(y)==0: continue
            v=float(np.mean(y[-3:])); n_tail+=1
            for k in acc: acc[k][j]+=v
            continue
        n_active+=1
        nz=np.flatnonzero(y>0); gap=len(y)-1-nz[-1] if len(nz) else len(y)
        lvl=float(np.mean(y[-3:]))
        te=term_idx[i]
        known = te==te
        if known: n_term_known+=1
        exp_h=[known and (t+h-1>=te) for h in range(1,H+1)]
        pi=K.survival(beta,gap,lvl,exp_h) if beta is not None else np.ones(H)
        f={'naive':F.fc('naive',y,H),'ses':F.fc('ses',y,H),'mean3':F.fc('meank',y,H)}
        for k in ('naive','ses','mean3'):
            acc[k][j]+=f[k]
            acc[k+'_pi'][j]+=f[k]*pi
        acc['mean3_pi_nonu'][j]+=f['mean3']*pi
    for c in CORE:
        for k in acc:
            if k!='mean3_pi_nonu': acc[k][city_idx[c]]+=nu.get(c,0.0)
    for h in HS:
        if t+h-1>=T: continue
        for c in CORE:
            if not city_obsmask[c][t+h-1]: continue
            rows.append(dict(unit=c,t=t,h=h,act=float(city_series[c][t+h-1]),sc=agg_scale[c],
                **{k:float(acc[k][city_idx[c],h-1]) for k in acc}))
        if tot_obs[t+h-1]:
            rows.append(dict(unit='__TOTAL__',t=t,h=h,act=float(tot_series[t+h-1]),
                sc=agg_scale['__TOTAL__'],
                **{k:float(acc[k][:,h-1].sum()) for k in acc}))
    if t==origins[0]:
        print(f'  на первой точке: договоров с историей ≥12 мес {n_active} (со сроком {n_term_known}, '
              f'{n_term_known/max(n_active,1):.1%}), в «хвосте» {n_tail}')
B=pd.DataFrame(rows)
B.to_csv('res_baselines.csv',index=False)
print(f'{time.time()-t0:.0f}s | строк {len(B)}')

NAMES={'naive':'BU-наивный (без π)','naive_pi':'BU-наивный × π',
       'ses':'BU-SES (без π)','ses_pi':'BU-SES × π',
       'mean3':'BU-среднее3 (без π)','mean3_pi':'BU-среднее3 × π',
       'mean3_pi_nonu':'BU-среднее3 × π, без притока ν̂'}
for scope,lbl in [('__TOTAL__','ИТОГОВЫЙ РЯД'),('city','УРОВЕНЬ ГОРОДОВ')]:
    d=B[B.unit=='__TOTAL__'] if scope=='__TOTAL__' else B[B.unit!='__TOTAL__']
    print(f'\n=== {lbl}: MASE простых контрактных бейзлайнов ===')
    out=[]
    for k,nm in NAMES.items():
        r={'Метод':nm}
        for h in HS:
            g=d[d.h==h]
            r[f'h={h}']=np.mean(np.abs(g[k]-g.act)/g.sc)
        out.append(r)
    print(pd.DataFrame(out).set_index('Метод').round(3).to_string())
