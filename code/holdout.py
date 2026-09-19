import numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

CORE=['Астана','Тараз','Алматы','Актобе','Кокшетау','Шымкент']
W=pd.read_csv('wide_kg.csv',index_col=0); W.columns=pd.to_datetime(W.columns)
M=pd.read_csv('meta.csv',index_col=0,parse_dates=['term_end'])
M=M.loc[W.index]
dates=W.columns; T=len(dates)
obs=W.notna().values; Y=np.nan_to_num(W.values,nan=0.0)
region=M.region.values
term_idx=np.array([np.searchsorted(dates,pd.Timestamp(te).to_period('M').to_timestamp())
                   if pd.notna(te) else np.nan for te in M.term_end])
is_core=np.isin(region,CORE)
HOLD=[r for r in pd.unique(region) if r not in CORE and r!='Юг']
print('удерживаемые города:',HOLD)
cov={}
for r in HOLD:
    m=region==r
    o=obs[m].any(axis=0)
    cov[r]=(int(o.sum()), str(dates[o.argmax()].date()), str(dates[::-1][o[::-1].argmax()].date()))
for r,v in cov.items(): print(f'  {r:18s} {v[0]:2d} мес  {v[1]} … {v[2]}')

WL=pd.read_csv('weights_log.csv')
Wm={}
for cls in F.POOL:
    g=WL[(WL.level=='node')&(WL.unit==cls)]
    for h in range(1,13):
        gh=g[g.h==h] if len(g[g.h==h]) else g
        if not len(gh): Wm[(cls,h)]=np.full(len(F.POOL[cls]),1/len(F.POOL[cls])); continue
        row=gh.sort_values('t').iloc[-1]
        w=np.array([row.get(m,np.nan) for m in F.POOL[cls]],float)
        w=np.nan_to_num(w,nan=1/len(F.POOL[cls])); Wm[(cls,h)]=w/max(w.sum(),1e-9)

HS=[1,3,6,12]; L_MIN=8
rows=[]
for r in HOLD:
    m=region==r
    idx=np.flatnonzero(m)
    o=obs[m].any(axis=0)
    t_from,t_to=int(o.argmax()), int(len(o)-1-o[::-1].argmax())
    ser=np.where(obs[m],Y[m],0.0).sum(axis=0)
    n_obs=t_to-t_from+1
    if n_obs<16: continue
    sc=max(np.mean(np.abs(np.diff(ser[t_from:t_to+1]))),1e-6)
    for t in range(t_from+12, t_to+1):
        beta=K.fit_hazard(Y[is_core],obs[is_core],term_idx[is_core],t)
        bu=np.zeros(12); bu_nopi=np.zeros(12); naive_c=np.zeros(12); ses_c=np.zeros(12)
        for i in idx:
            if not obs[i,t-1]: continue
            hm=obs[i,:t]; y=Y[i,:t][hm]
            if len(y)==0: continue
            if hm.sum()<L_MIN:
                v=float(np.mean(y[-3:])); bu+=v; bu_nopi+=v; naive_c+=v; ses_c+=v; continue
            cls=F.sbc_class(y); pool=F.POOL[cls]
            fh=np.array([F.fc(mm,y,12) for mm in pool])
            yc=np.array([float(fh[:,k]@Wm.get((cls,k+1),np.full(len(pool),1/len(pool)))) for k in range(12)])
            nz=np.flatnonzero(y>0); gap=len(y)-1-nz[-1] if len(nz) else len(y)
            lvl=float(np.mean(y[-3:])); te=term_idx[i]
            exp_h=[(te==te) and (t+h-1>=te) for h in range(1,13)]
            pi=K.survival(beta,gap,lvl,exp_h) if beta is not None else np.ones(12)
            bu+=yc*pi; bu_nopi+=yc
            naive_c+=F.fc('naive',y,12); ses_c+=F.fc('ses',y,12)
        for h in HS:
            if t+h-1>t_to: continue
            rows.append(dict(city=r,t=t,h=h,act=float(ser[t+h-1]),sc=sc,
                ksia_core=float(bu[h-1]), bu_nopi=float(bu_nopi[h-1]),
                bu_naive=float(naive_c[h-1]),
                naive_agg=float(ser[t-1]),
                ses_agg=float(F.fc('ses',ser[t_from:t],1)[0]),
                mean3_agg=float(np.mean(ser[t-3:t]))))
D=pd.DataFrame(rows)
D.to_csv('res_holdout.csv',index=False)
print(f'\nоценок: {len(D)} | городов: {D.city.nunique()} | начальных точек: {D.t.nunique()}')
print(D.groupby(['city','h']).size().unstack().to_string())
NAMES={'naive_agg':'Наивный (агрегат города)','ses_agg':'SES (агрегат города)',
       'mean3_agg':'Среднее за 3 мес (агрегат)','bu_naive':'BU-наивный, без π',
       'bu_nopi':'Core without L0','ksia_core':'Core (L0-L3)'}
print('\n=== MASE на удерживаемых городах ===')
out=[]
for k,nm in NAMES.items():
    r={'Метод':nm}
    for h in HS:
        g=D[D.h==h]
        r[f'h={h}']=np.mean(np.abs(g[k]-g.act)/g.sc) if len(g) else np.nan
    out.append(r)
print(pd.DataFrame(out).set_index('Метод').round(3).to_string())
print('\nчисло оценок по горизонтам:', {h:int((D.h==h).sum()) for h in HS})
