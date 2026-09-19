import numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

S=pickle.load(open('state.pkl','rb'))
Y,obs,city,dates,CORE=S['Y'],S['obs'],S['city'],S['dates'],S['CORE']
first_idx=S['first_idx']; T=len(dates); H=12; HS=[1,3,6,12]
city_idx={c:j for j,c in enumerate(CORE)}
R=pd.read_csv('res_agg.csv'); origins=sorted(R.t.unique())

def nu_window(t,w):
    out={}
    for c in CORE:
        v=[]
        for s in range(max(t-w,1),t):
            idx=[i for i in range(len(Y)) if city[i]==c and first_idx[i]==s and obs[i,s]]
            v.append(sum(Y[i,s] for i in idx))
        out[c]=float(np.mean(v)) if v else 0.0
    return out

NU12={t:nu_window(t,12) for t in origins}
NU3 ={t:nu_window(t,3)  for t in origins}

rows=[]
for r in R.itertuples():
    if r.h not in HS: continue
    t=int(r.t); h=int(r.h)
    if r.unit=='__TOTAL__':
        n12=sum(NU12[t].values()); n3=sum(NU3[t].values())
    else:
        n12=NU12[t][r.unit]; n3=NU3[t][r.unit]
    base=r.bu-n12
    rows.append(dict(unit=r.unit,t=t,h=h,act=r.act,sc=r.sc,
        none=base,
        flat12=base+n12,
        flat3=base+n3,
        damp08=base+n12*(0.8**(h-1)),
        damp06=base+n12*(0.6**(h-1)),
        short=base+(n12 if h<=3 else 0.0)))
D=pd.DataFrame(rows); D.to_csv('res_nu.csv',index=False)
NAMES={'none':'no new-business term','flat12':'12-month mean, flat (current)',
       'flat3':'3-month mean, flat','damp08':'12-month mean, damped φ=0.8',
       'damp06':'12-month mean, damped φ=0.6','short':'applied at h ≤ 3 only'}
for scope,lbl in [('__TOTAL__','COMPANY AGGREGATE'),('city','CITY LEVEL')]:
    d0=D[D.unit=='__TOTAL__'] if scope=='__TOTAL__' else D[D.unit!='__TOTAL__']
    print(f'\n=== {lbl}: MASE of the core configuration under different ν̂ policies ===')
    out=[]
    for k,nm in NAMES.items():
        r={'policy':nm}
        for h in HS:
            g=d0[d0.h==h]; r[f'h={h}']=round(float(np.mean(np.abs(g[k]-g.act)/g.sc)),3)
        out.append(r)
    print(pd.DataFrame(out).set_index('policy').to_string())
print('\n=== bias, company aggregate, kg/month ===')
d0=D[D.unit=='__TOTAL__']
for k,nm in NAMES.items():
    print(f'  {nm:32s}', [int(np.mean(d0[d0.h==h][k]-d0[d0.h==h].act)) for h in HS])
