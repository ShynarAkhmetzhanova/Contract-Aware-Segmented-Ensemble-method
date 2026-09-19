import numpy as np, pandas as pd, pickle, warnings
warnings.filterwarnings('ignore')
S=pickle.load(open('state.pkl','rb'))
Y,obs,city,CORE,first_idx=S['Y'],S['obs'],S['city'],S['CORE'],S['first_idx']
HS=[1,3,6,12]; rng=np.random.default_rng(11); NB=4000
NU=pd.read_csv('res_nu.csv')
O=pd.read_csv('res_agg_full.csv')
B=pd.read_csv('res_baselines.csv')

core=NU[['unit','t','h','act','sc','short','none','flat12']].rename(columns={'short':'core_v2'})
O2=O.merge(core[['unit','t','h','core_v2']],on=['unit','t','h'],how='left')
nu_by=(NU.set_index(['unit','t','h']).flat12-NU.set_index(['unit','t','h']).none)
B=B.set_index(['unit','t','h'])
for c in ['naive_pi','ses_pi','mean3_pi']:
    B[c+'_v2']=np.where(B.index.get_level_values('h')<=3, B[c], B[c]-nu_by.reindex(B.index).fillna(0))
B=B.reset_index()
O2=O2.merge(B[['unit','t','h','naive_pi_v2','ses_pi_v2','naive']].rename(
    columns={'naive':'bu_np'}),on=['unit','t','h'],how='left')
O2.to_csv('res_agg_v2.csv',index=False)
m=lambda d,c: float(np.mean(np.abs(d[c]-d.act)/d.sc))
def boot(d,col,h):
    g=d.groupby('t').apply(lambda x: pd.Series({'s':np.sum(np.abs(x[col]-x.act)/x.sc),'n':len(x)}))
    s=g.s.values; n=g.n.values; N=len(s); base=s.sum()/n.sum()
    L=max(1,min(h,N//2)); nb=int(np.ceil(N/L))
    st=rng.integers(0,N-L+1,size=(NB,nb))
    idx=(st[:,:,None]+np.arange(L)[None,None,:]).reshape(NB,-1)[:,:N]
    v=s[idx].sum(1)/n[idx].sum(1)
    return base,*np.percentile(v,[2.5,97.5])
T=O2[O2.unit=='__TOTAL__']; Cy=O2[O2.unit!='__TOTAL__']
print('=== REVISED core configuration (ν̂ at h ≤ 3 only): MASE [95 % block bootstrap] ===')
for scope,d0,lbl in [('t',T,'aggregate'),('c',Cy,'city level')]:
    print(f'-- {lbl}')
    for col,nm in [('naive','Naive'),('ses','SES'),('theta','Theta'),('ens_eq','Equal-weight'),
                   ('bu_np','Contract-level naive, no pi'),('naive_pi_v2','Contract-level naive x pi'),
                   ('ksia_noL0','Core w/o L0'),('ksia','Core + reconciliation'),
                   ('core_v2','Core v2')]:
        if col not in d0.columns: continue
        out=[]
        for h in HS:
            d=d0[(d0.h==h)&d0[col].notna()]
            b,lo,hi=boot(d,col,h); out.append(f'{b:.2f} [{lo:.2f}; {hi:.2f}]')
        print(f'   {nm:30s}', ' | '.join(out))
print()
print('=== Bias, aggregate, kg/month (level 80 526) ===')
for col,nm in [('naive','Naive'),('ens_eq','Equal-weight'),('core_v2','Core v2')]:
    print(f'  {nm:16s}', [f'{np.mean(T[T.h==h][col]-T[T.h==h].act):+8.0f} ({np.mean(T[T.h==h][col]-T[T.h==h].act)/80526*100:+5.1f}%)' for h in HS])
print()
print('=== Decomposition, aggregate, MASE (consistent nu policy) ===')
for col,nm in [('naive','Naive on aggregate'),('bu_np','+ contract-level'),
               ('naive_pi_v2','+ survival pi'),('core_v2','+ segmentation & combination')]:
    print(f'  {nm:32s}', [round(m(T[T.h==h],col),3) for h in HS])
