import numpy as np, pandas as pd, warnings
warnings.filterwarnings('ignore')
rng=np.random.default_rng(11)
O=pd.read_csv('res_agg_full.csv')
B=pd.read_csv('res_baselines.csv')
O=O.merge(B[['unit','t','h','naive_pi','ses_pi','mean3_pi','naive']].rename(
    columns={'naive':'bu_naive_nopi','naive_pi':'bu_naive_pi','ses_pi':'bu_ses_pi',
             'mean3_pi':'bu_mean3_pi'}),on=['unit','t','h'],how='left')
HS=[1,3,6,12]; NB=4000
METH={'naive':'Наивный','ses':'SES','theta':'Theta','ens_eq':'Ансамбль равных весов',
      'bu_naive_nopi':'BU-наивный, без π','bu_naive_pi':'BU-наивный × π','bu_ses_pi':'BU-SES × π',
      'ksia_noL0':'Without L0','ksia_noL3':'Without L3','ksia_noL4':'Without L4',
      'ksia':'Full configuration','bu':'Core (L0-L3)'}

def boot(d,col,h):
    g=d.groupby('t').apply(lambda x: pd.Series({
        's':np.sum(np.abs(x[col]-x.act)/x.sc),'n':len(x)}))
    s=g.s.values; n=g.n.values; N=len(s)
    if N<4: return np.nan,np.nan,np.nan
    base=s.sum()/n.sum()
    L=max(1,min(h,N//2)); nb=int(np.ceil(N/L))
    st=rng.integers(0,N-L+1,size=(NB,nb))
    idx=(st[:,:,None]+np.arange(L)[None,None,:]).reshape(NB,-1)[:,:N]
    vals=s[idx].sum(1)/n[idx].sum(1)
    lo,hi=np.percentile(vals,[2.5,97.5])
    return base,lo,hi

for scope,lbl in [('__TOTAL__','ИТОГОВЫЙ РЯД (6 городов)'),('city','УРОВЕНЬ ГОРОДОВ')]:
    d0=O[O.unit=='__TOTAL__'] if scope=='__TOTAL__' else O[O.unit!='__TOTAL__']
    print(f'\n=== {lbl}: MASE и 95 % блочный бутстрэп-интервал ===')
    rows=[]
    for col,nm in METH.items():
        if col not in d0.columns: continue
        r={'Метод':nm}
        for h in HS:
            d=d0[(d0.h==h)&d0[col].notna()]
            if not len(d): r[f'h={h}']='—'; continue
            b,lo,hi=boot(d,col,h)
            r[f'h={h}']=f'{b:.2f} [{lo:.2f}; {hi:.2f}]'
        rows.append(r)
    df=pd.DataFrame(rows).set_index('Метод')
    print(df.to_string())
    print('начальных точек:', {f'h={h}':int(d0[d0.h==h].t.nunique()) for h in HS})
    df.to_csv(f'tab_boot_{"tot" if scope=="__TOTAL__" else "city"}.csv')
