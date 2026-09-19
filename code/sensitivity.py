import subprocess, os, json, numpy as np, pandas as pd, pickle, sys
CONF=[
 ('baseline',              dict()),
 ('ADI 1.20 / CV2 0.40',   dict(ADI_CUT='1.20',CV2_CUT='0.40')),
 ('ADI 1.50 / CV2 0.60',   dict(ADI_CUT='1.50',CV2_CUT='0.60')),
 ('no segmentation',       dict(NOSEG='1')),
 ('tau = 1',               dict(TAU='1')),
 ('tau = 4',               dict(TAU='4')),
 ('alpha = 0.05',          dict(ALPHA_INT='0.05')),
 ('alpha = 0.20',          dict(ALPHA_INT='0.20')),
]
S=pickle.load(open('state.pkl','rb')); CORE=S['CORE']; first_idx=S['first_idx']
Y,obs,city=S['Y'],S['obs'],S['city']
import collections
byfirst=collections.defaultdict(float)
for i in range(len(Y)):
    s=int(first_idx[i])
    if obs[i,s]: byfirst[(city[i],s)]+=float(Y[i,s])
def nu12(t):
    return {c: float(np.mean([byfirst.get((c,s),0.0) for s in range(max(t-12,1),t)]))
            if t>1 else 0.0 for c in CORE}
NU_CACHE={}
res=[]
for name,env in CONF:
    e=dict(os.environ); e.update(env)
    for script in ('pass1.py','pass2.py'):
        r=subprocess.run([sys.executable,script],env=e,capture_output=True,text=True)
        if r.returncode: print(name,script,'FAILED'); print(r.stderr[-600:]); break
    else:
        R=pd.read_csv('res_agg.csv')
        for t in sorted(R.t.unique()):
            if t not in NU_CACHE: NU_CACHE[t]=nu12(int(t))
        NUC=NU_CACHE
        T=R[R.unit=='__TOTAL__'].copy()
        T['nu']=[sum(NUC[int(t)].values()) for t in T.t]
        T['core']=np.where(T.h<=3, T.bu, T.bu-T.nu)
        row={'configuration':name}
        for h in [1,3,6,12]:
            g=T[T.h==h]; row[f'h={h}']=round(float(np.mean(np.abs(g.core-g.act)/g.sc)),3)
        res.append(row); print(f'  {name:24s}', {k:v for k,v in row.items() if k!="configuration"})
D=pd.DataFrame(res).set_index('configuration')
D.to_csv('tab_sensitivity.csv')
base=D.loc['baseline']
print('\n=== Sensitivity of the core configuration to a priori hyperparameters, MASE on the aggregate ===')
print(D.to_string())
print('\n=== relative deviation from baseline, % ===')
print(((D/base-1)*100).round(1).to_string())

e=dict(os.environ)
for k in ('ADI_CUT','CV2_CUT','ALPHA_INT','NOSEG','TAU'): e.pop(k,None)
for script in ('pass1.py','pass2.py'):
    subprocess.run([sys.executable,script],env=e,capture_output=True,text=True)
print('\nбазовая конфигурация восстановлена в res_agg.csv / res_node.csv')
