import numpy as np, pickle, warnings
warnings.filterwarnings('ignore')
import fastmodels as F, ksia as K

S=pickle.load(open('state.pkl','rb'))
Y,obs,term=S['Y'].copy(),S['obs'],S['term_idx']
T=Y.shape[1]; rng=np.random.default_rng(7)
ORIGIN=30

cls0={};
for i in range(len(Y)):
    if obs[i,:ORIGIN].sum()>=12 and obs[i,ORIGIN-1]:
        cls0[i]=F.sbc_class(Y[i,:ORIGIN][obs[i,:ORIGIN]])
b0=K.fit_hazard(Y,obs,term,ORIGIN)
r0=K.fit_retention(Y,obs,term,ORIGIN)
fc0={i:F.fc('ses',Y[i,:ORIGIN][obs[i,:ORIGIN]],3) for i in list(cls0)[:200]}

Yp=Y.copy()
Yp[:,ORIGIN:]=np.abs(rng.normal(5000,2000,Yp[:,ORIGIN:].shape))

cls1={}
for i in range(len(Yp)):
    if obs[i,:ORIGIN].sum()>=12 and obs[i,ORIGIN-1]:
        cls1[i]=F.sbc_class(Yp[i,:ORIGIN][obs[i,:ORIGIN]])
b1=K.fit_hazard(Yp,obs,term,ORIGIN)
r1=K.fit_retention(Yp,obs,term,ORIGIN)
fc1={i:F.fc('ses',Yp[i,:ORIGIN][obs[i,:ORIGIN]],3) for i in list(cls0)[:200]}

ok_cls = all(cls0[i]==cls1[i] for i in cls0)
ok_b   = np.allclose(b0,b1)
ok_r   = np.allclose(r0,r1)
ok_fc  = all(np.allclose(fc0[i],fc1[i]) for i in fc0)
print(f'начальная точка T={ORIGIN} ({sum(1 for _ in cls0)} договоров)')
print(f'  L1 сегментация  (ADI/CV²) не зависит от будущего: {ok_cls}')
print(f'  L0 хазард спроса β         не зависит от будущего: {ok_b}   β={np.round(b0,4)}')
print(f'  L0 хазард удержания        не зависит от будущего: {ok_r}')
print(f'  L2 базовые прогнозы        не зависят от будущего: {ok_fc}')

cls_leak={i:F.sbc_class(Yp[i][obs[i]]) for i in cls0}
cls_ref ={i:F.sbc_class(Y[i][obs[i]])  for i in cls0}
changed=sum(1 for i in cls0 if cls_leak[i]!=cls_ref[i])
print(f'\nконтроль: при расчёте класса по ПОЛНОЙ истории класс меняется у {changed} из {len(cls0)} договоров')
print(f'  => тест чувствителен к утечке: {changed>0}')
assert ok_cls and ok_b and ok_r and ok_fc, 'ОБНАРУЖЕНА УТЕЧКА'
print('\nИТОГ: утечка информации из будущего в слоях L0, L1, L2 не обнаружена.')
