import pandas as pd, numpy as np, os

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data')

BACK = {'Astana':'Астана','Almaty':'Алматы','Shymkent':'Шымкент','Aktobe':'Актобе',
        'Taraz':'Тараз','Kokshetau':'Кокшетау','Kostanay':'Костанай','Kyzylorda':'Кызылорда',
        'Atyrau':'Атырау','Semey':'Семей','Taldykorgan':'Талдыкорган','Oskemen':'Усть-Каменогорск',
        'South':'Юг'}

pan = pd.read_csv(os.path.join(DATA, 'panel_anonymised.csv'), parse_dates=['date','term_end'])
met = pd.read_csv(os.path.join(DATA, 'contract_meta.csv'),
                  parse_dates=['first_obs','last_obs','term_end'])
pan['region'] = pan.city.map(BACK).fillna(pan.city)
met['region'] = met.city.map(BACK).fillna(met.city)

wide = (pan.pivot_table(index='contract_id', columns='date', values='kg')
           .reindex(columns=pd.date_range('2022-01-01', '2025-11-01', freq='MS')))
wide.index.name = 'node'
wide.to_csv('wide_kg.csv')

meta = met.set_index('contract_id')[['region','term_end','first_obs','last_obs','n_obs']].copy()
meta.index.name = 'node'
meta['client_id'] = meta.index
meta['segment'] = meta['org'] = 'n/a'
meta['plan_kg'] = np.nan
meta['total_kg'] = pan.groupby('contract_id').kg.sum()
meta = meta[['client_id','region','segment','org','term_end','plan_kg',
             'first_obs','last_obs','n_obs','total_kg']]
meta.to_csv('meta.csv')

print('wide_kg.csv  %d contracts x %d months' % wide.shape)
print('meta.csv     %d contracts, %d cities' % (len(meta), meta.region.nunique()))
print('\nnext: pass1.py, pass2.py, then evaluate.py / revision.py / nu_variants.py, then revision3.py')
