import pandas as pd, numpy as np, re

df = pd.read_csv('raw_long2.csv', parse_dates=['term_end'])
AGG = re.compile(r'^(итог|общее|всего|свод|задолженност|оплатил|дебитор)')
df = df[~df.client.astype(str).str.lower().str.match(AGG)].copy()
df['region'] = df.region.fillna('не определён')

def nkey(s):
    s = re.sub(r'[«»"\'`]','',str(s).lower())
    s = re.sub(r'\b(тоо|гкп на пхв|гкп|кгп на пхв|кгп|ип|ао|ту|гу|ргп|филиал)\b','',s)
    return re.sub(r'[^a-zа-яё0-9]+','',s)
df['client_id'] = np.where(df.bin.notna(), 'B'+df.bin.astype(str).str.replace(r'\.0$','',regex=True),
                           'N'+df.client.map(nkey))
for c in ['kg','payment','price','plan_kg']:
    df[c] = pd.to_numeric(df[c], errors='coerce')
df.loc[df.kg<0,'kg']=np.nan
df['kg']=df.kg.fillna(0.0)
df['date']=pd.to_datetime(dict(year=df.year, month=df.month, day=1))
df = df[df.date < '2025-12-01']

df['node'] = df.client_id + '@' + df.region

g = (df.groupby(['node','date'], as_index=False)
       .agg(kg=('kg','sum'), payment=('payment','sum'), price=('price','mean'),
            term_end=('term_end','max'), plan_kg=('plan_kg','max'),
            client_id=('client_id','first'), region=('region','first'),
            segment=('segment','first'), org=('org','first')))

full=[]
for node, sub in g.groupby('node'):
    idx = pd.date_range(sub.date.min(), sub.date.max(), freq='MS')
    s = sub.set_index('date').reindex(idx)
    s['node']=node
    for c in ['client_id','region','segment','org']: s[c]=sub[c].iloc[0]
    s['kg']=s.kg.fillna(0.0); s['payment']=s.payment.fillna(0.0)
    s['term_end']=s.term_end.ffill().bfill(); s['plan_kg']=s.plan_kg.ffill().bfill()
    s['price']=s.price.ffill().bfill()
    full.append(s.rename_axis('date').reset_index())
P = pd.concat(full, ignore_index=True)
P.to_csv('panel.csv', index=False)

wide = P.pivot_table(index='node', columns='date', values='kg')
wide = wide.reindex(columns=pd.date_range('2022-01-01','2025-11-01',freq='MS'))
wide.to_csv('wide_kg.csv')
meta = P.groupby('node').agg(client_id=('client_id','first'), region=('region','first'),
                             segment=('segment','first'), org=('org','first'),
                             term_end=('term_end','max'), plan_kg=('plan_kg','max'),
                             first_obs=('date','min'), last_obs=('date','max'),
                             n_obs=('kg','size'), total_kg=('kg','sum'))
meta.to_csv('meta.csv')
print('узлов:', wide.shape[0], '| периодов:', wide.shape[1])
print('городов:', meta.region.nunique())
print(meta.groupby('region').agg(n=('total_kg','size'), kg=('total_kg','sum')).round(0).sort_values('kg',ascending=False).to_string())
