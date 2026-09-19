import openpyxl, glob, os, re, datetime as dt
import pandas as pd, numpy as np

MONTHS={'январ':1,'феврал':2,'март':3,'апрел':4,'май':5,'мая':5,'июн':6,'июл':7,'август':8,
        'сентябр':9,'октябр':10,'ноябр':11,'декабр':12}
def norm(s): return '' if s is None else re.sub(r'\s+',' ',str(s)).strip().lower()
def month_of(h):
    h=norm(h)
    if not h or not re.search(r'(^|\b)(кг|шт|кол)',h): return None
    for k,v in MONTHS.items():
        if k in h: return v
def is_pay(h): return 'оплат' in norm(h)
FILES={'029f16fd':(2025,'2025'),'396fde80':(2022,'2022'),'6557833b':(2023,'2023 осн'),
       'e781a534':(2024,'2024'),'e9429227':(2023,'2023 ЮГ')}
REGMAP=[('кокшетау','Кокшетау'),('астана','Астана'),('алматы','Алматы'),('актобе','Актобе'),
        ('акт.','Актобе'),('акт ','Актобе'),('костанай','Костанай'),('тараз','Тараз'),
        ('усть','Усть-Каменогорск'),('кызылорда','Кызылорда'),('шымкент','Шымкент'),
        ('талдыкорган','Талдыкорган'),('атырау','Атырау'),('семей','Семей'),('юг','Юг')]
SHEET_REGION={'аг гп':'Астана','аг част':'Астана','эко аст.':'Астана','эко част аст':'Астана',
              'аклер групп':'Тараз','эко рбк':'Тараз','эко рбк част':'Тараз',
              'эко рбк шымкент':'Шымкент','эко рбк филиал шымкент':'Шымкент',
              'аг юг гос':'Юг','аг юг част':'Юг','эко юг':'Юг','эко юг част':'Юг',
              'фл акт эко':'Актобе','эко акт.':'Актобе'}
BAD=re.compile(r'^(итог|общее|всего|свод|задолженност|оплатил|долг|остаток|не оплат|дебитор|примечан|план\b|сумма)')
GH={'эко-рбк','аклер групп','aghelp','эко рбк','agh'}

def parse_term(v, year):
    if v is None: return None
    if isinstance(v, dt.datetime): return v.date()
    s=str(v)
    m=re.search(r'(\d{1,2})[.\-/](\d{1,2})[.\-/](\d{2,4})', s)
    if m:
        dd,mm,yy=int(m.group(1)),int(m.group(2)),int(m.group(3))
        yy = yy+2000 if yy<100 else yy
        try: return dt.date(yy,mm,dd)
        except ValueError: return None
    m=re.search(r'(20\d{2})', s)
    if m: return dt.date(int(m.group(1)),12,31)
    return None

rows=[]
for f in sorted(glob.glob('source/*.xlsx')):
    key=os.path.basename(f)[:8]; year,src=FILES[key]
    wb=openpyxl.load_workbook(f,read_only=True,data_only=True)
    for ws in wb.worksheets:
        t=norm(ws.title)
        if re.search(r'свод|дебитор|оплата нал|кбу|экобокс|кофе',t): continue
        data=list(ws.iter_rows(min_row=1,max_row=min(ws.max_row or 3000,3000),max_col=130,values_only=True))
        best,bi=0,None
        for i in range(min(6,len(data))):
            c=sum(1 for h in data[i] if month_of(h))
            if c>best: best,bi=c,i
        if bi is None or best<6: continue
        hdr=list(data[bi]); mcols={}
        for j,h in enumerate(hdr):
            m=month_of(h)
            if m and m not in mcols:
                mcols[m]=(j, j+1 if j+1<len(hdr) and is_pay(hdr[j+1]) else None)
        def fc(pat):
            for j,h in enumerate(hdr):
                if re.search(pat,norm(h)): return j
            return None
        cname=fc(r'наименован')
        if cname is None:
            cand,bn=None,0
            for j in range(0,min(4,len(hdr))):
                n=sum(1 for r in data[bi+1:] if j<len(r) and isinstance(r[j],str) and len(r[j].strip())>3)
                if n>bn: bn,cand=n,j
            cname=cand
        cbin=fc(r'бин'); cprice=fc(r'цена за кг'); cterm=fc(r'срок действия')
        cplan=fc(r'^кг,? ?шт|^кг$|^кол-?во'); cplan2=fc(r'^план')
        s=norm(ws.title); region=None
        for n_,r_ in REGMAP:
            if n_ in s: region=r_; break
        region = region or SHEET_REGION.get(s)
        seg='частный' if re.search(r'част|фл ',s) else ('гос' if re.search(r'\bгп\b|гос',s) else 'не указан')
        org='Эко-РБК' if (s.startswith('эко') or 'рбк' in s) else ('Аклер Групп' if (s.startswith('аг') or 'аклер' in s) else ('AGH/Эко-РБК' if key=='029f16fd' else 'не указан'))
        for r in data[bi+1:]:
            nm=r[cname] if cname is not None and cname<len(r) else None
            nm=re.sub(r'\s+',' ',str(nm)).strip() if nm is not None else ''
            if not nm: continue
            nl=norm(nm)
            if BAD.match(nl) or nl in GH: continue
            vals={}
            for m,(j,pj) in mcols.items():
                kg=r[j] if j<len(r) else None
                pay=r[pj] if pj is not None and pj<len(r) else None
                vals[m]=(kg if isinstance(kg,(int,float)) else None, pay if isinstance(pay,(int,float)) else None)
            if all(v[0] is None and v[1] is None for v in vals.values()): continue
            bn_=r[cbin] if cbin is not None and cbin<len(r) else None
            bn_=re.sub(r'\D','',str(bn_)) if bn_ is not None else ''
            pr=r[cprice] if cprice is not None and cprice<len(r) else None
            term=parse_term(r[cterm] if cterm is not None and cterm<len(r) else None, year)
            plan_kg=r[cplan] if cplan is not None and cplan<len(r) else None
            plan_sum=r[cplan2] if cplan2 is not None and cplan2<len(r) else None
            for m,(kg,pay) in vals.items():
                rows.append(dict(year=year,month=m,file=src,sheet=ws.title,region=region,segment=seg,org=org,
                                 client=nm,bin=bn_ if len(bn_)==12 else None,
                                 price=pr if isinstance(pr,(int,float)) else None,
                                 term_end=term,
                                 plan_kg=plan_kg if isinstance(plan_kg,(int,float)) else None,
                                 plan_sum=plan_sum if isinstance(plan_sum,(int,float)) else None,
                                 kg=kg, payment=pay))
    wb.close()
df=pd.DataFrame(rows)
df.to_csv('raw_long2.csv',index=False)
print(df.shape, '| term_end заполнен:', df.term_end.notna().mean().round(3), '| plan_kg:', df.plan_kg.notna().mean().round(3))
print(df.term_end.dropna().astype(str).str[:4].value_counts().head(8).to_string())
