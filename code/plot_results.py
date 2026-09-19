import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'Liberation Sans','font.size':8,
 'mathtext.fontset':'dejavusans','figure.dpi':600,
 'axes.grid':True,'axes.axisbelow':True,
 'grid.color':'#DCDCDC','grid.linewidth':0.5,'grid.linestyle':'-',
 'axes.edgecolor':'#4D4D4D','axes.linewidth':0.7,
 'xtick.color':'#333333','ytick.color':'#333333',
 'xtick.major.width':0.6,'ytick.major.width':0.6})

O = pd.read_csv('res_agg_v2.csv').rename(columns={'core_v2':'core','naive_pi_v2':'bu_npi'})
HS = [1,3,6,12]
mase = lambda d,c: float(np.mean(np.abs(d[c]-d.act)/d.sc))
W_IN = 6.8
REF  = '#6E6E6E'

rng = np.random.default_rng(11); NB = 4000
def boot(d, col, h):
    g = d.groupby('t').apply(lambda x: pd.Series(
        {'s':np.sum(np.abs(x[col]-x.act)/x.sc), 'n':len(x)}))
    s, n = g.s.values, g.n.values; N = len(s); base = s.sum()/n.sum()
    L = max(1, min(h, N//2)); nb = int(np.ceil(N/L))
    st = rng.integers(0, N-L+1, size=(NB, nb))
    idx = (st[:,:,None] + np.arange(L)[None,None,:]).reshape(NB,-1)[:,:N]
    return base, *np.percentile(s[idx].sum(1)/n[idx].sum(1), [2.5, 97.5])

SER = [('naive',  'Naive',                             '#7A8894', ':',           'o', 'white',   3.6, 1.0),
       ('ens_eq', 'Equal-weight ensemble',             '#55606A', '--',          's', 'white',   3.4, 1.0),
       ('bu_npi', 'Contract level \u00d7 \u03c0',       '#C25E00', '-.',          'v', '#C25E00', 3.6, 1.1),
       ('ksia',   'Proposed method + reconciliation',  '#5E35B1', (0,(5,1.5)),   '^', 'white',   3.8, 1.1),
       ('core',   'Proposed method (recommended)',     '#00897B', '-',           'o', '#00897B', 4.2, 1.8)]

fig, axes = plt.subplots(1, 2, figsize=(W_IN, 2.95))
for ax, (sc, lbl, pl) in zip(axes, [('__TOTAL__','Company aggregate (6 cities)','a'),
                                    ('city','City level','b')]):
    d0 = O[O.unit=='__TOTAL__'] if sc=='__TOTAL__' else O[O.unit!='__TOTAL__']
    for k, (col, nm, gc, ls, mk, mfc, ms, lw) in enumerate(SER):
        xs = [i+(k-2)*0.135 for i in range(4)]; bs=[]; lo=[]; hi=[]
        for h in HS:
            d = d0[(d0.h==h) & d0[col].notna()]
            b, l, u = boot(d, col, h); bs.append(b); lo.append(b-l); hi.append(u-b)
        ax.errorbar(xs, bs, yerr=[lo,hi], color=gc, linestyle=ls, marker=mk, ms=ms,
                    markerfacecolor=mfc, markeredgecolor=gc, markeredgewidth=0.9,
                    lw=lw, capsize=2.0, elinewidth=0.7, capthick=0.7, label=nm, zorder=3)
    ax.axhline(1, color=REF, lw=0.7, ls=(0,(1.5,2)), zorder=1)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'h = {h}' for h in HS], fontsize=7.4)
    ax.tick_params(labelsize=7.4, length=2.5)
    ax.set_title(lbl, fontsize=8.2, pad=9)
    ax.grid(axis='x', visible=False)
    ax.text(-0.055, 1.135, pl, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='top', ha='right')
axes[0].set_ylabel('MASE', fontsize=8)
axes[0].legend(fontsize=6.6, frameon=False, loc='upper left', handlelength=2.9,
               labelspacing=0.36, borderpad=0.2)
plt.tight_layout()
for ext in ('png','eps','pdf'):
    plt.savefig(f'figure_accuracy.{ext}', bbox_inches='tight', facecolor='white')
plt.close()

T = O[O.unit=='__TOTAL__']
STEPS = [('naive',  'naive',          'Naive on the aggregate',                 '#A2ADB5'),
         ('bu_np',  '+contract',      '+ contract-level disaggregation',        '#6B7780'),
         ('bu_npi', '+\u03c0',        '+ survival weighting \u03c0',            '#C25E00'),
         ('core',   '+L1\u2013L3',    '+ segmentation and combination',         '#00897B')]

fig, axes = plt.subplots(1, 4, figsize=(W_IN, 3.05)); fig.subplots_adjust(wspace=0.42)
for ax, h, pl in zip(axes, HS, 'abcd'):
    d = T[T.h==h]; v = [mase(d, c) for c,_,_,_ in STEPS]
    ax.bar(range(4), v, color=[f for _,_,_,f in STEPS], edgecolor='#2B2B2B',
           linewidth=0.6, width=0.60, zorder=3)
    for i, x in enumerate(v):
        ax.text(i, x+max(v)*0.04, f'{x:.2f}', ha='center', fontsize=6.4,
                color='#333333', zorder=4)
    ax.set_xticks(range(4)); ax.set_xticklabels([s for _,s,_,_ in STEPS], fontsize=6.3)
    ax.tick_params(labelsize=6.6, length=2.5)
    ax.set_title('h = %d month%s' % (h, '' if h==1 else 's'), fontsize=8.2, pad=9)
    ax.set_ylim(0, max(v)*1.26)
    ax.axhline(1, color=REF, lw=0.7, ls=(0,(1.5,2)), zorder=1)
    ax.grid(axis='x', visible=False)
    ax.text(-0.10, 1.15, pl, transform=ax.transAxes, fontsize=10,
            fontweight='bold', va='top', ha='right')
axes[0].set_ylabel('MASE', fontsize=8)
fig.legend(handles=[plt.Rectangle((0,0),1,1, facecolor=f, edgecolor='#2B2B2B', linewidth=0.6)
                    for _,_,_,f in STEPS],
           labels=[l for _,_,l,_ in STEPS], loc='lower center', ncol=4, frameon=False,
           fontsize=6.9, bbox_to_anchor=(0.5,-0.085), handlelength=1.5, columnspacing=1.6)
plt.tight_layout(w_pad=1.4)
for ext in ('png','eps','pdf'):
    plt.savefig(f'figure_decomposition.{ext}', bbox_inches='tight', facecolor='white')
plt.close()
print('figure_accuracy, figure_decomposition rewritten in colour at print width')
