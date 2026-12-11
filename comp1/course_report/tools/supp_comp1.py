"""Report 1 (comp1), 12-08 full review (REVIEW_20261208_fable_full.md): supplementary numbers for chapters 3, 5 and 7.
Input: data/comp1_long.csv.gz.  Output: data/supp_comp1.json.
  A1  selection bias: the lead of v9s over the other 9 candidates of 7.2 in each validation set, and its rank.
  A5  Public 400-question power without the cluster inflation (the Public targets do not repeat).
  B1  why episodes differ: per-question SD, the SD an episode mean of 400 independent questions would have, the observed
      episode SD (all / within a pool), and the share of questions on which two recipes score exactly the same.
  B2  the Private / Public gap: with list-wise fusion only and with the final recipe, multi-game questions and by size.
  B3  gallery size: single-game score by gallery size, raw and at equal same-colour counts (weighted by the count's size).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
D = pd.read_csv(ROOT / 'data/comp1_long.csv.gz')
SETS = ['old_v3', 'mirror1', 'mirror2', 'mirror3']
OUT = {}
eset = D.groupby('episode').set.first(); pool = D.groupby('episode').pool.first(); gal = D.groupby('episode').gallery.first()

# A1 (same 10 candidates as tools/ch67_comp1.py)
cand = ['v9ft', 'v9ht', 'v9it', 'v9kt', 'v9lt', 'v9mt', 'v9ot', 'v9pt', 'v9qt', 'v9s']
E = D.groupby('episode')[cand].mean()
a1 = {}
for s in SETS:
    m = E[eset == s].mean()
    a1[s] = dict(best=m.idxmax(), lead_v9s=float(m['v9s'] - m.drop('v9s').mean()), rank_v9s=int((m > m['v9s']).sum() + 1))
d = E.v9s - E.v9qt
a1['v9s_minus_final'] = dict(sets123=float(d[eset != 'mirror3'].mean()), set4=float(d[eset == 'mirror3'].mean()),
                            welch_p=float(stats.ttest_ind(d[eset != 'mirror3'], d[eset == 'mirror3'], equal_var=False).pvalue))
OUT['A1'] = a1

# A5
ZA = stats.norm.ppf(0.975); a5 = {}
for lab, b in (('rematch', 'v9qt_noRematch'), ('og', 'v9mt')):
    x = (D.v9qt - D[b]).to_numpy()
    se = float(np.sqrt(sum(100 * x[D.q.to_numpy() == q].var(ddof=1) for q in (1, 2, 3, 5)) / 400 ** 2))
    a5[lab] = dict(se_public400_plain=se, **{f'power_public_plain_{dd}': float(stats.norm.cdf(dd / se - ZA) + stats.norm.cdf(-dd / se - ZA))
                                             for dd in (0.002, 0.005)})
OUT['A5'] = a5

# B1
em = D.groupby('episode').v9qt.mean(); sdq = float(D.v9qt.std(ddof=1))
OUT['B1'] = dict(sd_question=sdq, sd_mean400=sdq / np.sqrt(400), sd_episode=float(em.std(ddof=1)),
                 sd_episode_within_pool={p: float(em[pool == p].std(ddof=1)) for p in sorted(pool.unique())},
                 same_score={b: float(np.isclose(D.v9qt, D[b]).mean()) for b in ('v9qt_noRematch', 'v9qt_noMaxSim', 'v9mt', 'pair_m39_only')})

# B2
b2 = {}
for rec in ('pair_m39_only', 'v9qt'):
    b2[rec] = {p: dict(single=float(v[v.q == 1][rec].mean()), multi=float(v[v.q > 1][rec].mean())) for p, v in D.groupby('pool')}
b2['v9qt_by_q'] = {int(q): {p: float(w.v9qt.mean()) for p, w in v.groupby('pool')} for q, v in D.groupby('q')}
e2 = D[D.q == 2].groupby('episode').v9qt.mean()
b2['q2_welch_p'] = float(stats.ttest_ind(e2[pool == 'private2'], e2[pool == 'public2'], equal_var=False).pvalue)
b2['n_candidates_per_pool'] = 600
OUT['B2'] = b2

# B3
S1 = D[D.q == 1]
t = S1.groupby(['same', 'gallery']).v9qt.agg(['mean', 'count']).unstack().dropna()
w = t['count'].sum(axis=1); adj = float(((t['mean'][7] - t['mean'][5]) * w).sum() / w.sum())
s1e = S1.groupby('episode').v9qt.mean()
OUT['B3'] = dict(single={int(g): float(S1[S1.gallery == g].v9qt.mean()) for g in (5, 7)},
                 multi={int(g): float(D[(D.q > 1) & (D.gallery == g)].v9qt.mean()) for g in (5, 7)},
                 episode_p=float(stats.ttest_ind(s1e[gal == 5], s1e[gal == 7]).pvalue),
                 same_mean={int(g): float(S1[S1.gallery == g].same.mean()) for g in (5, 7)},
                 diff_raw=float(S1[S1.gallery == 7].v9qt.mean() - S1[S1.gallery == 5].v9qt.mean()), diff_equal_same=adj)

(ROOT / 'data/supp_comp1.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding='utf-8')
print(json.dumps(OUT, ensure_ascii=False, indent=1))
