"""Supplementary analyses asked for by the 12-01 review of both reports (REVIEW_20261201_fable.md).  Writes
data/review_calc.json and the redrawn figures render/figs/c2_fig4_1.png (milestones, one scale, larger type).
Report 1 (comp1, episode means, 14 recipes x 48 episodes):
  unequal error variances of the 14-recipe RCBD (residual SD by recipe, Levene, Shapiro-Wilk); paired t of every recipe
  against the final recipe with Bonferroni adjustment, also on mirror3 alone; model adequacy of the two block models
  (Shapiro-Wilk, Tukey one-degree-of-freedom test for nonadditivity); share of episode variance explained by the question
  pool; detectable differences; paired-difference variance ratio single/multi-game questions; component gains of the
  six adopted components on the development sets against mirror3; t interval of the discriminative re-ranking on mirror3.
Report 2 (comp2, player means of 949 validation players):
  sign and Wilcoxon tests for the two paired comparisons of 5.1; ridge against free with players as the error; the 91
  final members against the final file; the five group-乙 settings (five-seed averages) as an RCBD on players, all ten
  pairs; residual shape and Friedman test of the six-member RCBD; confidence interval of a single G mean; design effect
  1 + (G - 1) rho; rank-balanced score of the final file and its player-clustered interval (figure 4.1 scale).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
OUT = {}
ZA, ZB = stats.norm.ppf(0.975), stats.norm.ppf(0.8)


def tukey_nonadd(W):
    """Tukey's one-degree-of-freedom test for nonadditivity; W = blocks x treatments."""
    y = W.to_numpy(); b, a = y.shape; g = y.mean(); ti = y.mean(0) - g; bj = y.mean(1) - g
    ssn = (np.sum(y * np.outer(bj, ti))) ** 2 / (np.sum(ti ** 2) * np.sum(bj ** 2))
    res = y - y.mean(0) - y.mean(1)[:, None] + g; sse = np.sum(res ** 2); dfe = (a - 1) * (b - 1) - 1
    F = ssn / ((sse - ssn) / dfe)
    return dict(F=float(F), p=float(stats.f.sf(F, 1, dfe)), df=[1, dfe])


# ===================================================================== report 1
D = pd.read_csv(ROOT / 'data/comp1_long.csv.gz')
R = ['pair_m39_only', 'v9ft', 'v9ht', 'v9it', 'v9kt', 'v9lt', 'v9mt', 'v9ot', 'v9pt', 'v9qt', 'v9qt_m40', 'v9qt_noMaxSim',
     'v9qt_noRematch', 'v9s']
E = D.groupby('episode')[R].mean(); sets = pd.Series([k.split('|')[0] for k in E.index], index=E.index)
pools = D.groupby('episode').pool.first()
J67 = json.loads((ROOT / 'data/ch67_comp1.json').read_text(encoding='utf-8'))
dun = {r['recipe']: r for r in J67['ch6']['dunnett']['rows']}
r1 = {}
L = E[R].reset_index().melt(id_vars='episode', var_name='recipe', value_name='y')
fit = smf.ols('y ~ C(recipe) + C(episode)', L).fit(); L['res'] = fit.resid.to_numpy()
sd = L.groupby('recipe').res.std()
r1['hetero'] = dict(sd_min=float(sd.min()), sd_min_recipe=sd.idxmin(), sd_max=float(sd.max()), sd_max_recipe=sd.idxmax(),
                    levene=float(stats.levene(*[g.res for _, g in L.groupby('recipe')], center='median').pvalue),
                    shapiro=float(stats.shapiro(L.res).pvalue))
rows = []
for r in R:
    if r == 'v9qt': continue
    d = E[r] - E['v9qt']; t = stats.ttest_1samp(d, 0); d4 = d[sets == 'mirror3']; t4 = stats.ttest_1samp(d4, 0)
    rows.append(dict(recipe=r, diff=float(d.mean()), sd=float(d.std(ddof=1)), t=float(t.statistic), p=float(t.pvalue),
                     p_bonf=float(min(1.0, 13 * t.pvalue)), p_dunnett=float(dun[r]['p_adj']), diff4=float(d4.mean()),
                     t4=float(t4.statistic), p4=float(t4.pvalue)))
r1['paired'] = rows
r1['n_sig_bonf_lower'] = int(sum(1 for x in rows if x['p_bonf'] < 0.05 and x['diff'] < 0))
r1['n_sig_dunnett_lower'] = int(sum(1 for x in rows if x['p_dunnett'] < 0.05 and x['diff'] < 0))
# block-model adequacy
C4 = {'v9ft': 'm33', 'v9ht': 'm35', 'v9it': 'm36', 'v9kt': 'm39'}
L4 = E[list(C4)].rename(columns=C4).reset_index().melt(id_vars='episode', var_name='trt', value_name='y')
f4 = smf.ols('y ~ C(trt) + C(episode)', L4).fit(); L4['res'] = f4.resid.to_numpy(); s4 = L4.groupby('trt').res.std()
r1['block4'] = dict(shapiro=float(stats.shapiro(L4.res).pvalue), sd_min=float(s4.min()), sd_max=float(s4.max()),
                    levene=float(stats.levene(*[g.res for _, g in L4.groupby('trt')], center='median').pvalue),
                    nonadd=tukey_nonadd(E[list(C4)]))
r1['block14_nonadd'] = tukey_nonadd(E[R])
# question pools as part of the episode effect (final recipe)
fe = pd.DataFrame({'y': E['v9qt'], 'pool': pools})
a = anova_lm(smf.ols('y ~ C(pool)', fe).fit())
r1['pool'] = dict(r2=float(a.loc['C(pool)', 'sum_sq'] / a.sum_sq.sum()), p=float(a.loc['C(pool)', 'PR(>F)']),
                  mean=fe.groupby('pool').y.mean().to_dict(), candidates=1200, appearances=float(len(D) / 1200))
# detectable differences (power 0.8) from the rematch paired differences of episode means
sdd = float((E['v9qt'] - E['v9qt_noRematch']).std(ddof=1))
r1['detect'] = {str(n): float((ZA + ZB) * sdd / np.sqrt(n)) for n in (48, 36, 12)}
# paired-difference variance of single- against multi-game questions (episode means, centred within gallery size)
gal = D.groupby('episode').gallery.first()


def ratio(a_, b_):
    out = {}
    for lab, m in (('single', D.q == 1), ('multi', D.q >= 2)):
        dd = (D[m][a_] - D[m][b_]).groupby(D[m].episode).mean()
        out[lab] = dd - dd.groupby(gal).transform('mean')
    v1, v2 = out['single'].var(ddof=2), out['multi'].var(ddof=2)
    return dict(var_single=float(v1), var_multi=float(v2), ratio=None if v2 == 0 else float(v1 / v2))


r1['single_multi'] = {'再戰': ratio('v9qt', 'v9qt_noRematch'), 'MaxSim': ratio('v9qt', 'v9qt_noMaxSim'),
                      '四項附加證據': ratio('v9qt', 'pair_m39_only'), '對手社群': ratio('v9qt', 'v9mt')}
# gains of the six adopted components, development sets against mirror3
G = {g['what']: g for g in J67['ch7']['gains']}
six = ['MaxSim', '再戰', '樞紐度', '對手社群', '逐手模型 E', '逐手模型 F、G']
dev6, m36 = np.mean([G[k]['dev'] for k in six]), np.mean([G[k]['m3'] for k in six])
g8d, g8m = [g['dev'] for g in J67['ch7']['gains']], [g['m3'] for g in J67['ch7']['gains']]
r1['gains'] = dict(dev6=float(dev6), m36=float(m36), ratio6=float(m36 / dev6),
                   paired_8=dict(zip(('t', 'p'), map(float, stats.ttest_rel(g8d, g8m)))))
rr = G['判別式重排序']; h = stats.t.ppf(0.975, 11) * rr['m3_se']
r1['rerank_m3'] = dict(diff=float(rr['m3']), ci=[float(rr['m3'] - h), float(rr['m3'] + h)])
r1['hub_by_set'] = G['樞紐度']['by_set']
OUT['r1'] = r1

# ===================================================================== report 2
z = np.load(ROOT / 'data/comp2_scores.npz', allow_pickle=True); M = pd.read_csv(ROOT / 'data/comp2_members.csv', keep_default_na=False)
S = z['score'].astype(float); Gq = z['G']; yq = z['y']
up, inv = np.unique(z['player_id'], return_inverse=True); cnt = np.bincount(inv); NPL = len(up)
IDX = {f'{r.folder}/{r.part}': i for i, r in enumerate(M.itertuples())}
pm = lambda s: np.bincount(inv, weights=s, minlength=NPL) / cnt
r2 = {}
# 5.1 nonparametric checks
np_rows = {}
for lab, a_, b_ in (('ensemble', 'final/final', 'v10i_prior/p10'), ('gate', 'v10p_ft/qbg', 'v10p_ft/qb')):
    d = pm(S[IDX[a_]]) - pm(S[IDX[b_]]); nz = d[d != 0]
    np_rows[lab] = dict(zero_share=float(np.mean(d == 0)), sign_p=float(stats.binomtest(int((nz > 0).sum()), len(nz)).pvalue),
                        wilcoxon_p=float(stats.wilcoxon(nz).pvalue), n_nonzero=int(len(nz)))
r2['nonpar_51'] = np_rows
# 5.3 ridge against free with players as the error (group 甲: tokens b, h x gate x 3 seeds)
fr, rg = [], []
for r in M.itertuples():
    if r.folder == 'v10p_ft' and r.token in ('b', 'h') and str(r.count) == '0':
        (rg if str(r.ridge) == '1' else fr).append(IDX[f'{r.folder}/{r.part}'])
d = pm(S[rg].mean(0)) - pm(S[fr].mean(0)); t = stats.ttest_1samp(d, 0)
r2['ridge_players'] = dict(n_ridge=len(rg), n_free=len(fr), diff=float(d.mean()), t=float(t.statistic), p=float(t.pvalue))
# the 91 final members against the final file
fin = M.in_final.astype(int).to_numpy() == 1; sc = S.mean(1); f_ = sc[IDX['final/final']]
d = pm(S[IDX['final/final']]) - pm(S[fin].mean(0)); t = stats.ttest_1samp(d, 0)
r2['members'] = dict(n=int(fin.sum()), mean=float(sc[fin].mean()), sd=float(sc[fin].std(ddof=1)), min=float(sc[fin].min()),
                     max=float(sc[fin].max()), above_final=int((sc[fin] > f_).sum()), final=float(f_),
                     final_minus_mean=float(d.mean()), t=float(t.statistic), p=float(t.pvalue))
# the five settings of group 乙 on players
SET = ['p8', 'p10', 'pt1', 'pf6a', 'pgate']
P5 = pd.DataFrame({s: pm(np.mean([S[IDX[f'v10m_hedge/{s}_rg_s{k}']] for k in range(5)], 0)) for s in SET})
L5 = P5.assign(player=np.arange(NPL)).melt(id_vars='player', var_name='trt', value_name='y')
a5 = anova_lm(smf.ols('y ~ C(trt) + C(player)', L5).fit())
pairs = []
for i, x in enumerate(SET):
    for y_ in SET[i + 1:]:
        dd = P5[y_] - P5[x]; tt = stats.ttest_1samp(dd, 0)
        pairs.append(dict(a=x, b=y_, diff=float(dd.mean()), se=float(dd.std(ddof=1) / np.sqrt(NPL)), t=float(tt.statistic), p=float(tt.pvalue)))
J2 = json.loads((ROOT / 'data/ch67_comp2.json').read_text(encoding='utf-8'))
r2['settings_players'] = dict(F=float(a5.loc['C(trt)', 'F']), p=float(a5.loc['C(trt)', 'PR(>F)']), df=[4, int(a5.loc['Residual', 'df'])],
                              friedman_p=float(stats.friedmanchisquare(*[P5[s] for s in SET]).pvalue), pairs=pairs,
                              seed_se_diff=float(np.sqrt(2 * J2['ch6']['random_seed']['anova_error'] / 5)))
# the six-member RCBD: residual shape and Friedman
REPS = ['v10i_prior/p10', 'v10m_hedge/p10_rg_s0', 'v10p_ft/qb', 'v10u_prof/qbc', 'v10x_rank1/C0_p10', 'final/final']
P6 = pd.DataFrame({k: pm(S[IDX[k]]) for k in REPS})
res = (P6.to_numpy() - P6.to_numpy().mean(1, keepdims=True) - P6.to_numpy().mean(0) + P6.to_numpy().mean()).ravel()
r2['rcbd6'] = dict(kurtosis=float(stats.kurtosis(res)), near_zero=float(np.mean(np.abs(res) < 0.005)),
                   friedman=dict(zip(('chi2', 'p'), map(float, stats.friedmanchisquare(*[P6[k] for k in REPS])))))
# a single G mean (player variance included), design effect
sf = S[IDX['final/final']]
Gm = {g: np.bincount(inv[Gq == g], weights=sf[Gq == g], minlength=NPL) / np.bincount(inv[Gq == g], minlength=NPL) for g in (5, 10, 15, 20)}
r2['G_mean_ci_half'] = {str(g): float(1.96 * v.std(ddof=1) / np.sqrt(NPL)) for g, v in Gm.items()}
rho = J2['ch6']['players_random']['icc']
r2['design_effect'] = {str(g): float(1 + (g - 1) * rho) for g in (5, 10, 15, 20)}
# 4.3(3): expected against actual Private, in units of the 400-question SD
J5 = json.loads((ROOT / 'data/ch5_comp2.json').read_text(encoding='utf-8'))
r2['private_gap'] = dict(gap=0.8149 - 0.7898, sd400=float(J5['B5']['se_public_score']), ratio=float((0.8149 - 0.7898) / J5['B5']['se_public_score']))


# rank-balanced score (mean over the 10 ranks within each G, then over G) and its player-clustered interval
def rank_balanced(s):
    w = np.zeros_like(s)
    for g in (5, 10, 15, 20):
        for k in range(10):
            m = (Gq == g) & (yq == k); w[m] = 1.0 / (40 * m.sum())
    est = float(np.sum(w * s))
    cellmean = np.zeros_like(s)
    for g in (5, 10, 15, 20):
        for k in range(10):
            m = (Gq == g) & (yq == k); cellmean[m] = s[m].mean()
    u = np.bincount(inv, weights=w * (s - cellmean), minlength=NPL)
    se = float(np.sqrt(NPL / (NPL - 1) * np.sum(u ** 2)))
    return est, se


rb, se_rb = rank_balanced(sf); rb64, _ = rank_balanced(S[IDX['d64/d64']])
r2['rank_balanced'] = dict(final=rb, final_se=se_rb, ci=[rb - 1.96 * se_rb, rb + 1.96 * se_rb], d64=rb64, final_plain=float(sf.mean()))
OUT['r2'] = r2
(ROOT / 'data/review_calc.json').write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding='utf-8')

# ===================================================================== figure 4.1 of report 2: one scale, larger type
from report_fig_style import BLUE, GREY, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()
steps = [('前一代\n系統', rb64), ('加入\nHuman SL\n似然模型', 0.7215), ('HT 序列\n模型與\n指紋證據', 0.7371), ('加入對手\n身分證據', 0.7644),
         ('學生網路\n集成', 0.7709), ('主幹特徵\n網路', 0.7780), ('加入第二\n辨識器', 0.7899), ('最終\n提交檔', rb)]
fig, ax = new_figure(6.4)
x = np.arange(len(steps)); v = [s[1] for s in steps]
ax.bar(x, v, width=0.62, color=[GREY] * (len(steps) - 1) + [BLUE])
ax.errorbar([x[-1]], [rb], yerr=[[rb - r2['rank_balanced']['ci'][0]], [r2['rank_balanced']['ci'][1] - rb]], fmt='none', ecolor='#333333', capsize=4, lw=1)
for xi, vi in zip(x, v):
    ax.text(xi, vi + 0.003 + (0.016 if xi == x[-1] else 0), f'{vi:.4f}', ha='center', va='bottom', fontsize=9.5)
ax.set_xticks(x); ax.set_xticklabels([s[0] for s in steps], fontsize=9.5); ax.set_ylim(0.67, 0.83)
set_ylabel_cjk(ax, '分數'); ax.tick_params(axis='y', labelsize=9.5)
save_figure(fig, str(ROOT / 'render/figs/c2_fig4_1.png'))
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:9000])
