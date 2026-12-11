"""Report 1 (comp1), chapters 6 and 7.  Input: data/comp1_long.csv.gz.  Output: data/ch67_comp1.json, render/figs/c1_fig6_1.png,
render/figs/c1_fig7_1.png.  Response = episode mean (400 questions); 48 episodes = 4 validation sets x 12.

Chapter 6 (single factor): the pair-fusion model set with R + M added: m33 (v9ft), m35 (v9ht), m36 (v9it), m39 (v9kt).
  The four sets differ only in the per-move tuned models: m35 = m33 + head E, m39 = m35 + heads F/G, m36 = m33 + two
  'layg2' models (runs/listfuse_20261115_v1/m*/SPEC.json).
  A8  one-way fixed-effects ANOVA on the 4 x 48 episode means (completely randomized model).
  A9  model adequacy: normality (Shapiro-Wilk, normal probability plot), equal variances (Levene), independence (residuals of
      the four sets within an episode); the same model on single-question scores.
  A10 multiple comparisons with the error of the episode-blocked model: Tukey among the four sets, Dunnett of the other 13
      recipes against the final recipe v9qt, and three orthogonal contrasts.
  A11 Kruskal-Wallis (completely randomized) and Friedman (ranks within episodes).
Chapter 7 (blocks): all 14 recipes x 48 episodes.
  A12 RCBD ANOVA; episodes as random blocks: variance components by the ANOVA method and by REML.
  A13 recipe x validation-set interaction (episodes nested in sets); component gains on the 36 development episodes
      against the 12 episodes of mirror3 (never used for a choice).
  A14 relative efficiency of the RCBD against a completely randomized design.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, integrate
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
D = pd.read_csv(ROOT / 'data/comp1_long.csv.gz')
RECIPES = ['pair_m39_only', 'v9ft', 'v9ht', 'v9it', 'v9kt', 'v9lt', 'v9mt', 'v9ot', 'v9pt', 'v9qt', 'v9qt_m40',
           'v9qt_noMaxSim', 'v9qt_noRematch', 'v9s']
SETS = ['old_v3', 'mirror1', 'mirror2', 'mirror3']
E = D.groupby('episode')[RECIPES].mean()
E['set'] = [k.split('|')[0] for k in E.index]
OUT = {}


def anova_table(fit):
    t = anova_lm(fit)
    return {k: dict(df=float(r.df), ss=float(r.sum_sq), ms=float(r.mean_sq), F=None if np.isnan(r.F) else float(r.F),
                    p=None if np.isnan(r['PR(>F)']) else float(r['PR(>F)'])) for k, r in t.iterrows()}


# ===================================================================== chapter 6
C4 = {'v9ft': 'm33', 'v9ht': 'm35', 'v9it': 'm36', 'v9kt': 'm39'}
L = E[list(C4)].rename(columns=C4).reset_index().melt(id_vars='episode', var_name='trt', value_name='y')
a, b = 4, 48
crd = smf.ols('y ~ C(trt)', L).fit()
rcb = smf.ols('y ~ C(trt) + C(episode)', L).fit()
res = crd.resid.to_numpy()
W = L.assign(r=res).pivot(index='episode', columns='trt', values='r')
cors = [np.corrcoef(W[x], W[y])[0, 1] for i, x in enumerate(W) for y in list(W)[i + 1:]]
# the same one-way model on single questions
Q = D[list(C4)].rename(columns=C4).melt(var_name='trt', value_name='y')
qfit = smf.ols('y ~ C(trt)', Q).fit(); qres = qfit.resid.to_numpy()
ch6 = dict(means={k: float(v) for k, v in L.groupby('trt').y.mean().items()}, crd=anova_table(crd), rcbd=anova_table(rcb),
           shapiro_episode=float(stats.shapiro(res).pvalue), levene_episode=float(stats.levene(*[g.y for _, g in L.groupby('trt')], center='median').pvalue),
           resid_corr_mean=float(np.mean(cors)), resid_corr_min=float(np.min(cors)),
           question_crd=anova_table(qfit), question_values=int(len(np.unique(np.round(Q.y, 9)))),
           question_skew=float(stats.skew(qres)), question_kurt=float(stats.kurtosis(qres)),
           question_levene=float(stats.levene(*[g.y for _, g in Q.groupby('trt')], center='median').pvalue))
# --- Tukey with the blocked error
mse, fe = float(rcb.mse_resid), float(rcb.df_resid)
qcrit = float(stats.studentized_range.ppf(0.95, a, fe)); T = qcrit * np.sqrt(mse / b)
mu = ch6['means']; order = ['m33', 'm35', 'm36', 'm39']
ch6['tukey'] = dict(mse=mse, df=fe, q=qcrit, T=float(T), pairs=[
    dict(a=x, b=y, diff=mu[y] - mu[x], sig=bool(abs(mu[y] - mu[x]) > T),
         p=float(stats.studentized_range.sf(abs(mu[y] - mu[x]) / np.sqrt(mse / b), a, fe)))
    for i, x in enumerate(order) for y in order[i + 1:]])
# --- orthogonal contrasts (order m33, m35, m36, m39)
CON = {'layg2': [-1, 0, 1, 0], 'headsFG': [0, -1, 0, 1], 'headE': [-1, 1, -1, 1]}
ch6['contrasts'] = {}
for k, c in CON.items():
    est = sum(ci * mu[t] for ci, t in zip(c, order)); ss = est ** 2 / (sum(ci ** 2 for ci in c) / b)
    F = ss / mse; ch6['contrasts'][k] = dict(c=c, estimate=float(est), ss=float(ss), F=float(F), p=float(stats.f.sf(F, 1, fe)))
ch6['ss_trt_rcbd'] = float(ch6['rcbd']['C(trt)']['ss'])
# --- Dunnett: 13 recipes against v9qt, error of the 14-recipe RCBD
L14 = E[RECIPES].reset_index().melt(id_vars='episode', var_name='recipe', value_name='y')
rcb14 = smf.ols('y ~ C(recipe) + C(episode)', L14).fit(); mse14, f14 = float(rcb14.mse_resid), float(rcb14.df_resid)
k = len(RECIPES) - 1; rho = 0.5


def dunnett_p_exceed(d):
    """P(max_i |T_i| > d) for k equicorrelated (rho 0.5) t statistics with f14 df (exact double integral)."""
    def inner(s):
        g = lambda w: stats.norm.pdf(w) * (stats.norm.cdf((d * s - np.sqrt(rho) * w) / np.sqrt(1 - rho))
                                            - stats.norm.cdf((-d * s - np.sqrt(rho) * w) / np.sqrt(1 - rho))) ** k
        return integrate.quad(g, -8, 8)[0]
    dens = lambda s: np.sqrt(f14) * stats.chi.pdf(s * np.sqrt(f14), f14)          # density of S = sqrt(chi2_f / f)
    lo, hi = max(0.0, 1 - 8 / np.sqrt(2 * f14)), 1 + 8 / np.sqrt(2 * f14)
    return 1 - integrate.quad(lambda s: dens(s) * inner(s), lo, hi)[0]


dcrit = float(__import__('scipy.optimize', fromlist=['brentq']).brentq(lambda d: dunnett_p_exceed(d) - 0.05, 2.0, 4.0))
se_d = np.sqrt(2 * mse14 / b); m14 = L14.groupby('recipe').y.mean()
ch6['dunnett'] = dict(mse=mse14, df=f14, d=dcrit, se=float(se_d), rows=[
    dict(recipe=r, diff=float(m14[r] - m14['v9qt']), t=float((m14[r] - m14['v9qt']) / se_d),
         p_adj=float(dunnett_p_exceed(abs(m14[r] - m14['v9qt']) / se_d)), sig=bool(abs(m14[r] - m14['v9qt']) / se_d > dcrit))
    for r in RECIPES if r != 'v9qt'])
# --- nonparametric
ch6['kruskal'] = dict(zip(('H', 'p'), map(float, stats.kruskal(*[g.y for _, g in L.groupby('trt')]))))
ch6['friedman'] = dict(zip(('chi2', 'p'), map(float, stats.friedmanchisquare(*[W0 for W0 in E[list(C4)].T.to_numpy()]))))
rk = L.assign(r=L.y.rank()); ch6['rank_crd'] = anova_table(smf.ols('r ~ C(trt)', rk).fit())
rw = L.assign(r=L.groupby('episode').y.rank()); ch6['rank_rcbd'] = anova_table(smf.ols('r ~ C(trt) + C(episode)', rw).fit())
OUT['ch6'] = ch6

# ===================================================================== chapter 7
ch7 = {}
ch7['rcbd14'] = anova_table(rcb14)
ms_b, ms_e = ch7['rcbd14']['C(episode)']['ms'], ch7['rcbd14']['Residual']['ms']; a14 = len(RECIPES)
ch7['vc_anova'] = dict(block=float((ms_b - ms_e) / a14), error=float(ms_e))
mm = smf.mixedlm('y ~ C(recipe)', L14, groups=L14['episode']).fit(reml=True)
ch7['vc_reml'] = dict(block=float(mm.cov_re.iloc[0, 0]), error=float(mm.scale))
ch7['vc_share_block'] = ch7['vc_reml']['block'] / (ch7['vc_reml']['block'] + ch7['vc_reml']['error'])
# sets as a factor among the blocks (episodes nested in sets), for the final recipe and overall
ch7['blocks_by_set'] = anova_table(smf.ols('y ~ C(set)', E.reset_index()[['episode', 'set', 'v9qt']].rename(columns={'v9qt': 'y'})).fit())
# recipe x set interaction, episodes nested in sets.  Balanced data: sums of squares by hand (statsmodels' sequential
# table mis-assigns them in this rank-deficient nested model; 12-01 review found F 2.47 there against 2.30 here).
L14['set'] = L14.episode.str.split('|').str[0]


def interaction_test(groups):
    """recipe x group interaction with episodes nested in groups; groups maps episode -> group label."""
    g = L14.episode.map(groups); cell = L14.groupby([L14.recipe, g]).y.mean(); rm = L14.groupby('recipe').y.mean()
    gm = L14.groupby(g).y.mean(); em = L14.groupby('episode').y.mean(); grand = L14.y.mean()
    ne = L14.groupby(g).episode.nunique(); G_ = list(gm.index)
    ss_i = sum(ne[k] * (cell[(r, k)] - rm[r] - gm[k] + grand) ** 2 for r in RECIPES for k in G_)
    res = L14.y - cell.loc[list(zip(L14.recipe, g))].to_numpy() - L14.episode.map(em) + g.map(gm)
    ss_e = float((res ** 2).sum()); df_i = (a14 - 1) * (len(G_) - 1); df_e = (a14 - 1) * (b - len(G_))
    F = (ss_i / df_i) / (ss_e / df_e)
    return dict(df=df_i, ss=float(ss_i), F=float(F), p=float(stats.f.sf(F, df_i, df_e)), df_error=df_e, ss_error=ss_e)


eps = E.reset_index()[['episode', 'set']].set_index('episode').set
ch7['interaction'] = dict(by_set=interaction_test(eps.to_dict()),
                          first_vs_rest=interaction_test({e: s == 'old_v3' for e, s in eps.items()}),
                          dev_vs_m3=interaction_test({e: s == 'mirror3' for e, s in eps.items()}))
# component gains: 36 development episodes against mirror3
PAIRS = [('v9qt', 'v9qt_noMaxSim', 'MaxSim'), ('v9qt', 'v9qt_noRematch', '再戰'), ('v9mt', 'v9kt', '樞紐度'),
         ('v9qt', 'v9mt', '對手社群'), ('v9ht', 'v9ft', '逐手模型 E'), ('v9kt', 'v9ht', '逐手模型 F、G'),
         ('v9ot', 'v9mt', '兩個外部帳號模型'), ('v9s', 'v9qt', '判別式重排序')]
dev = E[E.set != 'mirror3']; m3 = E[E.set == 'mirror3']
rows = []
for x, y, lab in PAIRS:
    gd, g3 = dev[x] - dev[y], m3[x] - m3[y]
    rows.append(dict(what=lab, x=x, y=y, dev=float(gd.mean()), dev_se=float(gd.std(ddof=1) / np.sqrt(len(gd))),
                     m3=float(g3.mean()), m3_se=float(g3.std(ddof=1) / np.sqrt(len(g3))),
                     by_set={s: float((E[E.set == s][x] - E[E.set == s][y]).mean()) for s in SETS}))
ch7['gains'] = rows
gd = np.array([r['dev'] for r in rows]); g3 = np.array([r['m3'] for r in rows])
slope = np.polyfit(gd, g3, 1)[0]
ch7['gain_summary'] = dict(mean_dev=float(gd.mean()), mean_m3=float(g3.mean()), shrink=float(g3.sum() / gd.sum()), slope=float(slope),
                           n_smaller=int((g3 < gd).sum()), n=len(rows))
# pick the best of the candidates on old_v3, look at it on mirror3
cand = ['v9ft', 'v9ht', 'v9it', 'v9kt', 'v9lt', 'v9mt', 'v9ot', 'v9pt', 'v9qt', 'v9s']
s1 = E[E.set == 'old_v3'][cand].mean(); s4 = E[E.set == 'mirror3'][cand].mean()
best = s1.idxmax()
ch7['pick_old_v3'] = dict(best=best, lead_old=float(s1[best] - s1.drop(best).mean()), lead_m3=float(s4[best] - s4.drop(best).mean()),
                          rank_m3=int((s4 > s4[best]).sum() + 1), spearman=float(stats.spearmanr(s1, s4).statistic))
# relative efficiency (RCBD vs CRD), with the df correction
for name, fit, aa in (('rcbd14', rcb14, a14), ('rcbd4', rcb, a)):
    t = anova_lm(fit); msb = float(t.loc['C(episode)', 'mean_sq']); mse_ = float(t.loc['Residual', 'mean_sq'])
    re_ = ((b - 1) * msb + b * (aa - 1) * mse_) / ((aa * b - 1) * mse_)
    f1, f2 = (aa - 1) * (b - 1), aa * (b - 1)
    corr = ((f1 + 1) * (f2 + 3)) / ((f1 + 3) * (f2 + 1))
    ch7[f're_{name}'] = dict(re=float(re_), corr=float(corr), re_adj=float(re_ * corr))
OUT['ch7'] = ch7
(ROOT / 'data/ch67_comp1.json').write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding='utf-8')

# ===================================================================== figures
from report_fig_style import BLUE, GREY, ORANGE, AQUA, INK_2, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()
COL = {'m33': GREY, 'm35': AQUA, 'm36': ORANGE, 'm39': BLUE}
fig, (ax1, ax2) = new_figure(6.6, ncols=2)
z = np.sort(res / res.std(ddof=1)); pp = stats.norm.ppf((np.arange(1, len(z) + 1) - 0.5) / len(z))
ax1.plot(pp, z, 'o', ms=2.6, color=BLUE, label='情節平均')
zq = np.sort(qres / qres.std(ddof=1)); idx = np.linspace(0, len(zq) - 1, 400).astype(int)
ax1.plot(stats.norm.ppf((idx + 0.5) / len(zq)), zq[idx], '-', lw=1.1, color=ORANGE, label='單題得分')
ax1.plot([-3, 3], [-3, 3], color=GREY, lw=0.8); ax1.set_xlim(-3.2, 3.2); ax1.set_ylim(-3.6, 3.2)
ax1.set_xlabel('常態分位數'); set_ylabel_cjk(ax1, '標準化殘差'); ax1.legend(loc='upper left', fontsize=8)
ax1.set_title('（a）常態機率圖', fontsize=9)
ordr = E[list(C4)].mean(1).sort_values().index; xs = np.arange(len(ordr))
for t in order:
    ax2.plot(xs, W.loc[ordr, t], '-', lw=0.9, color=COL[t], label=t)
ax2.axhline(0, color=GREY, lw=0.7); ax2.set_xlabel('驗證情節（依平均分數排序）'); set_ylabel_cjk(ax2, '殘差')
ax2.legend(loc='upper left', fontsize=7.5, ncol=2); ax2.set_title('（b）依情節（區集）排列的殘差', fontsize=9)
save_figure(fig, str(ROOT / 'render/figs/c1_fig6_1.png'))

fig, ax = new_figure(7.2)
ys = np.arange(len(rows))[::-1]
for k, (key, se_key, col, mk, lab, off, df_) in enumerate((('dev', 'dev_se', ORANGE, 'o', '前三組（36 個情節）', 0.14, 35),
                                                           ('m3', 'm3_se', BLUE, 's', '第四組（12 個情節）', -0.14, 11))):
    x = np.array([r[key] for r in rows]); e = stats.t.ppf(0.975, df_) * np.array([r[se_key] for r in rows])   # t intervals
    ax.errorbar(x, ys + off, xerr=e, fmt=mk, ms=4.5, color=col, ecolor=col, elinewidth=1.1, capsize=2.5, label=lab)
ax.axvline(0, color=GREY, lw=0.8)
ax.set_yticks(ys); ax.set_yticklabels([r['what'] for r in rows]); ax.set_xlabel('增益（加入該成分 − 不加入）')
ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
save_figure(fig, str(ROOT / 'render/figs/c1_fig7_1.png'))
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:6000])
