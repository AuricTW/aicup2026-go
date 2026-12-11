"""Report 2 (comp2), chapters 6 and 7.  Input: data/comp2_scores.npz + data/comp2_members.csv (tools/load_data.py); for 6.2 also
the competition's training-move table and recognised opponent pairs (read only).  Output: data/ch67_comp2.json,
render/figs/c2_fig6_1.png, render/figs/c2_fig7_1.png.
A member's validation score = mean of its 7,592 question scores (expected-score decoding, official score matrix).

Chapter 6 -- group 乙 (folder v10m_hedge): five recogniser settings p8, p10, pt1, pf6a, pgate x five dev-sampling seeds (ridge).
  B7  one-way fixed-effects ANOVA (seeds as replicates) and with seeds as blocks; relative efficiency of the seed blocks;
      Tukey among the five settings.
  B8  random effects: seed as a random block (ANOVA method, REML, F test of sigma_beta^2 = 0, chi-square interval for sigma^2);
      the competition's one-way random-effects ANOVA of players (probe20_anova1.py, 11-20): d = label of a recognised opponent
      minus the player's label, even games, recognition > 0.9, class means removed, players with >= 5 such games; unbalanced
      n0; F test and the interval for the intraclass correlation.
  B10 model adequacy of the one-way model (Shapiro-Wilk, Levene, normal plot); Kruskal-Wallis and Friedman (seed blocks).
Chapter 7 -- the 949 validation players as blocks (response = player mean of 8 questions).
  B11 RCBD of six representative members (p10, p10 ridge, qb, qbc, C0_p10, final); players as random blocks (ANOVA method and
      REML); relative efficiency; Dunnett of five members against the final file; previous system d64 against the final file;
      the largest setting gap of chapter 6 (pgate against pf6a, five-seed averages) on players.
  B12 question size G (5, 10, 15, 20) as the treatment within players (final file; mean of the 2 questions per G): RCBD,
      orthogonal polynomial contrasts, Friedman.
"""
import os
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, integrate, optimize
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
COMP2 = Path(os.environ.get('AICUP_COMP2_DIR', r'D:\side project\ai cup\Go Competition 2')) / 'runs' / 'kata_quality_20261114_v1' / 'vm_out'   # the competition 2 folder
z = np.load(ROOT / 'data/comp2_scores.npz', allow_pickle=True)
M = pd.read_csv(ROOT / 'data/comp2_members.csv', keep_default_na=False)
S = z['score'].astype(float); G = z['G']
up, inv = np.unique(z['player_id'], return_inverse=True); cnt = np.bincount(inv); NPL = len(up)
IDX = {f'{r.folder}/{r.part}': i for i, r in enumerate(M.itertuples())}
OUT = {}


def pm(s):
    return np.bincount(inv, weights=s, minlength=NPL) / cnt


def anova_table(fit):
    t = anova_lm(fit)
    return {k: dict(df=float(r.df), ss=float(r.sum_sq), ms=float(r.mean_sq), F=None if np.isnan(r.F) else float(r.F),
                    p=None if np.isnan(r['PR(>F)']) else float(r['PR(>F)'])) for k, r in t.iterrows()}


def rel_eff(msb, mse, a, b):
    return float(((b - 1) * msb + b * (a - 1) * mse) / ((a * b - 1) * mse))


def dunnett_p_exceed(d, k, f, rho=0.5):
    """P(max_i |T_i| > d) for k equicorrelated t statistics with f df (exact double integral)."""
    def inner(s):
        g = lambda w: stats.norm.pdf(w) * (stats.norm.cdf((d * s - np.sqrt(rho) * w) / np.sqrt(1 - rho))
                                            - stats.norm.cdf((-d * s - np.sqrt(rho) * w) / np.sqrt(1 - rho))) ** k
        return integrate.quad(g, -8, 8)[0]
    dens = lambda s: np.sqrt(f) * stats.chi.pdf(s * np.sqrt(f), f)
    lo, hi = max(0.0, 1 - 8 / np.sqrt(2 * f)), 1 + 8 / np.sqrt(2 * f)
    return 1 - integrate.quad(lambda s: dens(s) * inner(s), lo, hi)[0]


# ===================================================================== chapter 6 (group 乙)
SET = ['p8', 'p10', 'pt1', 'pf6a', 'pgate']; a6, b6 = 5, 5
L = pd.DataFrame([dict(trt=s, seed=k, y=float(S[IDX[f'v10m_hedge/{s}_rg_s{k}']].mean())) for s in SET for k in range(b6)])
crd = smf.ols('y ~ C(trt)', L).fit(); rcb = smf.ols('y ~ C(trt) + C(seed)', L).fit()
ch6 = dict(table={s: [float(v) for v in L[L.trt == s].sort_values('seed').y] for s in SET},
           means={s: float(L[L.trt == s].y.mean()) for s in SET}, sds={s: float(L[L.trt == s].y.std(ddof=1)) for s in SET},
           crd=anova_table(crd), rcbd=anova_table(rcb))
ch6['re_seed'] = rel_eff(ch6['rcbd']['C(seed)']['ms'], ch6['rcbd']['Residual']['ms'], a6, b6)
mse, fe = float(crd.mse_resid), float(crd.df_resid); mu = ch6['means']
q = float(stats.studentized_range.ppf(0.95, a6, fe)); T = q * np.sqrt(mse / b6)
ch6['tukey'] = dict(mse=mse, df=fe, q=q, T=float(T), pairs=[
    dict(a=x, b=y, diff=mu[y] - mu[x], sig=bool(abs(mu[y] - mu[x]) > T),
         p=float(stats.studentized_range.sf(abs(mu[y] - mu[x]) / np.sqrt(mse / b6), a6, fe)))
    for i, x in enumerate(SET) for y in SET[i + 1:]])
# B8: seed as a random block
ms_s, ms_e = ch6['rcbd']['C(seed)']['ms'], ch6['rcbd']['Residual']['ms']; ss_e, df_e = ch6['rcbd']['Residual']['ss'], ch6['rcbd']['Residual']['df']
mm = smf.mixedlm('y ~ C(trt)', L, groups=L['seed']).fit(reml=True)
ch6['random_seed'] = dict(anova_block=float((ms_s - ms_e) / a6), anova_error=float(ms_e), reml_block=float(mm.cov_re.iloc[0, 0]),
                          reml_error=float(mm.scale), F=ch6['rcbd']['C(seed)']['F'], p=ch6['rcbd']['C(seed)']['p'],
                          df=[ch6['rcbd']['C(seed)']['df'], df_e],
                          ci_error=[float(ss_e / stats.chi2.ppf(0.975, df_e)), float(ss_e / stats.chi2.ppf(0.025, df_e))],
                          sd_seed_member=float(np.sqrt(mse)), sd_setting_means=float(np.std(list(mu.values()), ddof=1)),
                          setting_component=float((ch6['crd']['C(trt)']['ms'] - mse) / b6))
# B8: the competition's random-effects ANOVA of players (recomputed from the competition files, read only)
zz = np.load(COMP2 / 'moves_all3.npz', allow_pickle=True)
yv = zz['y'].astype(int); hd = zz['hd'].astype(int); pid = zz['pid'].astype(np.int64); tr = zz['split'] != 2
NP = pid.max() + 1; lab = np.full(NP, -1); lab[pid[tr]] = yv[tr]
ps = np.load(COMP2 / 'pseudo_v6lbt.npz'); ok = (ps['prob'] > 0.9) & (hd[ps['idx']] == 0) & tr[ps['idx']]
ro = ps['idx'][ok]; op = ps['pid'][ok]; ow = pid[ro]; d = (lab[op] - yv[ro]).astype(float)
cls = lab[ow]
for r in range(10):
    m = cls == r; d[m] -= d[m].mean()
c0 = np.bincount(ow, minlength=NP); keep = (c0 >= 5)[ow]; g = ow[keep]; x = d[keep]
c = np.bincount(g, minlength=NP); s = np.bincount(g, weights=x, minlength=NP); kk = c > 0
a_p, N_p = int(kk.sum()), int(c.sum()); mug = s[kk] / c[kk]
ssw = float((np.bincount(g, weights=x * x, minlength=NP)[kk] - c[kk] * mug * mug).sum()); ssb = float((c[kk] * (mug - x.mean()) ** 2).sum())
dfb, dfw = a_p - 1 - 9, N_p - a_p                 # 9 more df spent on the label-class means
msb, msw = ssb / dfb, ssw / dfw; n0 = float((N_p - (c[kk] ** 2).sum() / N_p) / (a_p - 1)); F = msb / msw
fl, fu = stats.f.ppf(0.975, dfb, dfw), stats.f.ppf(0.025, dfb, dfw)
ch6['players_random'] = dict(pairs=int(ok.sum()), games=N_p, players=a_p, n0=n0, msb=msb, msw=msw, dfb=dfb, dfw=dfw, F=float(F),
                             p=float(stats.f.sf(F, dfb, dfw)), sigma_tau2=float((msb - msw) / n0), sigma2=float(msw),
                             icc=float((msb - msw) / n0 / ((msb - msw) / n0 + msw)),
                             icc_ci=[float((F / fl - 1) / (n0 + F / fl - 1)), float((F / fu - 1) / (n0 + F / fu - 1))])
del zz
# B10: model adequacy and nonparametric checks
res = crd.resid.to_numpy()
ch6['shapiro'] = float(stats.shapiro(res).pvalue)
ch6['levene'] = float(stats.levene(*[gg.y for _, gg in L.groupby('trt')], center='median').pvalue)
ch6['kruskal'] = dict(zip(('H', 'p'), map(float, stats.kruskal(*[gg.y for _, gg in L.groupby('trt')]))))
W = L.pivot(index='seed', columns='trt', values='y')[SET]
ch6['friedman'] = dict(zip(('chi2', 'p'), map(float, stats.friedmanchisquare(*[W[s].to_numpy() for s in SET]))))
OUT['ch6'] = ch6

# ===================================================================== chapter 7 (players as blocks)
REPS = [('p10', 'v10i_prior/p10'), ('p10_rg', 'v10m_hedge/p10_rg_s0'), ('qb', 'v10p_ft/qb'), ('qbc', 'v10u_prof/qbc'),
        ('C0_p10', 'v10x_rank1/C0_p10'), ('final', 'final/final')]
P = pd.DataFrame({k: pm(S[IDX[v]]) for k, v in REPS}); P['player'] = np.arange(NPL)
LL = P.melt(id_vars='player', var_name='trt', value_name='y')
r7 = smf.ols('y ~ C(trt) + C(player)', LL).fit(); ch7 = dict(means={k: float(P[k].mean()) for k, _ in REPS}, rcbd=anova_table(r7))
a7 = len(REPS); msb7, mse7 = ch7['rcbd']['C(player)']['ms'], ch7['rcbd']['Residual']['ms']
ch7['vc_anova'] = dict(block=float((msb7 - mse7) / a7), error=float(mse7))
mm7 = smf.mixedlm('y ~ C(trt)', LL, groups=LL['player']).fit(reml=True)
ch7['vc_reml'] = dict(block=float(mm7.cov_re.iloc[0, 0]), error=float(mm7.scale))
ch7['vc_share_block'] = ch7['vc_reml']['block'] / (ch7['vc_reml']['block'] + ch7['vc_reml']['error'])
ch7['re'] = rel_eff(msb7, mse7, a7, NPL)
f7 = float(r7.df_resid); se7 = float(np.sqrt(2 * mse7 / NPL)); k7 = a7 - 1
d7 = float(optimize.brentq(lambda dd: dunnett_p_exceed(dd, k7, f7) - 0.05, 1.5, 4.0))
ch7['dunnett'] = dict(mse=float(mse7), df=f7, d=d7, se=se7, rows=[
    dict(member=k, diff=float(P[k].mean() - P['final'].mean()), t=float((P[k].mean() - P['final'].mean()) / se7),
         p_adj=float(dunnett_p_exceed(abs(P[k].mean() - P['final'].mean()) / se7, k7, f7)),
         sig=bool(abs(P[k].mean() - P['final'].mean()) / se7 > d7)) for k, _ in REPS if k != 'final'])
dd = P['final'] - pm(S[IDX['d64/d64']]); tt = stats.ttest_1samp(dd, 0)
ch7['d64'] = dict(diff=float(dd.mean()), t=float(tt.statistic), p=float(tt.pvalue), df=NPL - 1)
# the largest setting gap of chapter 6, five-seed averages, judged on players
avg = {s: pm(np.mean([S[IDX[f'v10m_hedge/{s}_rg_s{k}']] for k in range(b6)], 0)) for s in ('pgate', 'pf6a')}
dg = avg['pgate'] - avg['pf6a']; tg = stats.ttest_1samp(dg, 0)
ch7['ch6_gap_on_players'] = dict(diff=float(dg.mean()), t=float(tg.statistic), p=float(tg.pvalue), se=float(dg.std(ddof=1) / np.sqrt(NPL)))
# B12: question size G within players (final file)
sf = S[IDX['final/final']]; GS = [5, 10, 15, 20]
Gm = pd.DataFrame({gq: np.bincount(inv[G == gq], weights=sf[G == gq], minlength=NPL) / np.bincount(inv[G == gq], minlength=NPL) for gq in GS})
GL = Gm.reset_index().melt(id_vars='index', var_name='G', value_name='y').rename(columns={'index': 'player'})
rg = smf.ols('y ~ C(G) + C(player)', GL).fit(); mseg, fg = float(rg.mse_resid), float(rg.df_resid)
gmu = Gm.mean(); CON = {'linear': [-3, -1, 1, 3], 'quadratic': [1, -1, -1, 1], 'cubic': [-1, 3, -3, 1]}
cons = {}
for kname, cc in CON.items():
    est = float(sum(ci * gmu[gq] for ci, gq in zip(cc, GS))); ssc = est ** 2 / (sum(ci ** 2 for ci in cc) / NPL)
    cons[kname] = dict(c=cc, estimate=est, ss=float(ssc), F=float(ssc / mseg), p=float(stats.f.sf(ssc / mseg, 1, fg)))
tg_ = 1.959963984540054
ch7['G'] = dict(means={str(gq): float(gmu[gq]) for gq in GS}, rcbd=anova_table(rg), mse=mseg, df=fg, contrasts=cons,
                ci_half=float(stats.t.ppf(0.975, fg) * np.sqrt(mseg / NPL)),
                steps=[float(gmu[GS[i + 1]] - gmu[GS[i]]) for i in range(3)],
                friedman=dict(zip(('chi2', 'p'), map(float, stats.friedmanchisquare(*[Gm[gq].to_numpy() for gq in GS])))),
                re=rel_eff(anova_table(rg)['C(player)']['ms'], mseg, 4, NPL))
OUT['ch7'] = ch7
(ROOT / 'data/ch67_comp2.json').write_text(json.dumps(OUT, indent=1, ensure_ascii=False), encoding='utf-8')

# ===================================================================== figures
from report_fig_style import BLUE, GREY, ORANGE, AQUA, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()
fig, (ax1, ax2) = new_figure(6.6, ncols=2)
xs = np.arange(len(SET)); SEEDC = [BLUE, ORANGE, AQUA, GREY, '#7a5195']
for k in range(b6):
    ax1.plot(xs + (k - 2) * 0.06, W.loc[k, SET], '-o', ms=3, lw=0.7, color=SEEDC[k], alpha=0.85, label=f'種子 {k}')
ax1.plot(xs, [mu[s] for s in SET], '_', ms=18, mew=2, color='black', label='平均')
ax1.set_xticks(xs); ax1.set_xticklabels(SET); ax1.set_xlabel('辨識器設定'); set_ylabel_cjk(ax1, '驗證分數')
ax1.legend(loc='upper left', fontsize=7, ncol=2); ax1.set_title('（a）乙組 25 個成員的驗證分數', fontsize=9)
zr = np.sort(res / res.std(ddof=1)); qq = stats.norm.ppf((np.arange(1, len(zr) + 1) - 0.5) / len(zr))
ax2.plot(qq, zr, 'o', ms=3.2, color=BLUE); ax2.plot([-2.6, 2.6], [-2.6, 2.6], color=GREY, lw=0.8)
ax2.set_xlabel('常態分位數'); set_ylabel_cjk(ax2, '標準化殘差'); ax2.set_title('（b）單因子模型殘差的常態機率圖', fontsize=9)
save_figure(fig, str(ROOT / 'render/figs/c2_fig6_1.png'))

fig, ax = new_figure(6.4)
gx = np.array(GS); gy = np.array([gmu[gq] for gq in GS]); h = ch7['G']['ci_half']
ax.errorbar(gx, gy, yerr=h, fmt='o', ms=5, color=BLUE, ecolor=BLUE, capsize=3, lw=1.2)
cf = np.polyfit(gx, gy, 2); xx = np.linspace(4, 21, 100); ax.plot(xx, np.polyval(cf, xx), '-', lw=0.9, color=ORANGE)
for xg, yg in zip(gx, gy):
    ax.annotate(f'{yg:.3f}', (xg, yg), textcoords='offset points', xytext=(8, -12), fontsize=8)
ax.set_xticks(GS); ax.set_xlabel('題目局數 G'); set_ylabel_cjk(ax, '玩家平均分數')
save_figure(fig, str(ROOT / 'render/figs/c2_fig7_1.png'))
print(json.dumps(OUT, indent=1, ensure_ascii=False)[:7000])
