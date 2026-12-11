"""Report 1 (comp1), chapter 5 (simple comparative experiments) and the A4 standard-error check of 4.2.
Input: data/comp1_long.csv.gz (tools/load_data.py).  Output: data/ch5_comp1.json, render/figs/c1_fig5_1.png.

A4  standard error of a score and of a difference: questions as iid, clustered by target candidate (pool:target, the
    competition's clusters), and episode means as the unit.
A5  two-sample t test against paired t test on the episode means (48 episodes; mirror3 alone = 12), final recipe v9qt against
    v9qt_noRematch (rematch evidence R) and against pair_m39_only (all four added evidence).
A6  sample size and power for a paired difference of 0.002 / 0.005 (alpha 0.05 two-sided, power 0.8), per question and per
    episode; power of the new-pool Public part (400 questions, 100 per question size).
A7  F test of two variances: episode means of the single-game questions (q = 1) against the multi-game ones (q >= 2), after
    removing the gallery-size type of the episode (5 or 7 games; df 46 each).
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
D = pd.read_csv(ROOT / 'data/comp1_long.csv.gz')
OUT = {}
ALPHA, POWER = 0.05, 0.8
ZA, ZB = stats.norm.ppf(1 - ALPHA / 2), stats.norm.ppf(POWER)


def cl_se(x, cl):
    x = np.asarray(x, float); s = pd.Series(x - x.mean()).groupby(np.asarray(cl)).sum().to_numpy()
    return float(np.sqrt((s ** 2).sum()) / len(x))


def ep_means(sub, cols):
    return sub.groupby('episode')[cols].mean()


# ---------------------------------------------------------------- A4
a4 = {}
for name, sub in (('all48', D), ('mirror3', D[D.set == 'mirror3'])):
    r = {}
    for lab, x in (('score_v9qt', sub.v9qt), ('diff_rematch', sub.v9qt - sub.v9qt_noRematch),
                   ('diff_all4', sub.v9qt - sub.pair_m39_only)):
        se_iid = float(x.std(ddof=1) / np.sqrt(len(x))); se_cl = cl_se(x, sub.cluster)
        e = sub.assign(x=x).groupby('episode').x.mean(); se_ep = float(e.std(ddof=1) / np.sqrt(len(e)))
        r[lab] = dict(mean=float(x.mean()), se_iid=se_iid, se_cluster=se_cl, se_episode=se_ep,
                      ratio_cluster=se_cl / se_iid, ratio_episode=se_ep / se_iid)
    a4[name] = r
OUT['A4'] = a4

# ---------------------------------------------------------------- A5
a5 = {}
for name, sub in (('all48', D), ('mirror3', D[D.set == 'mirror3'])):
    for lab, b in (('rematch', 'v9qt_noRematch'), ('all4', 'pair_m39_only')):
        e = ep_means(sub, ['v9qt', b]); A, B = e.v9qt.to_numpy(), e[b].to_numpy(); d = A - B; n = len(d)
        tp = stats.ttest_rel(A, B); ti = stats.ttest_ind(A, B)
        sp = np.sqrt((A.var(ddof=1) + B.var(ddof=1)) / 2)
        tcrit_p = stats.t.ppf(0.975, n - 1); tcrit_i = stats.t.ppf(0.975, 2 * n - 2)
        a5[f'{name}|{lab}'] = dict(
            n=n, mean_A=float(A.mean()), mean_B=float(B.mean()), diff=float(d.mean()), sd_A=float(A.std(ddof=1)),
            sd_B=float(B.std(ddof=1)), sp=float(sp), sd_d=float(d.std(ddof=1)), r=float(np.corrcoef(A, B)[0, 1]),
            t_two=float(ti.statistic), p_two=float(ti.pvalue), df_two=2 * n - 2, se_two=float(sp * np.sqrt(2 / n)),
            ci_two=[float(d.mean() - tcrit_i * sp * np.sqrt(2 / n)), float(d.mean() + tcrit_i * sp * np.sqrt(2 / n))],
            t_paired=float(tp.statistic), p_paired=float(tp.pvalue), df_paired=n - 1, se_paired=float(d.std(ddof=1) / np.sqrt(n)),
            ci_paired=[float(d.mean() - tcrit_p * d.std(ddof=1) / np.sqrt(n)), float(d.mean() + tcrit_p * d.std(ddof=1) / np.sqrt(n))],
            se_ratio=float(sp * np.sqrt(2 / n) / (d.std(ddof=1) / np.sqrt(n))))
OUT['A5'] = a5

# ---------------------------------------------------------------- A6
a6 = {}
for lab, b in (('rematch', 'v9qt_noRematch'), ('og', 'v9mt')):
    x = (D.v9qt - D[b]).to_numpy(); sd_q = float(x.std(ddof=1))
    deff = (cl_se(x, D.cluster) / (sd_q / np.sqrt(len(x)))) ** 2            # variance inflation by target clusters
    sd_ep = float(D.assign(x=x).groupby('episode').x.mean().std(ddof=1))
    # new-pool Public part: 400 questions, 100 per question size
    var_pub = sum(100 * x[D.q.to_numpy() == q].var(ddof=1) for q in (1, 2, 3, 5)) / 400 ** 2
    se_pub = float(np.sqrt(var_pub * deff))
    r = dict(sd_question=sd_q, deff=float(deff), sd_episode=sd_ep, se_public400=se_pub, observed_diff=float(x.mean()))
    for delta in (0.002, 0.005):
        r[f'n_questions_{delta}'] = float((ZA + ZB) ** 2 * sd_q ** 2 * deff / delta ** 2)
        r[f'n_episodes_{delta}'] = float((ZA + ZB) ** 2 * sd_ep ** 2 / delta ** 2)
        zz = delta / se_pub
        r[f'power_public_{delta}'] = float(stats.norm.cdf(zz - ZA) + stats.norm.cdf(-zz - ZA))
    a6[lab] = r
OUT['A6'] = a6

# ---------------------------------------------------------------- A7
e = D.assign(g=np.where(D.q == 1, 'q1', 'q2p')).groupby(['episode', 'g']).v9qt.mean().unstack()
gal = D.groupby('episode').gallery.first().reindex(e.index)
res = e - e.groupby(gal).transform('mean')                                  # remove the gallery-size type
df = len(e) - 2
s1, s2 = float((res.q1 ** 2).sum() / df), float((res.q2p ** 2).sum() / df)
F0 = s1 / s2; fl, fu = stats.f.ppf(0.025, df, df), stats.f.ppf(0.975, df, df)
OUT['A7'] = dict(n_episodes=len(e), df=df, mean_q1=float(e.q1.mean()), mean_q2p=float(e.q2p.mean()),
                 sd_q1=float(np.sqrt(s1)), sd_q2p=float(np.sqrt(s2)), F0=F0, F_crit_upper=float(fu),
                 p_two=float(2 * min(stats.f.sf(F0, df, df), stats.f.cdf(F0, df, df))),
                 ci_ratio=[float(F0 / fu), float(F0 / fl)], corr=float(np.corrcoef(res.q1, res.q2p)[0, 1]),
                 n_q1_per_episode=[int(v) for v in D[D.q == 1].groupby('episode').size().agg(['min', 'max'])],
                 shapiro_q1=float(stats.shapiro(res.q1).pvalue), shapiro_q2p=float(stats.shapiro(res.q2p).pvalue),
                 levene_p=float(stats.levene(res.q1, res.q2p, center='median').pvalue),
                 per_question_sd_q1=float(D.v9qt[D.q == 1].std()), per_question_sd_q2p=float(D.v9qt[D.q >= 2].std()))

(ROOT / 'data/ch5_comp1.json').write_text(json.dumps(OUT, indent=1), encoding='utf-8')

# ---------------------------------------------------------------- figure 5.1
from report_fig_style import BLUE, GREY, ORANGE, INK_2, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()
fig, (ax1, ax2) = new_figure(6.4, ncols=2)
e = ep_means(D, ['v9qt', 'v9qt_noRematch'])
lo, hi = e.min().min() - 0.004, e.max().max() + 0.004
ax1.plot([lo, hi], [lo, hi], color=GREY, lw=0.8, zorder=1)
ax1.scatter(e.v9qt_noRematch, e.v9qt, s=11, color=BLUE, zorder=2)
ax1.set_xlim(lo, hi); ax1.set_ylim(lo, hi); ax1.set_aspect('equal')
ax1.set_xlabel('不加入再戰證據'); set_ylabel_cjk(ax1, '最終配方')
ax1.set_title('（a）兩配方情節平均之散布圖', fontsize=9)
n = np.logspace(2, 5, 200); r = a6['rematch']
for delta, c, right in ((0.002, BLUE, True), (0.005, ORANGE, False)):     # direct labels: right curve labelled on its right
    se = r['sd_question'] * np.sqrt(r['deff'] / n); zz = delta / se; pw = stats.norm.cdf(zz - ZA) + stats.norm.cdf(-zz - ZA)
    ax2.plot(n, pw, color=c, lw=1.4); x = n[np.argmin(abs(pw - 0.5))]
    ax2.text(x * (1.3 if right else 0.77), 0.5, f'差距 {delta}', ha='left' if right else 'right', va='center', color=c, fontsize=8, bbox=dict(fc='white', ec='none', pad=0.6))
for v, t, pos in ((400, '400', 'tl'), (4800, '4,800', 'tl'), (19200, '19,200', 'tl')):
    ax2.axvline(v, color=GREY, lw=0.7, ls='--')
    ax2.text(v / 1.08 if pos == 'tl' else v * 1.08, 0.94 if pos == 'tl' else 0.04, t, ha='right' if pos == 'tl' else 'left', va='center', fontsize=7.5, color=INK_2, bbox=dict(fc='white', ec='none', pad=0.6))
ax2.set_xscale('log'); ax2.set_ylim(0, 1); ax2.set_xlabel('題數'); set_ylabel_cjk(ax2, '檢定力')
ax2.set_title('（b）檢定力曲線（α = 0.05）', fontsize=9)
(ROOT / 'render/figs').mkdir(parents=True, exist_ok=True)
save_figure(fig, str(ROOT / 'render/figs/c1_fig5_1.png'))
print(json.dumps(OUT, indent=1))
