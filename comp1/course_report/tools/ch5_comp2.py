"""Report 2 (comp2), chapter 5 (simple comparative experiments).
Input: data/comp2_scores.npz + data/comp2_members.csv (tools/load_data.py).  Output: data/ch5_comp2.json, render/figs/c2_fig5_1.png.
Score = official per-question score after expected-score decoding; a member's validation score is the mean of its 7,592
questions (= the mean of the 949 player means, 8 questions each); the final file is 0.7984 on this scale.

B4  two-sample t test against paired t test on the 949 player means: final 91-member file against the single member p10
    (ensemble effect) and gate against no gate (qbg against qb, seed 0).
B5  the Public part (400 questions, 100 per G): standard deviation of one file's score and of a paired difference between two
    near-equivalent files (final against p10); power for 0.005 / 0.01 and the questions needed for power 0.8.
B6  F test of two variances: seed-to-seed variance of the member score under free and ridge stage-1 estimation (group B:
    token {b,h} x gate x 3 seeds; pooled within the 4 token-gate cells, df 8 each); answer disagreement between seeds.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
z = np.load(ROOT / 'data/comp2_scores.npz', allow_pickle=True)
M = pd.read_csv(ROOT / 'data/comp2_members.csv', keep_default_na=False)
S = z['score'].astype(float); A = z['answer']; G = z['G']
up, inv = np.unique(z['player_id'], return_inverse=True); cnt = np.bincount(inv)
IDX = {f'{r.folder}/{r.part}': i for i, r in enumerate(M.itertuples())}
M['score'] = S.mean(1)
ZA, ZB = stats.norm.ppf(0.975), stats.norm.ppf(0.8)
OUT = {'final_score': float(S[IDX['final/final']].mean()), 'n_players': int(len(up)), 'n_questions': int(S.shape[1])}


def pm(s):
    return np.bincount(inv, weights=s) / cnt


# ---------------------------------------------------------------- B4
b4 = {}
for lab, a, b in (('ensemble', 'final/final', 'v10i_prior/p10'), ('gate', 'v10p_ft/qbg', 'v10p_ft/qb')):
    pa, pb = pm(S[IDX[a]]), pm(S[IDX[b]]); d = pa - pb; n = len(d)
    tp = stats.ttest_rel(pa, pb); ti = stats.ttest_ind(pa, pb); sp = np.sqrt((pa.var(ddof=1) + pb.var(ddof=1)) / 2)
    tc_p, tc_i = stats.t.ppf(0.975, n - 1), stats.t.ppf(0.975, 2 * n - 2)
    se_p, se_i = d.std(ddof=1) / np.sqrt(n), sp * np.sqrt(2 / n)
    b4[lab] = dict(a=a, b=b, n=n, mean_A=float(pa.mean()), mean_B=float(pb.mean()), diff=float(d.mean()), sp=float(sp),
                   sd_d=float(d.std(ddof=1)), r=float(np.corrcoef(pa, pb)[0, 1]),
                   t_two=float(ti.statistic), p_two=float(ti.pvalue), df_two=2 * n - 2, se_two=float(se_i),
                   ci_two=[float(d.mean() - tc_i * se_i), float(d.mean() + tc_i * se_i)],
                   t_paired=float(tp.statistic), p_paired=float(tp.pvalue), df_paired=n - 1, se_paired=float(se_p),
                   ci_paired=[float(d.mean() - tc_p * se_p), float(d.mean() + tc_p * se_p)], se_ratio=float(se_i / se_p),
                   answers_differ=float(np.mean(A[IDX[a]] != A[IDX[b]])),
                   n_players_needed_80=float((ZA + ZB) ** 2 * d.var(ddof=1) / d.mean() ** 2))
OUT['B4'] = b4

# ---------------------------------------------------------------- B5
sf = S[IDX['final/final']]; x = sf - S[IDX['v10i_prior/p10']]


def strat_se(v):          # 400 questions, 100 per G
    return float(np.sqrt(sum(100 * v[G == g].var(ddof=1) for g in (5, 10, 15, 20))) / 400)


b5 = dict(sd_question_score=float(sf.std(ddof=1)), se_public_score=strat_se(sf), sd_question_diff=float(x.std(ddof=1)),
          se_public_diff=strat_se(x))
for delta in (0.005, 0.01):
    zz = delta / b5['se_public_diff']
    b5[f'power_public_{delta}'] = float(stats.norm.cdf(zz - ZA) + stats.norm.cdf(-zz - ZA))
    b5[f'n_questions_{delta}'] = float((ZA + ZB) ** 2 * b5['se_public_diff'] ** 2 * 400 / delta ** 2)
b5['equivalent_files_public'] = [0.8275, 0.8323]
OUT['B5'] = b5

# ---------------------------------------------------------------- B6
Bg = M[(M.folder == 'v10p_ft') & M.token.isin(['b', 'h'])]
cell = Bg.groupby(['token', 'gate', 'ridge']).score.agg(['mean', 'var', 'count']).reset_index()
assert (cell['count'] == 3).all() and len(cell) == 8
v_free = float(cell[cell.ridge == 0]['var'].mean()); v_ridge = float(cell[cell.ridge == 1]['var'].mean()); df = 8
F0 = v_free / v_ridge; fl, fu = stats.f.ppf(0.025, df, df), stats.f.ppf(0.975, df, df)
dis = {}
for rg in (0, 1):
    v = []
    for _, g in Bg[Bg.ridge == rg].groupby(['token', 'gate']):
        ii = [IDX[f'v10p_ft/{p}'] for p in g.part]; v += [float(np.mean(A[i] != A[j])) for i, j in itertools.combinations(ii, 2)]
    dis[rg] = v
OUT['B6'] = dict(cells=cell.to_dict('records'), sd_free=float(np.sqrt(v_free)), sd_ridge=float(np.sqrt(v_ridge)), df=df, F0=F0,
                 F_crit=[float(fl), float(fu)], p_two=float(2 * min(stats.f.sf(F0, df, df), stats.f.cdf(F0, df, df))),
                 ci_ratio=[float(F0 / fu), float(F0 / fl)],
                 mean_free=float(cell[cell.ridge == 0]['mean'].mean()), mean_ridge=float(cell[cell.ridge == 1]['mean'].mean()),
                 disagree_free=float(np.mean(dis[0])), disagree_ridge=float(np.mean(dis[1])),
                 disagree_free_q=float(np.mean(dis[0]) * S.shape[1]), disagree_ridge_q=float(np.mean(dis[1]) * S.shape[1]),
                 disagree_t=[float(v) for v in stats.ttest_ind(dis[0], dis[1])])
# mean of ridge against free on the 12 matched (token, gate, seed) pairs
pv = Bg.pivot_table(index=['token', 'gate', 'seed'], columns='ridge', values='score'); dd = (pv[1] - pv[0]).to_numpy()
tt = stats.ttest_1samp(dd, 0)
OUT['B6'].update(ridge_minus_free=float(dd.mean()), ridge_minus_free_sd=float(dd.std(ddof=1)), ridge_minus_free_t=float(tt.statistic),
                 ridge_minus_free_p=float(tt.pvalue), ridge_minus_free_n=int(len(dd)), ridge_minus_free_neg=int((dd < 0).sum()))
(ROOT / 'data/ch5_comp2.json').write_text(json.dumps(OUT, indent=1), encoding='utf-8')

# ---------------------------------------------------------------- figure 5.1
from report_fig_style import BLUE, GREY, ORANGE, INK_2, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()
fig, (ax1, ax2) = new_figure(6.4, ncols=2)
pa, pb = pm(sf), pm(S[IDX['v10i_prior/p10']]); d = pa - pb
ax1.hist(d, bins=np.arange(-0.30, 0.31, 0.025), color=BLUE, edgecolor='white', linewidth=0.4)
ax1.set_xlabel('玩家平均分數之差（最終檔 − 單一成員）'); set_ylabel_cjk(ax1, '玩家數')
ax1.set_title(f'（a）949 位玩家的配對差（{np.mean(d == 0):.0%} 為 0）', fontsize=9)
n = np.logspace(2, 4.7, 200); sdq = b5['se_public_diff'] * 20
for delta, c, right in ((0.005, BLUE, True), (0.01, ORANGE, False)):      # direct labels: right curve labelled on its right
    se = sdq / np.sqrt(n); zz = delta / se; pw = stats.norm.cdf(zz - ZA) + stats.norm.cdf(-zz - ZA)
    ax2.plot(n, pw, color=c, lw=1.4); x = n[np.argmin(abs(pw - 0.5))]
    ax2.text(x * (1.3 if right else 0.77), 0.5, f'差距 {delta}', ha='left' if right else 'right', va='center', color=c, fontsize=8, bbox=dict(fc='white', ec='none', pad=0.6))
for v, t, pos in ((400, '400', 'tl'), (7592, '7,592', 'br')):
    ax2.axvline(v, color=GREY, lw=0.7, ls='--')
    ax2.text(v / 1.08 if pos == 'tl' else v * 1.08, 0.94 if pos == 'tl' else 0.04, t, ha='right' if pos == 'tl' else 'left', va='center', fontsize=7.5, color=INK_2, bbox=dict(fc='white', ec='none', pad=0.6))
ax2.set_xscale('log'); ax2.set_ylim(0, 1); ax2.set_xlabel('題數'); set_ylabel_cjk(ax2, '檢定力')
ax2.set_title('（b）配對比較的檢定力（α = 0.05）', fontsize=9)
save_figure(fig, str(ROOT / 'render/figs/c2_fig5_1.png'))
print(json.dumps({k: v for k, v in OUT.items() if k != 'B6'}, indent=1)); print(json.dumps({k: v for k, v in OUT['B6'].items() if k != 'cells'}, indent=1))
