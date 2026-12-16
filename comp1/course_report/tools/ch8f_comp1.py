"""Report 1 (comp1), factorial chapter (course chapter 5, up to the three-factor general factorial) and the initial
observations of section 3.5.  Inputs: data/comp1_long.csv.gz, data/a15_per_question.npz (tools/a15_recompute.py: the 16
combinations of R, M, U, C on the m39 list-wise fusion, re-scored with the competition's scoring code).
Output: data/ch8f_comp1.json, render/figs/c1_fig3_1.png, c1_fig8_1.png, c1_fig8_2.png.

Every design is balanced with the validation episodes as blocks.  The response is an episode mean (of all questions, of the
questions of one size q, or of the single-game questions of one same-colour group).  Each effect is tested against its own
interaction with the episodes (for a two-level effect this is the paired t test of its per-episode estimate, F = t^2):
the pooled error is not used because these interaction mean squares differ by orders of magnitude (terms containing both
U and C are exactly zero in every episode, since U acts only on multi-game and C only on single-game questions).
  F1  four factors R, M, U, C (2 x 2 x 2 x 2), 48 episodes.
  F2  three factors R, M (two levels) x question size q (1, 2, 3, 5), with U and C included; the 24 episodes with a
      5-game gallery (the only ones with all four sizes).
  F3  two factors: same-colour games in the target's gallery (0-1, 2-3, 4 or more; single-game questions) x added
      evidence (none / all four), 48 episodes; plus the R, M, C effects by group from the 2^4 data.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, r'D:\side project\ai cup\tools')
D = pd.read_csv(ROOT / 'data/comp1_long.csv.gz')
Z = np.load(ROOT / 'data/a15_per_question.npz')
SETS = ['old_v3', 'mirror1', 'mirror2', 'mirror3']
COMBOS = {bits: ''.join(t for t, on in zip('RMUC', bits) if on) or '-' for bits in itertools.product((0, 1), repeat=4)}
KEY = {c: c.replace('C', 'G') if c != '-' else '-' for c in COMBOS.values()}      # the npz keys use G for C
for s in SETS: assert np.array_equal(Z[f'{s}|Q'], D[D.set == s].q.to_numpy())
# per-question score of every combination, aligned with D
Y16 = {c: np.concatenate([Z[f'{s}|{KEY[c]}'] for s in SETS]) for c in COMBOS.values()}
D = pd.concat([D[D.set == s] for s in SETS], ignore_index=True)
assert np.allclose(Y16['RMUC'], D.v9qt) and np.allclose(Y16['-'], D.pair_m39_only)
assert np.allclose(Y16['MUC'], D.v9qt_noRematch) and np.allclose(Y16['RUC'], D.v9qt_noMaxSim)
EPIS = list(dict.fromkeys(D.episode))
OUT = {}


def term_ss(Y, S):
    """Sum of squares and df of the term made of the axes in S (balanced array Y, every axis a factor)."""
    E = Y.copy()
    for a in range(Y.ndim):
        E = E - E.mean(axis=a, keepdims=True) if a in S else E.mean(axis=a, keepdims=True)
    return float((np.broadcast_to(E, Y.shape) ** 2).sum()), int(np.prod([Y.shape[a] - 1 for a in S]))


def anova(Y, names, block_axis=0):
    """Every non-empty set of treatment axes, tested against its interaction with the block axis."""
    tr = [a for a in range(Y.ndim) if a != block_axis]; res = {}
    ssb, dfb = term_ss(Y, {block_axis}); res['blocks'] = dict(ss=ssb, df=dfb)
    pooled_ss = pooled_df = 0.0
    for k in range(1, len(tr) + 1):
        for S in itertools.combinations(tr, k):
            ss, df = term_ss(Y, set(S)); sse, dfe = term_ss(Y, set(S) | {block_axis})
            pooled_ss += sse; pooled_df += dfe
            ms, mse = ss / df, sse / dfe
            F = ms / mse if mse > 1e-20 else None
            res['×'.join(names[a] for a in S)] = dict(ss=ss, df=df, ms=ms, ss_err=sse, df_err=dfe, ms_err=mse, F=F,
                                                     p=None if F is None else float(stats.f.sf(F, df, dfe)))
    res['pooled_error'] = dict(ss=pooled_ss, df=pooled_df, ms=pooled_ss / pooled_df)
    res['total'] = dict(ss=float(((Y - Y.mean()) ** 2).sum()), df=Y.size - 1)
    return res


def gg(res, key, X):
    """Greenhouse-Geisser check of a term with k - 1 > 1 df (12-08 review): X holds, per episode (rows), the term's k level
    values (for an interaction with a two-level factor: that factor's effect at each level).  Adds gg_eps and gg_p."""
    S = np.cov(np.asarray(X, float).T); k = S.shape[0]; P = np.eye(k) - 1.0 / k; Sc = P @ S @ P
    eps = float(np.trace(Sc) ** 2 / ((k - 1) * np.trace(Sc @ Sc))); v = res[key]
    v['gg_eps'] = eps; v['gg_p'] = float(stats.f.sf(v['F'], v['df'] * eps, v['df_err'] * eps))


def ci95(x):
    x = np.asarray(x); se = x.std(ddof=1) / np.sqrt(len(x)); return float(x.mean()), float(se), float(stats.t.ppf(0.975, len(x) - 1) * se)


# ------------------------------------------------------------------ 3.5 initial observations (final recipe)
obs = {}
g = D.groupby('q')
obs['by_q'] = {int(q): dict(mean=float(v.v9qt.mean()), top1=float((v.v9qt == 1).mean()), miss=float((v.v9qt == 0).mean()), n=int(len(v)))
               for q, v in g}
S1 = D[D.q == 1]
obs['single_by_same'] = {int(k): dict(mean=float(v.v9qt.mean()), n=int(len(v))) for k, v in S1.groupby('same')}
obs['single_by_same_gallery'] = {f'{gal}|{k}': dict(mean=float(v.v9qt.mean()), n=int(len(v))) for (gal, k), v in S1.groupby(['gallery', 'same'])}
obs['by_pool'] = {p: dict(all=float(v.v9qt.mean()), single=float(v[v.q == 1].v9qt.mean()), multi=float(v[v.q > 1].v9qt.mean()),
                          same_mean=float(v[v.q == 1].same.mean()), same0=float((v[v.q == 1].same == 0).mean()),
                          same_le1=float((v[v.q == 1].same <= 1).mean()))
                  for p, v in D.groupby('pool')}
obs['by_gallery'] = {int(k): dict(single=float(v[v.q == 1].v9qt.mean()), multi=float(v[v.q > 1].v9qt.mean())) for k, v in D.groupby('gallery')}
# episode-level: does the share of single-game questions with at most one same-colour game explain episode means?
ep = D.groupby('episode').agg(y=('v9qt', 'mean'), pool=('pool', 'first'))
low = S1.assign(low=S1.same <= 1).groupby('episode').low.mean()
ep['low'] = low
X = pd.get_dummies(ep.pool, drop_first=True).astype(float).assign(low=ep.low, c=1.0)
def r2(cols):
    A = X[cols].to_numpy(); bb, *_ = np.linalg.lstsq(A, ep.y.to_numpy(), rcond=None); res = ep.y.to_numpy() - A @ bb
    return 1 - (res ** 2).sum() / ((ep.y - ep.y.mean()) ** 2).sum(), bb
pool_col = [c for c in X.columns if c not in ('low', 'c')][0]
r2_pool, _ = r2(['c', pool_col]); r2_both, bb = r2(['c', pool_col, 'low']); r2_low, bl = r2(['c', 'low'])
obs['episode_r2'] = dict(pool=float(r2_pool), low=float(r2_low), pool_low=float(r2_both), slope_low=float(bb[2]), pool_col=pool_col,
                         low_range=[float(ep.low.min()), float(ep.low.max())])
OUT['obs'] = obs

# ------------------------------------------------------------------ F1: R x M x U x C, 48 episodes as blocks
Em = pd.DataFrame({c: pd.Series(y).groupby(D.episode.values).mean() for c, y in Y16.items()}).loc[EPIS]
Y1 = np.zeros((48, 2, 2, 2, 2))
for bits, c in COMBOS.items(): Y1[(slice(None),) + bits] = Em[c].to_numpy()
a1 = anova(Y1, {0: 'ep', 1: 'R', 2: 'M', 3: 'U', 4: 'C'})
eff = {}
for k in range(1, 5):
    for S in itertools.combinations('RMUC', k):
        w = np.array([np.prod([(1 if t in c else -1) for t in S]) for c in Em.columns]) / 8.0
        e = Em.to_numpy() @ w; m, se, h = ci95(e)
        eff['×'.join(S)] = dict(est=m, se=se, h=h, sd=float(e.std(ddof=1)), shapiro=float(stats.shapiro(e).pvalue) if e.std() > 1e-12 else None)
a1['effects'] = eff
# one factor at a time: from the final recipe (remove one) and from the base (add one), paired over the 48 episodes
ofat = {}
for t in 'RMUC':
    d1 = Em['RMUC'] - Em['RMUC'.replace(t, '') or '-']; d2 = Em[t] - Em['-']
    ofat[t] = dict(from_final=ci95(d1)[:2], from_base=ci95(d2)[:2],
                   t_final=float(d1.mean() / (d1.std(ddof=1) / np.sqrt(48))))
    diffs = np.array([(Em[c] - Em[c.replace(t, '') or '-']).to_numpy() for c in Em.columns if t in c])
    cc = np.corrcoef(diffs); ofat[t]['corr8'] = float(cc[np.triu_indices(8, 1)].mean())
a1['ofat'] = ofat
a1['means'] = {c: float(Em[c].mean()) for c in Em.columns}
a1['two_way'] = {f'{a}{b}': {f'{i}{j}': float(np.mean([Em[c].mean() for c in Em.columns if ((a in c) == bool(i)) and ((b in c) == bool(j))]))
                              for i in (0, 1) for j in (0, 1)} for a, b in itertools.combinations('RMUC', 2)}
main = {t: a1[t] for t in 'RMUC'}
a1['bonf4'] = {t: min(1.0, 4 * main[t]['p']) for t in 'RMUC'}
inter = [k for k in a1 if '×' in k and k.count('×') >= 1 and isinstance(a1[k], dict) and 'F' in a1[k]]
a1['max_abs_interaction'] = max(abs(eff[k]['est']) for k in eff if '×' in k)
hi = [k for k in a1 if isinstance(a1[k], dict) and k.count('×') >= 2 and 'ss' in a1[k]]
a1['higher'] = dict(ss=sum(a1[k]['ss'] for k in hi), df=len(hi), ss_err=sum(a1[k]['ss_err'] for k in hi), df_err=sum(a1[k]['df_err'] for k in hi),
                    terms=hi, zero=[k for k in hi if a1[k]['F'] is None])
h = a1['higher']; h['F'] = (h['ss'] / h['df']) / (h['ss_err'] / h['df_err']); h['p'] = float(stats.f.sf(h['F'], h['df'], h['df_err']))
# 12-08 review (A4): the terms that are identically zero carry no information; test only the non-zero ones
nz = [k for k in hi if k not in h['zero']]
h['nonzero'] = dict(terms=nz, df=len(nz), df_err=sum(a1[k]['df_err'] for k in nz))
h['nonzero']['F'] = (sum(a1[k]['ss'] for k in nz) / len(nz)) / (sum(a1[k]['ss_err'] for k in nz) / h['nonzero']['df_err'])
h['nonzero']['p'] = float(stats.f.sf(h['nonzero']['F'], len(nz), h['nonzero']['df_err']))
# 12-08 review (A2): the main effects by validation set (the R and M weights were scanned on validation episodes; 7.2 found
# that recipe differences are larger on the first set)
eset = D.groupby('episode').set.first().loc[EPIS].to_numpy()
a1['by_set'] = {}
for t in 'RMUC':
    w = np.array([(1 if t in c else -1) for c in Em.columns]) / 8.0; e = Em.to_numpy() @ w
    rest = e[eset != 'old_v3']; m_, se_, h_ = ci95(rest); tv = m_ / se_; pr = float(2 * stats.t.sf(abs(tv), len(rest) - 1))
    a1['by_set'][t] = dict(sets={s: float(e[eset == s].mean()) for s in SETS}, rest=m_, rest_t=float(tv), rest_p=pr,
                           rest_bonf4=min(1.0, 4 * pr), first_vs_rest_p=float(stats.ttest_ind(e[eset == 'old_v3'], rest).pvalue))
ms_err = {k: a1[k]['ms_err'] for k in a1 if isinstance(a1[k], dict) and 'ms_err' in a1[k]}
a1['ms_err_range'] = dict(max=max(ms_err.values()), max_term=max(ms_err, key=ms_err.get),
                          min_nonzero=min(v for v in ms_err.values() if v > 1e-20), n_zero=sum(v <= 1e-20 for v in ms_err.values()))
a1['pooled_F'] = {t: a1[t]['ms'] / a1['pooled_error']['ms'] for t in 'RMUC'}
OUT['F1'] = a1

# ------------------------------------------------------------------ F2: R x M x q (U, C included), 24 gallery-5 episodes
G5 = [e for e in EPIS if D[D.episode == e].gallery.iloc[0] == 5]; QS = [1, 2, 3, 5]
Y2 = np.zeros((len(G5), 2, 2, 4))
for i, (r, m) in enumerate(itertools.product((0, 1), repeat=2)):
    c = ''.join(t for t, on in zip('RM', (r, m)) if on) + 'UC'
    cell = pd.Series(Y16[c]).groupby([D.episode.values, D.q.values]).mean()
    for k, q in enumerate(QS): Y2[:, r, m, k] = [cell[(e, q)] for e in G5]
a2 = anova(Y2, {0: 'ep', 1: 'R', 2: 'M', 3: 'q'})
a2['n_episodes'] = len(G5)
a2['cell_means'] = {f'{"R" if r else "-"}{"M" if m else "-"}|{q}': float(Y2[:, r, m, k].mean()) for r in (0, 1) for m in (0, 1) for k, q in enumerate(QS)}
a2['gain_by_q'] = {}
for t, ax in (('R', 1), ('M', 2)):
    g = (Y2.take(1, axis=ax) - Y2.take(0, axis=ax)).mean(axis=1)           # per episode x q, averaged over the other factor
    a2['gain_by_q'][t] = {q: dict(zip(('mean', 'se', 'h'), ci95(g[:, k]))) for k, q in enumerate(QS)}
    # linear trend of the gain over q (contrast on q = 1, 2, 3, 5), per episode
    cq = np.array(QS, float) - np.mean(QS); L = g @ cq
    a2['gain_by_q'][t]['trend'] = dict(t=float(L.mean() / (L.std(ddof=1) / np.sqrt(len(L)))), p=float(2 * stats.t.sf(abs(L.mean() / (L.std(ddof=1) / np.sqrt(len(L)))), len(L) - 1)))
a2['mean_by_q'] = {q: float(Y2[:, :, :, k].mean()) for k, q in enumerate(QS)}
# 12-08 review (A7): the q terms have 3 df and the variances differ by q (5.3): Greenhouse-Geisser check
gg(a2, 'q', Y2.mean(axis=(1, 2)))
gg(a2, 'R×q', Y2[:, 1].mean(1) - Y2[:, 0].mean(1))
gg(a2, 'M×q', Y2[:, :, 1].mean(1) - Y2[:, :, 0].mean(1))
gg(a2, 'R×M×q', Y2[:, 1, 1] - Y2[:, 1, 0] - Y2[:, 0, 1] + Y2[:, 0, 0])
OUT['F2'] = a2

# ------------------------------------------------------------------ F3: same-colour group x one evidence (single-game questions)
# two levels of the evidence: the final recipe without it / the final recipe (saved recipes: v9qt_noRematch, v9qt_noMaxSim,
# v9mt, v9qt); also all four evidence (pair fusion only / final) for reference.
GRP = [(0, 1), (2, 3), (4, 7)]; GL = ['0–1 局', '2–3 局', '4 局以上']
grp = np.full(len(D), -1)
for k, (lo, hi_) in enumerate(GRP): grp[(D.same.values >= lo) & (D.same.values <= hi_) & (D.q.values == 1)] = k
cnt = pd.crosstab(D.episode[grp >= 0], grp[grp >= 0])
assert (cnt > 0).all().all(), 'an episode lacks a same-colour group'
sel = grp >= 0
def same_design(lo_combo, hi_combo):
    Y = np.zeros((48, 3, 2))
    for j, c in enumerate((lo_combo, hi_combo)):
        cell = pd.Series(Y16[c][sel]).groupby([D.episode.values[sel], grp[sel]]).mean()
        for k in range(3): Y[:, k, j] = [cell[(e, k)] for e in EPIS]
    a = anova(Y, {0: 'ep', 1: 'same', 2: 'evid'})
    a['cell_means'] = {f'{GL[k]}|{j}': float(Y[:, k, j].mean()) for k in range(3) for j in (0, 1)}
    a['effect'] = {GL[k]: dict(zip(('mean', 'se', 'h'), ci95(Y[:, k, 1] - Y[:, k, 0]))) for k in range(3)}
    a['group_mean'] = {GL[k]: float(Y[:, k, :].mean()) for k in range(3)}
    # 12-08 review (A3): one-sample tests of each group's effect, the effect by validation set, the 4+ minus 0-1 contrast
    # (a paired comparison with its own error) and the Greenhouse-Geisser check of the 2-df terms
    X = Y[:, :, 1] - Y[:, :, 0]
    for k in range(3):
        e_ = a['effect'][GL[k]]; e_['t'] = e_['mean'] / e_['se']; e_['p'] = float(2 * stats.t.sf(abs(e_['t']), 47))
        e_['by_set'] = {s: float(X[eset == s, k].mean()) for s in SETS}
    c_ = X[:, 2] - X[:, 0]; m_, se_, h_ = ci95(c_)
    a['contrast_hi_lo'] = dict(mean=m_, se=se_, h=h_, t=m_ / se_, p=float(2 * stats.t.sf(abs(m_ / se_), 47)))
    gg(a, 'same', Y.mean(axis=2)); gg(a, 'same×evid', X)
    return a
a3 = {'groups': GL, 'n_questions': {GL[k]: int((grp == k).sum()) for k in range(3)},
      'min_per_episode': {GL[k]: int(cnt[k].min()) for k in range(3)},
      'per_episode': {GL[k]: [int(cnt[k].min()), float(cnt[k].median()), int(cnt[k].max())] for k in range(3)},
      'R': same_design('MUC', 'RMUC'), 'M': same_design('RUC', 'RMUC'), 'C': same_design('RMU', 'RMUC'), 'all': same_design('-', 'RMUC')}
# 12-08 review (A3): MaxSim effect per same-colour count (question level, single-game) and within each gallery size
dM = pd.Series(Y16['RMUC'] - Y16['RUC'])[D.q.values == 1]; S1d = D[D.q == 1].assign(dM=dM.values)
a3['M_by_same'] = {int(k): dict(mean=float(v.dM.mean()), n=int(len(v))) for k, v in S1d.groupby('same')}
gq_ = pd.Series(grp)[D.q.values == 1].values
a3['M_by_gallery'] = {int(gal): {GL[k]: float(S1d.dM[(S1d.gallery == gal).values & (gq_ == k)].mean()) for k in range(3)} for gal in (5, 7)}
a3['share_4plus_gallery7'] = float((S1d.gallery[gq_ == 2] == 7).mean())
OUT['F3'] = a3

(ROOT / 'data/ch8f_comp1.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding='utf-8')

# ------------------------------------------------------------------ figures
from report_fig_style import BLUE, GREY, ORANGE, AQUA, INK_2, apply_style, new_figure, save_figure, set_ylabel_cjk  # noqa: E402
apply_style()

# figure 3.1: (a) score by question size, (b) single-game score by same-colour games in the gallery
fig, (ax1, ax2) = new_figure(5.2, ncols=2)
mq = D.groupby('q').v9qt.mean()                     # per-question means (as in 3.5 and the competition report)
# 12-11: (a) as box plots of the 48 episode means per question size (q = 5 only in the 24 gallery-5 episodes), the usual
# first look at the data
emq = D.groupby(['episode', 'q']).v9qt.mean().unstack()
bp = ax1.boxplot([emq[q].dropna() for q in QS], positions=range(4), widths=0.5, patch_artist=True, whis=(0, 100), showfliers=False,   # 12-11: whiskers to min / max, as defined in the textbook
                 medianprops=dict(color=BLUE, lw=1.2), boxprops=dict(facecolor='#DCE8F7', edgecolor=BLUE, lw=0.9),
                 whiskerprops=dict(color=BLUE, lw=0.9), capprops=dict(color=BLUE, lw=0.9),
                 flierprops=dict(marker='o', ms=2.5, mfc='none', mec=BLUE, lw=0.6))
ax1.set_xticks(range(4)); ax1.set_xticklabels(QS); ax1.set_xlim(-0.5, 3.5)       # 12-11: plain box plots, no mean markers
ax1.set_xlabel('題目局數 q'); set_ylabel_cjk(ax1, '情節平均得分'); ax1.set_ylim(0.45, 0.97); ax1.set_yticks(np.arange(0.5, 0.95, 0.1))
ax1.set_title('（a）依題目局數之盒鬚圖', fontsize=9)
OUT['obs']['episode_by_q'] = {int(q): dict(sd=float(emq[q].std(ddof=1)), n=int(emq[q].notna().sum()), lo=float(emq[q].min()), hi=float(emq[q].max()))
                              for q in QS}
(ROOT / 'data/ch8f_comp1.json').write_text(json.dumps(OUT, ensure_ascii=False, indent=1), encoding='utf-8')
for gal, col, mk in ((5, ORANGE, 's'), (7, BLUE, 'o')):
    v = S1[S1.gallery == gal].groupby('same').v9qt.agg(['mean', 'count'])
    v = v[v['count'] >= 40]
    ax2.plot(v.index, v['mean'], mk + '-', color=col, ms=3.8, lw=1.1, label=f'畫廊 {gal} 局')
ax2.set_xlabel('畫廊中與題目同色的棋局數'); set_ylabel_cjk(ax2, '單局題平均得分'); ax2.set_ylim(0.25, 0.75)
ax2.legend(loc='lower right', fontsize=8); ax2.set_title('（b）單局題依同色棋局數', fontsize=9)
save_figure(fig, str(ROOT / 'render/figs/c1_fig3_1.png'))

# figure 8.1: interaction plots (two-way means averaged over the other two factors), all six pairs of R, M, U, C in a
# 2 x 3 grid (12-16; the earlier three-panel version left out U although the caption names all four evidence items).
# U x C is zero by definition (U acts on multi-game questions only, C on single-game ones), so its lines are parallel.
NM = {'R': '再戰 R', 'M': 'MaxSim M', 'U': '樞紐度 U', 'C': '對手社群 C'}
PAIRS8 = (('R', 'M'), ('R', 'U'), ('R', 'C'), ('M', 'U'), ('M', 'C'), ('U', 'C'))
fig, axs = new_figure(9.6, ncols=3, nrows=2)
for k, (ax, (a, b)) in enumerate(zip(axs.flat, PAIRS8)):
    tw = a1['two_way'][a + b]
    for j, col, mk in ((0, GREY, 'o'), (1, BLUE, 's')):
        ax.plot([0, 1], [tw[f'0{j}'], tw[f'1{j}']], mk + '-', color=col, ms=4, lw=1.2, label=f'{b} {"加入" if j else "不加入"}')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['不加入', '加入']); ax.set_xlim(-0.25, 1.25); ax.set_xlabel(NM[a])
    ax.set_ylim(0.7695, 0.7790); ax.legend(loc='upper left', fontsize=7, handlelength=1.6)
    ax.set_title(f'（{"abcdef"[k]}）{a} × {b}', fontsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f'{v:.3f}')
    if k % 3: ax.tick_params(labelleft=False)
for ax in axs[:, 0]: set_ylabel_cjk(ax, '平均得分')
fig.get_layout_engine().set(hspace=0.10)     # room between the top row's x labels and the (d)–(f) titles; same figure size
save_figure(fig, str(ROOT / 'render/figs/c1_fig8_1.png'))

# figure 8.2: (a) effects of R and M by question size (F2), (b) effects of R, M, C by same-colour group (F3).
# Dot-and-whisker in the style of figure 7.1 (12-13; replaces a line plot whose error bars overlapped): one row per
# condition, the evidence items offset within a row, horizontal 95 % t intervals, one legend below both panels.
from matplotlib.ticker import MultipleLocator
fig, (ax1, ax2) = new_figure(6.2, ncols=2)
MK8 = {'R': ('o', ORANGE), 'M': ('s', BLUE), 'C': ('^', AQUA)}
for ax, eff8, rows, keys, title, offs in (
        (ax1, a2['gain_by_q'], QS, [f'{q} 局' for q in QS], '（a）依題目局數（24 個情節）', {'R': 0.13, 'M': -0.13}),
        (ax2, {t: a3[t]['effect'] for t in 'RMC'}, GL, GL, '（b）單局題依同色棋局數（48 個情節）', {'R': 0.2, 'M': 0.0, 'C': -0.2})):
    ys = np.arange(len(rows))[::-1]
    for t, off in offs.items():
        mk, col = MK8[t]
        ax.errorbar([eff8[t][r]['mean'] for r in rows], ys + off, xerr=[eff8[t][r]['h'] for r in rows], fmt=mk, ms=4.2, color=col,
                    ecolor=col, elinewidth=1.0, capsize=2.2, label=NM[t])
    ax.axvline(0, color=GREY, lw=0.8); ax.set_yticks(ys); ax.set_yticklabels(keys); ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_title(title, fontsize=9); ax.set_xlabel('效果（加入 − 不加入）')
    ax.xaxis.set_major_formatter(lambda v, _: '0' if abs(v) < 1e-12 else f'{v:.3f}'.replace('-', '−'))
    ax.grid(axis='x', color='#e6e5e0', lw=0.6); ax.set_axisbelow(True)
ax1.xaxis.set_major_locator(MultipleLocator(0.005)); ax2.xaxis.set_major_locator(MultipleLocator(0.01))
h_, l_ = ax2.get_legend_handles_labels()
fig.legend(h_, l_, loc='lower center', ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.01))
fig.get_layout_engine().set(rect=(0, 0.07, 1, 0.93))
save_figure(fig, str(ROOT / 'render/figs/c1_fig8_2.png'))

# figure 8.3 (12-11): the usual interaction plot of the cell means, same-colour group x MaxSim (single-game questions);
# one panel, 8.5 cm wide (inserted at 8.5 cm, so the type size matches the other figures)
import matplotlib.pyplot as plt  # noqa: E402
from report_fig_style import CM  # noqa: E402
fig, ax = plt.subplots(figsize=(8.5 * CM, 4.8 * CM), constrained_layout=True)
cm_ = a3['M']['cell_means']
for j, col, mk, lab in ((0, GREY, 'o', 'MaxSim 不加入'), (1, BLUE, 's', 'MaxSim 加入')):
    ax.plot(range(3), [cm_[f'{g_}|{j}'] for g_ in GL], mk + '-', color=col, ms=4, lw=1.2, label=lab)
ax.set_xticks(range(3)); ax.set_xticklabels(GL); ax.set_xlim(-0.3, 2.3); ax.set_xlabel('畫廊中的同色棋局數')
set_ylabel_cjk(ax, '單局題平均得分'); ax.legend(loc='lower right', fontsize=7.5, handlelength=1.6)
ax.yaxis.set_major_formatter(lambda v, _: f'{v:.2f}')
save_figure(fig, str(ROOT / 'render/figs/c1_fig8_3.png'))

# ------------------------------------------------------------------ console summary
def show(a, keys):
    for k in keys:
        v = a[k]; Fs = '—' if v['F'] is None else f"{v['F']:.2f}"; ps = '—' if v['p'] is None else f"{v['p']:.3g}"
        print(f'  {k:10s} ss {v["ss"]:.3e} df {v["df"]} F {Fs} (df {v["df_err"]}) p {ps}')
print('F1 blocks ss', a1['blocks']); show(a1, ['R', 'M', 'U', 'C', 'R×M', 'R×U', 'R×C', 'M×U', 'M×C', 'U×C'])
print('  higher', {k: (round(v, 6) if isinstance(v, float) else v) for k, v in a1['higher'].items()})
print('  effects', {k: round(v['est'], 5) for k, v in eff.items()}); print('  bonf4', a1['bonf4']); print('  ms_err', a1['ms_err_range'])
print('  pooled F', a1['pooled_F'], a1['pooled_error']); print('  ofat', ofat)
print('F2'); show(a2, ['R', 'M', 'q', 'R×M', 'R×q', 'M×q', 'R×M×q']); print('  gain_by_q', json.dumps(a2['gain_by_q'], indent=0)[:900]); print('  mean_by_q', a2['mean_by_q'])
print('F3 n', a3['n_questions'], a3['min_per_episode'])
for t in ('R', 'M', 'C', 'all'):
    print(' ', t); show(a3[t], ['same', 'evid', 'same×evid']); print('   effect', {k: (round(v['mean'], 4), round(v['h'], 4)) for k, v in a3[t]['effect'].items()}, 'group', {k: round(v, 3) for k, v in a3[t]['group_mean'].items()})
print('obs', json.dumps(obs, ensure_ascii=False)[:1500])
