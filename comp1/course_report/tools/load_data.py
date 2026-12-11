"""Build the two long tables used by the course analyses.  Read-only on the competition folders; writes only to ../data.

comp1 -> data/comp1_long.csv.gz
  one row per validation question (4 sets x 12 episodes x 400 = 19,200): set, pool, ep (episode index in the pool), episode
  (set|pool|ep), q (question games), gallery (gallery games of the target), same (same-colour gallery games, q = 1 only, else -1),
  cluster (pool:target, the clustering used by the competition's CIs, shared across sets), and the per-question score of each
  of the 14 saved recipes.  The join follows Go Competition/scripts/report_fig_data_20261126_v1.py.
  Check: the set means equal runs/final_eval_20261123_v1/RESULT.json.

comp2 -> data/comp2_scores.npz + data/comp2_members.csv
  every saved member (OOF part) of the v10 family folders below, scored per question with expected-score decoding of its fused
  OOF posterior; plus 'final' = the 91-member geometric mean of the submitted file (v10x union91, groups as blend_groups.ps1) and
  'd64' = the previous-generation system.  Member factors are parsed from the part names.
  Check: each member's rank-balanced mean equals oof_mean.fitted2 of its _VALIDATION.json.
"""
import json, math, os, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
# the competition folders (their runs/ and submissions/ outputs are not in git); override with AICUP_COMP1_DIR / AICUP_COMP2_DIR
G1 = Path(os.environ.get('AICUP_COMP1_DIR', 'D:/side project/ai cup/Go Competition'))
G2 = Path(os.environ.get('AICUP_COMP2_DIR', 'D:/side project/ai cup/Go Competition 2'))

# ---------------------------------------------------------------- comp1
EPI = {'old_v3': 'runs/suppsplit_20261115_v2', 'mirror1': 'runs/mirrorval_20261121_v1',
       'mirror2': 'runs/mirrorval2_20261122_v1', 'mirror3': 'runs/mirrorval3_20261123_v1'}
RECIPES = ['pair_m39_only', 'v9ft', 'v9ht', 'v9it', 'v9kt', 'v9lt', 'v9mt', 'v9ot', 'v9pt', 'v9qt', 'v9qt_m40',
           'v9qt_noMaxSim', 'v9qt_noRematch', 'v9s']


def comp1():
    pq = np.load(G1 / 'runs/final_eval_20261123_v1/per_question.npz')
    black = np.load(G1 / 'runs/suppsplit_20261115_v1/heademb_b3.npz')['black']
    res = json.loads((G1 / 'runs/final_eval_20261123_v1/RESULT.json').read_text(encoding='utf-8'))
    frames = []
    for s, rel in EPI.items():
        E = json.loads((G1 / rel / 'EPISODES.json').read_text(encoding='utf-8'))
        Q = pq[f'{s}|Q']; rows = []; i = 0
        for pool in sorted(E):
            for r, ep in enumerate(E[pool]):
                sup = ep['supports']
                for z in ep['questions']:
                    assert z['q'] == Q[i], (s, pool, r, i)
                    g = sup[z['target']]; qb = black[z['indices']]
                    same = int(sum(black[x] == qb[0] for x in g)) if z['q'] == 1 else -1
                    rows.append((s, pool, r, f'{s}|{pool}|{r}', int(z['q']), len(g), same, f'{pool}:{z["target"]}'))
                    i += 1
        assert i == len(Q)
        f = pd.DataFrame(rows, columns=['set', 'pool', 'ep', 'episode', 'q', 'gallery', 'same', 'cluster'])
        for n in RECIPES:
            f[n] = pq[f'{s}|{n}']
            ref = res['rows'][n]['score'][s]
            assert abs(f[n].mean() - ref) < 1e-12, (s, n, f[n].mean(), ref)
        frames.append(f)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(DATA / 'comp1_long.csv.gz', index=False)
    print('comp1', out.shape, 'episodes', out.episode.nunique(), 'clusters', out.cluster.nunique(),
          'set means match RESULT.json')


# ---------------------------------------------------------------- comp2
SUB = G2 / 'submissions'
FOLDERS = {'v10p_ft': 'identity_fusion_20261119_v10p_ft', 'v10u_prof': 'identity_fusion_20261120_v10u_prof',
           'v10m_hedge': 'identity_fusion_20261119_v10m_hedge', 'v10i_prior': 'identity_fusion_20261118_v10i_prior',
           'v10x_rank1': 'identity_fusion_20261120_v10x_rank1'}
P5 = ['p8', 'p10', 'pt1', 'pf6a', 'pgate']
E1 = math.exp(-1)
K = np.array([[1 if i == j else (E1 if abs(i - j) == 1 else 0) for j in range(10)] for i in range(10)])


def decode(P):
    return (P @ K).argmax(1)


def rank_balanced(score, y, G):
    return float(np.mean([np.mean([score[(G == g) & (y == r)].mean() for r in range(10)]) for g in (5, 10, 15, 20)]))


def factors(folder, name):
    """Factor levels of a part from its folder and name (go_rank_ prefix removed)."""
    f = dict(folder=folder, part=name, token='', gate=0, ridge=0, count=0, seed=0, setting='', source='')
    if folder in ('v10p_ft', 'v10u_prof'):
        m = re.fullmatch(r'q([a-n])([cgr]*)(?:_s(\d))?', name); assert m, name
        f['token'] = m.group(1); fl = m.group(2)
        f['count'] = int('c' in fl); f['gate'] = int('g' in fl); f['ridge'] = int('r' in fl); f['seed'] = int(m.group(3) or 0)
    elif folder == 'v10m_hedge':
        m = re.fullmatch(r'(\w+?)_rg_s(\d)', name); assert m, name
        f['setting'] = m.group(1); f['ridge'] = 1; f['seed'] = int(m.group(2))
    elif folder == 'v10i_prior':
        f['setting'] = name; f['source'] = 'none'
    elif folder == 'v10x_rank1':
        a, s = name.split('_', 1); f['setting'] = s; f['source'] = a
    return f


def final_members():
    """The 91 parts of the submitted file: new+rg3+fbf+fhf+fmf+fnf+rt+fbc+fhc+fmc+fnc+r1 (blend_groups.ps1)."""
    sx = ['', '_s1', '_s2']; m = []
    m += [('v10i_prior', p) for p in P5]
    m += [('v10m_hedge', f'{p}_rg_s{sd}') for sd in range(3) for p in P5]
    for q in 'bhmn': m += [('v10p_ft', n) for s in sx for n in (f'q{q}{s}', f'q{q}g{s}')]
    m += [('v10p_ft', n) for q in 'bhmn' for n in (f'q{q}r', f'q{q}gr')]
    for q in 'bhmn': m += [('v10u_prof', n) for s in sx for n in (f'q{q}c{s}', f'q{q}cg{s}')]
    m += [('v10x_rank1', f'{a}_{p}') for a in ('B', 'C', 'C0') for p in P5]
    assert len(m) == 91 and len(set(m)) == 91
    return m


def comp2():
    parts = []
    for key, d in FOLDERS.items():
        for f in sorted((SUB / d / 'parts').glob('go_rank_*_OOF_posteriors.npz')):
            parts.append((key, f.name[len('go_rank_'):-len('_OOF_posteriors.npz')], f))
    base = None; scores = []; answers = []; logs = {}; rows = []
    for key, name, f in parts:
        z = np.load(f, allow_pickle=True)
        if base is None:
            base = {k: z[k] for k in ('question', 'player_id', 'y', 'G', 'fold')}
            d64 = z['d64']
        assert (z['question'] == base['question']).all() and (z['y'] == base['y']).all(), name
        P = z['fused']; a = decode(P); s = K[a, base['y']]
        rb = rank_balanced(s, base['y'], base['G'])
        v = json.loads(f.with_name(f.name.replace('_OOF_posteriors.npz', '_VALIDATION.json')).read_text(encoding='utf-8'))
        assert abs(rb - v['oof_mean']['fitted2']) < 1e-9, (name, rb, v['oof_mean']['fitted2'])
        assert np.allclose(z['d64'], d64), name
        logs[(key, name)] = np.log(np.clip(P, 1e-12, 1))
        scores.append(s); answers.append(a); rows.append({**factors(key, name), 'score_rb': rb})
    # final submitted blend and the previous-generation system
    L = np.mean([logs[m] for m in final_members()], 0); Pf = np.exp(L - L.max(1, keepdims=True)); Pf /= Pf.sum(1, keepdims=True)
    for name, P in (('final', Pf), ('d64', d64)):
        a = decode(P); s = K[a, base['y']]; scores.append(s); answers.append(a)
        rows.append({**factors('', name), 'folder': name, 'part': name, 'score_rb': rank_balanced(s, base['y'], base['G'])})
    mem = pd.DataFrame(rows)
    fin = set(final_members()); mem['in_final'] = [int((r.folder, r.part) in fin) for r in mem.itertuples()]
    mem.to_csv(DATA / 'comp2_members.csv', index=False)
    np.savez_compressed(DATA / 'comp2_scores.npz', **base, score=np.array(scores, dtype=np.float32),
                        answer=np.array(answers, dtype=np.int8), member=mem.folder.str.cat(mem.part, sep='/').to_numpy())
    print('comp2 members', len(mem), 'questions', len(base['y']), 'players', len(set(base['player_id'])),
          'all members match _VALIDATION.json fitted2;', 'final', round(mem.score_rb.iloc[-2], 5), 'd64', round(mem.score_rb.iloc[-1], 5))


if __name__ == '__main__':
    DATA.mkdir(exist_ok=True)
    comp1()
    comp2()
