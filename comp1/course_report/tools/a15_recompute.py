"""A15: complete the 2^4 factorial of the four added evidence terms on the m39 pair fusion, using the competition's own scoring
(final_eval_20261123_v1.per_question: q1 raw, Sinkhorn among q >= 2, temperatures fitted on the other pool of the same set).
Read-only on the competition folders: only the episode score files are loaded (mirror_val_20261121_v1.load); nothing is written
there.  Output: data/a15_per_question.npz with keys 'set|combo' (combo = letters of the terms present, '-' for none) and 'set|Q'.
Check: the 6 combinations saved by the competition (per_question.npz) are reproduced exactly.
Run with the competition's environment:  "Go Competition\\.venv\\Scripts\\python.exe" tools/a15_recompute.py
"""
import itertools, os, sys, time
from pathlib import Path
import numpy as np

COMP = Path(os.environ.get('AICUP_COMP1_DIR', r'D:\side project\ai cup\Go Competition'))   # the competition folder
sys.path.insert(0, str(COMP / 'scripts'))
import final_eval_20261123_v1 as fe  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / 'data/a15_per_question.npz'
TERMS = {'R': "+.5*np.tanh(V('ro_o5')/5)", 'M': "+.3*V('ms_mv17')", 'U': "+.1*V('hgm_top30')", 'G': "+.1*V('og5q1_cos')"}
SAVED = {'RMUG': 'v9qt', 'RMU': 'v9mt', 'RM': 'v9kt', 'MUG': 'v9qt_noRematch', 'RUG': 'v9qt_noMaxSim', '-': 'pair_m39_only'}


def main():
    saved = np.load(COMP / 'runs/final_eval_20261123_v1/per_question.npz')
    combos = [''.join(t for t, on in zip('RMUG', bits) if on) or '-' for bits in itertools.product((0, 1), repeat=4)]
    res = {}
    with threadpool_limits(limits=6):
        for name in fe.RUNS:
            t0 = time.time(); run, eps = fe.episodes(name); data = fe.mv.load(run, eps)
            for c in combos:
                expr = "V('pair_m39')" + ''.join(TERMS[t] for t in c if t != '-')
                s = fe.per_question(data, expr); res[f'{name}|{c}'] = s
                if c in SAVED:
                    ref = saved[f'{name}|{SAVED[c]}']; assert np.array_equal(s, ref), (name, c, float(np.abs(s - ref).max()))
            res[f'{name}|Q'] = saved[f'{name}|Q']
            print(name, 'done in', round(time.time() - t0), 's; the 6 saved combinations reproduce exactly', flush=True)
    np.savez(OUT, **res); print('saved', OUT, len(combos), 'combinations')


if __name__ == '__main__':
    main()
