"""Every set of single decisions with three trainings, on archived CRC packet traces.

Use the same seven tuning prices and cost convention as the single-seed
search in policy.py. Each training uses its own all-gates delivery target.
Write a separate CSV, never overwrite the paper's original all_sets.csv.
"""
from itertools import combinations
from pathlib import Path
import argparse
import glob
import numpy as np
import pandas as pd


def matched(points, target, hull):
    """Return the cost on the efficient frontier, or NaN outside support."""
    x, y = hull(*np.asarray(points).T)
    if not x.min() <= target <= x.max():
        return np.nan
    return float(np.interp(target, x, y))


def rank(rows):
    """Compare only configurations with all 12 matched channel-seed pairs."""
    keys = ['receiver', 'places', 'number']
    if rows.duplicated(keys + ['channel', 'seed']).any():
        raise ValueError('duplicate channel-seed pair')
    ok = rows.groupby(keys).filter(
        lambda x: len(x) == 12 and x.channel.nunique() == 4
        and set(x.seed) == {0, 1, 2} and x.covered.all()
        and x[['saved', 'fewer']].notna().all().all())
    return (ok.groupby(keys, as_index=False)[['saved', 'fewer']].mean()
            .sort_values(['receiver', 'number', 'saved'], ascending=[True, True, False]))


def run(w, folder, pattern):
    # Defer receiver dependencies so ranking and coverage can be tested alone.
    from policy import (NQ, PLACE, TRAIN, LO, MU, mod, nets, tune, only, load,
                        data, out, hull, crc)
    channels = {'rc': ['TDL-A30', 'TDL-B100', 'TDL-C300', 'robot1'],
                'nb': ['EPA', 'ETU', 'EVA', 'robot1']}[w]
    paths = {c: sorted(glob.glob(pattern.format(w=w, c=c))) for c in channels}
    all_files = [Path(f).resolve() for fs in paths.values() for f in fs]
    if any(not fs for fs in paths.values()) or len(set(all_files)) != len(all_files):
        raise ValueError('provide separate nonempty CRC test files per channel')
    tune_files = [folder / f'thr_{w}_{c}.npz' for c in TRAIN[w]]
    if set(all_files).intersection(f.resolve() for f in tune_files):
        raise ValueError('threshold files must be separate from test files')
    validation = data(w, load(tune_files)[0])
    models = nets(folder, w)
    subsets = [k for size in range(1, NQ[w])
               for k in combinations(range(NQ[w]), size)]
    for seed, net in enumerate(models):
        scores = mod[w].scores(net, validation)
        thresholds = {k: tune(w, only(scores, k), validation, MU[w][:7], 0, 16)
                      for k in subsets}
        for channel in channels:
            blocks = []
            for f in paths[channel]:
                with np.load(f) as z:
                    blocks.append(z['o'])
            raw = np.concatenate(blocks)
            if len(raw) != {'rc': 40000, 'nb': 60000}[w] or raw[:, 0 if w == 'rc' else 13].max() <= 1:
                raise ValueError(f'{channel}: expected complete real-CRC test traces')
            seen, _, false = crc.views(w, raw)
            d, bad = data(w, seen), false.any(1)
            s = mod[w].scores(net, d)

            def point(features, thresholds):
                good, cycles = out(w, d, features, thresholds, 0, 0)
                return (good & ~bad).mean(), cycles.mean()

            full = point(s, [LO] * NQ[w])
            target, cost = point(s, net['T'][net['main']])
            for k in subsets:
                reduced = only(s, k)
                points = [point(reduced, t) for t in thresholds[k]] + [full]
                y = matched(points, target, hull)
                places = ''.join(map(str, sorted(PLACE[w][j] for j in k)))
                yield dict(receiver=w, channel=channel, seed=seed, places=places,
                           number=len(k), delivery=target, covered=np.isfinite(y),
                           saved=1 - y / full[1], fewer=1 - cost / y)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('receiver', choices=['rc', 'nb'])
    p.add_argument('folder', type=Path, help='trained selectors and threshold packets')
    p.add_argument('pattern', help='glob with {w} and {c} for CRC packet files')
    p.add_argument('destination', type=Path)
    args = p.parse_args()
    rows = pd.DataFrame(run(args.receiver, args.folder, args.pattern))
    args.destination.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.destination / f'subsets_{args.receiver}_seeds.csv', index=False)
    rank(rows).to_csv(args.destination / f'subsets_{args.receiver}_matched.csv', index=False)
