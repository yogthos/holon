"""Run and verify the short-term skill study. See docs/SHORT-TERM-SKILLS.md."""
import argparse
import csv
import json
import math
import random
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parents[2]
DOOM = ROOT / 'demos/doom'
TRANSFER = ('basic', 'basic_pixels', 'basic_pixels_randproj', 'defend_the_center')
CONFIRM = ('basic', 'defend_the_center')
POOLS = (361, 371, 381)
COMBAT = TRANSFER + ('basic_pixels_conv', 'basic_pixels_nopool')
BUDGETS = [('t1', 6000), ('t2', 3200), ('health', 1200), ('ammo', 1200),
           ('t4', 400), ('t4', 4000), ('t5', 700), ('t6', 1200), ('t6b', 1200),
           ('t7', 1800), ('t8', 700), ('priorities', 120)]
SIDES = ('left', 'center', 'right')


def check(condition, *details):
    if not condition:
        raise ValueError(details)


def write(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w', newline='') as file:
        writer = csv.DictWriter(file, fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(args, stage, seed, dest, *extra):
    if args.reuse:
        check(dest.is_file(), dest)
        return
    if stage == 'goals':
        cwd, cmd = ROOT, ['-A:test', '-m', 'holon.agent.skill-priorities']
    elif stage in ('toys', 'priorities'):
        cwd, cmd = ROOT, ['-A:test', '-m', 'holon.agent.skill-report', stage]
    else:
        cwd, cmd = DOOM, ['-A:adaptive', '-m', 'doom.skill-report', stage]
    subprocess.run(['jolt', *cmd, str(seed), dest, *extra], cwd=cwd, check=True)


def interval(diffs):
    # Reuse the same draws across comparisons of the same player cohort.
    rng = random.Random(20261219)
    draws = sorted(fmean(rng.choices(diffs, k=len(diffs))) for _ in range(10000))
    return {'difference': fmean(diffs), 'low': draws[249], 'high': draws[9749]}


def summarize(rows, metrics):
    groups = defaultdict(dict)
    for row in rows:
        for metric in metrics:
            if metric in row:
                key = (row['stage'], row['task'], row['budget'], metric)
                arms = groups[key]
                values = arms.setdefault(row['method'], {})
                check(row['seed'] not in values and math.isfinite(row[metric]), row)
                values[row['seed']] = row[metric]
    means, effects = [], []
    for (stage, task, budget, metric), arms in groups.items():
        for method, values in arms.items():
            label = dict(stage=stage, task=task, budget=budget, metric=metric, method=method)
            means.append(dict(**label, n=len(values), mean=fmean(values.values())))
            refs = ['none'] if method != 'none' else []
            if method in ('calibrated', 'combined'):
                refs.append('fast-adaptive')
            if method == 'combined':
                refs.append('bayes')
            for ref in refs:
                check(values.keys() == arms[ref].keys(), label)
                diffs = [v - arms[ref][s] for s, v in values.items()]
                effects.append(dict(**label, reference=ref, **interval(diffs)))
    return means, effects


def study(args):
    rows, switches = [], []
    for seed in range(301, 341):
        follow = seed >= 321
        stage = 'followup' if follow else 'screen'
        methods = ['none', 'fast-adaptive', 'now', 'lags', 'calibrated' if follow else 'event']
        data = []
        for name in ('toys', 'priorities'):
            data.extend(json.loads((args.raw / f'{name}-{seed}.json').read_text()))
        expected = {(task, n, m) for task, n in BUDGETS for m in methods}
        if follow:
            goals = json.loads((args.raw / f'goals-{seed}.json').read_text())
            a, b, c = goals['choices']
            check(all(i in (0, 1) for i in (a, b, c)), goals)
            switches.append(dict(seed=seed, health=a, ammo=b, health_again=c))
            data.extend(goals['rows'])
            expected.update(('priorities', 120, m) for m in ('bayes', 'combined'))
        for row in data:
            row.pop('cuts', None)
            row.pop('alarms', None)
            task, budget, method = row['task'], row['budget'], row['method']
            expected.remove((task, budget, method))
            check(row['seed'] == seed, row)
            if method == 'calibrated':
                check(row['delay'] in range(8), row)
            if task == 'priorities':
                check(all(math.isfinite(row[k]) for k in ('pre-return', 'post-return')), row)
                rates = ['pre-critical', 'post-critical']
            elif task == 't4':
                check(0 <= row['mistakes'] <= 1200, row)
                rates = ['before', 'early', 'late']
            else:
                rates = ['initial', 'late']
                if task == 't5':
                    rates.extend(['initial-need', 'late-need'])
                if task in ('t6', 't6b'):
                    rates.append('late-empty')
            check(all(0 <= row[k] <= 1 for k in rates), row)
            rows.append(dict(stage=stage, **row))
        check(not expected, seed, expected)
    metrics = ['initial', 'late', 'before', 'early', 'mistakes', 'initial-need', 'late-need',
               'late-empty', 'pre-return', 'post-return', 'pre-critical', 'post-critical']
    means, effects = summarize(rows, metrics)
    write(args.out / 'seeds.csv', rows)
    write(args.out / 'summary.csv', means)
    write(args.out / 'effects.csv', effects)
    write(args.out / 'switches.csv', switches)


def verify_health(args):
    data = json.loads((args.raw / 'health.json').read_text())
    with (DOOM / 'results/futures/recovery.csv').open() as src:
        old = {(r['side'], int(r['move'])): r for r in csv.DictReader(src)
               if r['source'] == 'original'}
    rows = []
    for i, side in enumerate(SIDES):
        best = max(range(6), key=lambda a: float(old[side, a]['fraction']))
        check(best == data['moves'][side], side, data)
        for a in range(6):
            n, rate = data['counts'][6*i+a], data['means'][6*i+a]
            ref = old[side, a]
            check(n == int(ref['observations']) and abs(rate - float(ref['fraction'])) < 1e-10, ref)
            rows.append(dict(side=side, action=a, n=n, rate=rate, selected=int(a == best)))
    write(args.out / 'health.csv', rows)


def combat(args):
    games, policies, results = [], [], []
    for task in COMBAT:
        stages = [('individual', 341, 12000, None)]
        if task in TRANSFER:
            stages.append(('transfer', 351, 18000, 341))
        if task in CONFIRM:
            stages.extend((f'confirm-{s}', s + 30, 27000, s) for s in POOLS)
        for stage, first, offset, start in stages:
            methods = ('skill',)
            if start:
                methods = ('pooled', 'timed')
                suffix = '' if start == 341 else f'-{start}'
                pool = json.loads((args.raw / f'pool-{task}{suffix}.json').read_text())
                check(pool['task'] == task and pool['delay'] in range(8)
                      and pool.get('start', 341) == start, pool)
                for m in methods:
                    policies.append(dict(task=task, method=m, seed=f'{start}-{start+9}',
                                         delay=pool['delay'] if m == 'timed' else '',
                                         **pool['moves'][m], observations=sum(pool['counts'])))
                if start in POOLS:
                    methods += ('scrambled',)
            for seed in range(first, first + 10):
                data = json.loads((args.raw / f'{task}-{seed}.json').read_text())
                check((data['seed'], data['task'], len(data['games'])) == (seed, task, 10), seed)
                if not start:
                    policies.append(dict(task=task, method='skill', seed=seed, delay='',
                                         **data['moves'], observations=sum(data['counts'])))
                for m in methods:
                    paired = []
                    for i, game in enumerate(data['games']):
                        check(game['spawn'] == offset + seed + i * 1000003, game)
                        base, alt = game['base'], game['variants'][m].copy()
                        change = alt.pop('change')
                        for arm in (base, alt):
                            check(arm['assisted'] == arm['bonus'] == 0, arm)
                            check(arm['hit'] == (arm['score'] >= (2 if task == 'defend_the_center' else 0)), arm)
                        check(change or base == alt, game)
                        paired.append(dict(stage=stage, task=task, method=m, seed=seed, spawn=game['spawn'],
                                           base=base['score'], score=alt['score'], base_met=int(base['hit']),
                                           met=int(alt['hit']), changed=int(bool(change))))
                    games.extend(paired)
                    results.append(dict(stage=stage, task=task, method=m, seed=seed,
                                        **{k: fmean(g[k] for g in paired)
                                           for k in ('base', 'score', 'base_met', 'met', 'changed')}))
    summary = []
    def key(row):
        return row['stage'], row['task'], row['method']

    for group in dict.fromkeys(map(key, results)):
        stage, task, method = group
        players = [r for r in results if key(r) == group]
        check(len(players) == 10, players)
        for metric, base in [('score', 'base'), ('met', 'base_met')]:
            summary.append(dict(stage=stage, task=task, method=method, metric=metric,
                                base=fmean(r[base] for r in players),
                                mean=fmean(r[metric] for r in players),
                                changed=fmean(r['changed'] for r in players),
                                **interval([r[metric] - r[base] for r in players])))
    write(args.out / 'combat-games.csv', games)
    write(args.out / 'combat-policies.csv', policies)
    write(args.out / 'combat.csv', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--reuse', action='store_true', help='validate and aggregate existing runs')
    parser.add_argument('--health', type=Path, help='also replay the original futures training logs')
    parser.add_argument('--no-doom', action='store_true', help='only run the non-Doom studies')
    args = parser.parse_args()
    args.raw = args.raw.resolve()
    for path in (args.raw, args.out):
        path.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        def batch(jobs):
            for future in [executor.submit(run, args, *job) for job in jobs]:
                future.result()

        batch((name, s, args.raw / f'{name}-{s}.json')
              for name in ('toys', 'priorities', 'goals')
              for s in range(321 if name == 'goals' else 301, 341))
        study(args)
        if args.no_doom:
            return
        if args.health:
            run(args, 'health', args.health.resolve(), args.raw / 'health.json')
            verify_health(args)
        batch((task, s, args.raw / f'{task}-{s}.json') for task in COMBAT for s in range(341, 351))
        batch(('pool', task, args.raw / f'pool-{task}.json') for task in TRANSFER)
        batch((task, s, args.raw / f'{task}-{s}.json', args.raw / f'pool-{task}.json')
              for task in TRANSFER for s in range(351, 361))
        batch(('pool', task, args.raw / f'pool-{task}-{start}.json', str(start))
              for task in CONFIRM for start in POOLS)
        batch((task, s, args.raw / f'{task}-{s}.json', args.raw / f'pool-{task}-{start}.json')
              for task in CONFIRM for start in POOLS for s in range(start + 30, start + 40))
        combat(args)


if __name__ == '__main__':
    main()
