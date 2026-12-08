#!/usr/bin/env python3
"""Read-only analysis of shared-grasp counts; never alter the frozen experiment.

Counts across mids are occurrences, not distinct grasp IDs. Query is the unit of
aggregation. Incomplete queries appear only in the explicitly separate preview.
"""
from __future__ import annotations
import argparse
import datetime
import hashlib
import json
from pathlib import Path

METRICS = ('both_valid_mid', 'both_valid_rate', 'edge1_occurrences', 'edge2_occurrences',
           'total_edge_occurrences', 'min_shared_sum', 'mean_min_shared',
           'pair_combinations', 'mean_pair_combinations', 'initial_empty_recovered',
           'initial_empty_recovery_rate', 'initial_empty_ever_recovered',
           'initial_empty_ever_recovery_rate', 'initial_empty_recovered_then_lost',
           'initial_empty_observed_exits', 'initial_feasible_retained',
           'initial_feasible_retention_rate', 'current_executable_mid')


def dump(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    temp.replace(path)


def fraction(n, d):
    return n/d if d else None


def summarize_state(rows, initial, previous=None, ever=None):
    current = {int(r['candidate']): r for r in rows}
    original = {int(r['candidate']): r for r in initial}
    assert current.keys() == original.keys(), 'Incomplete/mismatched mid pool'
    assert all(current[c]['stable'] == original[c]['stable'] for c in current)
    assert all(len(r['counts']) == 2 and all(isinstance(n, int) and 0 <= n <= 20 for n in r['counts'])
               for r in rows)
    valid = {c for c, r in current.items() if min(r['counts']) > 0}
    valid0 = {c for c, r in original.items() if min(r['counts']) > 0}
    empty0 = set(original)-valid0
    previous = valid0 if previous is None else set(previous)
    ever = valid0 if ever is None else set(ever)
    newly_ever = valid-ever
    ever = ever | valid
    a = sum(r['counts'][0] for r in rows)
    d = sum(r['counts'][1] for r in rows)
    smallest = sum(min(r['counts']) for r in rows)
    pairs = sum(r['counts'][0]*r['counts'][1] for r in rows)
    n = len(rows)
    metrics = dict(pool_size=n, initial_empty=len(empty0), initial_feasible=len(valid0),
                   both_valid_mid=len(valid), both_valid_rate=fraction(len(valid), n),
                   edge1_occurrences=a, edge2_occurrences=d, total_edge_occurrences=a+d,
                   min_shared_sum=smallest, mean_min_shared=fraction(smallest, n),
                   pair_combinations=pairs, mean_pair_combinations=fraction(pairs, n),
                   initial_empty_recovered=len(empty0 & valid),
                   initial_empty_recovery_rate=fraction(len(empty0 & valid), len(empty0)),
                   initial_empty_ever_recovered=len(empty0 & ever),
                   initial_empty_ever_recovery_rate=fraction(len(empty0 & ever), len(empty0)),
                   initial_empty_recovered_then_lost=len((empty0 & ever)-valid),
                   initial_empty_observed_exits=len((empty0 & previous)-valid),
                   initial_feasible_retained=len(valid0 & valid),
                   initial_feasible_retention_rate=fraction(len(valid0 & valid),len(valid0)),
                   observed_entries=len(valid-previous), observed_exits=len(previous-valid),
                   newly_observed_valid=len(newly_ever),
                   current_executable_mid=sum(bool(r.get('post',{}).get('exec',False)) for r in rows))
    return metrics, valid, ever


def aggregate(rows):
    """Mean within each object, then equally weight objects; never pool candidates."""
    groups = {}
    for r in rows:
        key = (r['condition'], r['arm'], r['step'])
        groups.setdefault(key, []).append(r)
    out = []
    for (condition, arm, step), selected in sorted(groups.items()):
        objects = sorted({r['object'] for r in selected})
        values, denominators = {}, {}
        for metric in METRICS:
            obj_means = []
            for obj in objects:
                vals = [r[metric] for r in selected if r['object']==obj and r[metric] is not None]
                if vals:
                    obj_means.append(sum(vals)/len(vals))
            values[metric] = sum(obj_means)/len(obj_means) if obj_means else None
            denominators[metric] = dict(objects=len(obj_means),
                                        queries=sum(r[metric] is not None for r in selected))
        out.append(dict(condition=condition, arm=arm, step=step, queries=len(selected),
                        objects=len(objects), object_equal_means=values, denominators=denominators))
    return out


def paired(rows):
    out = []
    bykey = {(r['object'],r['pair_id'],r['condition'],r['arm'],r['step']):r for r in rows}
    for condition in ('Cold','Warm'):
        for step in sorted({r['step'] for r in rows}):
            comparisons = []
            for obj, pid, cond, arm, k in sorted(bykey):
                if cond != condition or arm != 'J' or k != step:
                    continue
                a = bykey[(obj,pid,cond,arm,k)]
                b = bykey.get((obj,pid,cond,'J0',k))
                if b is None:
                    continue
                assert a['pool_size']==b['pool_size']
                comparisons.append(dict(object=obj,pair_id=pid,condition=cond,arm='J-J0',step=k,
                    **{metric: None if a[metric] is None or b[metric] is None else a[metric]-b[metric]
                       for metric in METRICS}))
            out += aggregate(comparisons)
    return out


def analyze(root):
    root = Path(root).resolve()
    cfg = json.loads((root/'config.json').read_text())
    out = root/'shared_grasp_counts'
    out.mkdir(exist_ok=True)
    hashes = {}
    def read(path):
        raw=path.read_bytes()
        hashes[str(path.relative_to(root))]=hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    rows, modes, initial_rows = [], [], []
    for obj in cfg['objects']:
        man = read(root/obj/'manifest.json')
        for q in man['queries']['test']:
            folder=root/obj/f"q{q['pair_id']}"
            ip=folder/'initial_geometry.json'
            if not ip.exists():
                continue
            initial=read(ip)
            assert len(initial)==cfg['per_mode']*len({r['stable'] for r in initial})
            complete=(folder/'complete.json').exists()
            metric,_,_=summarize_state(initial,initial)
            initial_rows.append(dict(object=obj,pair_id=q['pair_id'],step=0,**metric))
            for condition in cfg['conditions']:
                for arm in cfg['arms']:
                    cell=folder/f'{condition}_{arm}'
                    previous=ever=None
                    mode_previous,mode_ever={},{}
                    expected_previous=0
                    for k in cfg['checkpoints']:
                        path=cell/f'checkpoint_{k:02d}'/'complete.json'
                        if not path.exists():
                            # Do not interpret uncommitted checkpoint geometry as failure.
                            continue
                        mids=read(path)
                        assert len(mids)==len(initial)
                        assert all(r['attempted_pairs']==r['expected_pairs']==r['counts'][0]*r['counts'][1]
                                   for r in mids)
                        assert expected_previous==(0 if k==cfg['checkpoints'][0] else cfg['checkpoints'][cfg['checkpoints'].index(k)-1]), 'Missing earlier checkpoint'
                        metric,previous,ever=summarize_state(mids,initial,previous,ever)
                        common=dict(object=obj,pair_id=q['pair_id'],condition=condition,arm=arm,step=k,
                                    query_complete=complete,cell_complete=(cell/'result.json').exists())
                        rows.append(dict(**common,**metric))
                        for mode in sorted({r['stable'] for r in initial}):
                            current_mode=[r for r in mids if r['stable']==mode]
                            mode_initial=[r for r in initial if r['stable']==mode]
                            metric_mode,mode_previous[mode],mode_ever[mode]=summarize_state(
                                current_mode,mode_initial,mode_previous.get(mode),mode_ever.get(mode))
                            modes.append(dict(**common,stable=mode,**metric_mode))
                        expected_previous=k
    committed=[r for r in rows if r['query_complete']]
    preview=[r for r in rows if not r['query_complete']]
    report=dict(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                analysis_kind='supplementary_descriptive_counts',
                definitions=dict(both_valid_mid='count of mids with both |A|>0 and |D|>0',
                    min_shared_sum='sum over mids of min(|A|,|D|)',
                    pair_combinations='sum over mids of |A|*|D|; indexed by mid, not unique global IDs',
                    total_edge_occurrences='sum over mids of |A|+|D|, including one-sided mids',
                    recovery='initially min=0 mids with min>0 at the given checkpoint',
                    observed_exits='feasible at previous observed checkpoint, infeasible now',
                    caveat='Checkpoint observations do not prove feasibility between checkpoints; more combinations do not prove executable paths.'),
                completed_queries=len({(r['object'],r['pair_id']) for r in committed}),
                committed=aggregate(committed), J_minus_J0=paired(committed),
                preview=aggregate(preview))
    dump(out/'summary.json',report)
    dump(out/'rows.json',rows)
    dump(out/'by_mode.json',modes)
    dump(out/'initial.json',initial_rows)
    dump(out/'provenance.json',dict(analyzer=str(Path(__file__).resolve()),
        analyzer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        config_sha256=hashlib.sha256((root/'config.json').read_bytes()).hexdigest(),
        inputs=hashes))
    lines=['# Shared-grasp 数量补充统计','',
           '独立读取原日志；不改变已冻结的优化、规划和结果。完整查询与在途预览分开。',
           '跨mid数量是出现次数，抓取组合数按(mid,g1,g2)计，不是不同抓取ID的数量。',
           '观察第0/5/10/15/20步，不能据此声称两检查点之间从不退出可行区域。','',
           '|物体/查询|启动|方法|步数|双边有效mid|Σmin|Σ抓取对|初始无shared恢复|有效轨迹mid|',
           '|---|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        label=f"{r['object']}/q{r['pair_id']}"+('（在途）' if not r['query_complete'] else '')
        lines.append(f"|{label}|{r['condition']}|{r['arm']}|{r['step']}|{r['both_valid_mid']}/{r['pool_size']}|{r['min_shared_sum']}|{r['pair_combinations']}|{r['initial_empty_recovered']}/{r['initial_empty']}|{r['current_executable_mid']}|")
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    a=parser.parse_args()
    report=analyze(a.root)
    print(json.dumps(dict(completed_queries=report['completed_queries'],output=str(a.root/'shared_grasp_counts')),ensure_ascii=False))
