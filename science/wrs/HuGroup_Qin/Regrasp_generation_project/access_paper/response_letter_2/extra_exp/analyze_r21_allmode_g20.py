#!/usr/bin/env python3
"""Summarize committed queries only; keep incomplete coverage and failures visible."""
import argparse
import json
from pathlib import Path
import numpy as np
import run_r21_allmode_g20 as G


def analyze(root):
    root = Path(root)
    cells, incomplete_cells, coverage, seed_fates = [], [], [], []
    completed_queries, qualified_queries, warm_failed, ineligible = 0, 0, 0, []
    for obj in G.OBJECTS:
        for folder in sorted((root / obj).glob('q*')):
            if not folder.is_dir():
                continue
            complete = (folder / 'complete.json').exists()
            if complete:
                completed_queries += 1
            qp = folder / 'qualification.json'
            if not qp.exists():
                continue
            qual = json.loads(qp.read_text())
            if not qual['qualified']:
                ineligible.append(dict(object=obj, query=folder.name, **qual))
                continue
            if complete:
                qualified_queries += 1
            warm_failed += int((folder / 'warm_initialization_failed.json').exists())
            init_path = folder / 'initial_geometry.json'
            init = json.loads(init_path.read_text()) if init_path.exists() else []
            for cell in sorted(folder.glob('*_*/result.json')):
                row = json.loads(cell.read_text())
                (cells if complete else incomplete_cells).append(row)
                for cp in sorted(cell.parent.glob('checkpoint_*/complete.json')):
                    mids = json.loads(cp.read_text())
                    bymode = {}
                    for mid in mids:
                        assert mid['attempted_pairs'] == mid['expected_pairs']
                        m = bymode.setdefault(mid['stable'], dict(checked=0, pairs=0, executable=0))
                        m['checked'] += 1
                        m['pairs'] += mid['attempted_pairs']
                        m['executable'] += int(mid['post']['exec'])
                        if init and min(init[mid['candidate']]['counts']) == 0:
                            seed_fates.append(dict(object=obj, pair_id=row['pair_id'], condition=row['condition'],
                                                   arm=row['arm'], step=mid['step'], candidate=mid['candidate'],
                                                   entered_shared=min(mid['counts']) > 0,
                                                   executable=mid['post']['exec']))
                    coverage.append(dict(object=obj, pair_id=row['pair_id'], condition=row['condition'],
                                         arm=row['arm'], step=mids[0]['step'], mode_counts=bymode,
                                         mids=len(mids), grasp_switches=sum(m['grasp_switch'] for m in mids),
                                         planning_seconds=sum(m['planning_seconds'] for m in mids),
                                         calls={k:sum(m['calls'][k] for m in mids) for k in ('ik', 'rrt')}))
    table = []
    for condition in ('Cold', 'Warm'):
        for arm in G.ARMS:
            rows = [r for r in cells if r['condition'] == condition and r['arm'] == arm]
            by_object = [[r for r in rows if r['object'] == obj] for obj in G.OBJECTS]
            by_object = [r for r in by_object if r]
            rate = lambda key: None if not by_object else float(np.mean([np.mean([r[key] for r in rr]) for rr in by_object]))
            lengths = [r['final_length'] for r in rows if r['final_exec']]
            table.append(dict(condition=condition, arm=arm, queries=len(rows), objects=len(by_object),
                              first_found=sum(r['first_found'] for r in rows),
                              final_exec=sum(r['final_exec'] for r in rows),
                              object_equal_final_rate=rate('final_exec'),
                              object_equal_first_rate=rate('first_found'),
                              mean_success_length=None if not lengths else float(np.mean(lengths))))
    paired = []
    for condition in ('Cold', 'Warm'):
        for other in ('C', 'R', 'J0'):
            a = {(r['object'],r['pair_id']):r for r in cells if r['condition']==condition and r['arm']=='J'}
            b = {(r['object'],r['pair_id']):r for r in cells if r['condition']==condition and r['arm']==other}
            keys = sorted(a.keys() & b.keys())
            both = [k for k in keys if a[k]['final_exec'] and b[k]['final_exec']]
            paired.append(dict(condition=condition, comparison=f'J-{other}', queries=len(keys),
                               J_only=sum(a[k]['final_exec'] and not b[k]['final_exec'] for k in keys),
                               other_only=sum(b[k]['final_exec'] and not a[k]['final_exec'] for k in keys),
                               common_success=len(both),
                               J_minus_other_length=None if not both else float(np.mean(
                                   [a[k]['final_length']-b[k]['final_length'] for k in both]))))
    result = dict(status='complete' if (root/'job_status.json').exists() and
                  json.loads((root/'job_status.json').read_text())['state']=='complete' else 'in_progress',
                  completed_queries=completed_queries, qualified_queries=qualified_queries,
                  warm_initialization_failed=warm_failed, ineligible=ineligible, table=table,
                  paired=paired, committed_cells=len(cells), pending_query_cells=len(incomplete_cells))
    G.dump(root/'analysis.json', result)
    G.dump(root/'cells.json', cells)
    G.dump(root/'coverage.json', coverage)
    G.dump(root/'initial_empty_seed_fates.json', seed_fates)
    lines = ['# 八组全模式实验进度', '',
             f"状态：{result['status']}；完整提交查询 {completed_queries}；合格 {qualified_queries}；Warm准备失败 {warm_failed}。", '',
             '只汇总完整查询；中断或未完成查询不按失败计。结果尚未完成时不得据此给出总体贡献结论。', '',
             '|启动|方法|查询数|首次有路径|最终可执行|', '|---|---|---:|---:|---:|']
    lines += [f"|{r['condition']}|{r['arm']}|{r['queries']}|{r['first_found']}|{r['final_exec']}|" for r in table]
    (root/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    analyze(p.parse_args().root)
