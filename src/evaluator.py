# -*- coding: utf-8 -*-
"""评估器：在给定题目集合上运行指定方法，收集逐题结果并汇总。

逐题结果字段与项目总提示词要求对齐：
方法编号、题目 ID、是否成功、NFE、解码轮数、最终棋盘、违规情况、运行时间。
"""
import time
from typing import Dict, List, Sequence

from decoding_strategies import decode


def run_method_on_puzzles(predictor, puzzles: List[dict], method: str,
                          k: int = 1, seed: int = 42,
                          max_rounds: int = 200) -> List[dict]:
    """在题目列表上顺序运行某方法（单线程，CPU 环境不并行）。"""
    results = []
    for p in puzzles:
        r = decode(predictor, p["puzzle_list"], method, k=k,
                   seed=seed, max_rounds=max_rounds)
        r["puzzle_id"] = p["id"]
        r["group"] = p.get("group", "unknown")
        results.append(r)
    return results


def summarize(results: List[dict]) -> Dict:
    """把逐题结果汇总成指标表。"""
    n = len(results)
    if n == 0:
        return {}
    succ = [r for r in results if r["success"]]
    return {
        "n_puzzles": n,
        "success_rate": len(succ) / n,
        "avg_nfe": sum(r["nfe"] for r in results) / n,
        "avg_rounds": sum(r["rounds"] for r in results) / n,
        "avg_elapsed_sec": sum(r["elapsed_sec"] for r in results) / n,
        "total_violations": sum(r["violations"]["total_conflicts"] for r in results),
        "n_failed": n - len(succ),
        "fail_reasons": _count_reasons([r for r in results if not r["success"]]),
    }


def _count_reasons(failed: List[dict]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for r in failed:
        reason = r.get("fail_reason") or "求解失败（未记录原因）"
        counts[reason] = counts.get(reason, 0) + 1
    return counts
