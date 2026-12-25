# -*- coding: utf-8 -*-
"""阶段五正式实验：90 道题 x 14 种设置 = 1260 条记录。

运行矩阵（每题）:
  第一部分: M0-M7, 统一 k=1         (8 条)
  第二部分: M6/M7 x k=2/4/8         (6 条；k=1 不重复运行)
去重说明: 阶段四曾把 M6/M7 k=1 跑了两遍，本脚本每个 (题, 方法, k) 只运行一次。

统计:
  - Wilson 95% 置信区间（成功率）
  - M6/M7 同题配对 McNemar 精确检验（按 k 分组）
  - 配对 Bootstrap（10000 次重抽样，固定种子）估计成功率差的 95% CI

输出:
  results/raw/phase5_formal.json
  results/tables/phase5_summary.csv
  results/tables/phase5_by_density.csv
  results/tables/phase5_k_comparison.csv
  results/tables/phase5_paired_comparison.csv
  paper/phase5_report.md
"""
import csv
import json
import math
import random
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_wrapper import SudokuDiTPredictor          # noqa: E402
from decoding_strategies import decode                # noqa: E402
from sudoku_rules import str_to_board, board_to_str   # noqa: E402

RAW_OUT = ROOT / "results" / "raw" / "phase5_formal.json"
TABLE_DIR = ROOT / "results" / "tables"
REPORT_OUT = ROOT / "paper" / "phase5_report.md"


# ----------------------------------------------------------------------
# 统计工具
# ----------------------------------------------------------------------
def wilson_ci(successes: int, n: int, z: float = 1.959964) -> tuple:
    """Wilson score 95% 置信区间（不需正态近似，适合小样本）。"""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def mcnemar_exact(b: int, c: int) -> float:
    """McNemar 精确检验（无连续性校正的双侧二项检验）。

    b: M7 成功而 M6 失败的题目数; c: M6 成功而 M7 失败的题目数。
    原假设: 两方法成功率无差异。
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # p = 2 * P(X <= k), X ~ Binomial(n, 0.5)，上限 1
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def paired_bootstrap_diff(pairs, n_boot: int = 10000, seed: int = 42) -> tuple:
    """配对 Bootstrap：重抽样题目，估计 (success_M7 - success_M6) 的 95% CI。

    pairs: list of (m6_success, m7_success) 的 0/1 元组。
    """
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        d = sum(pairs[i][1] - pairs[i][0] for i in idx) / n
        diffs.append(d)
    diffs.sort()
    return (diffs[250], diffs[9749])          # 2.5% / 97.5% 分位


# ----------------------------------------------------------------------
# 实验主体
# ----------------------------------------------------------------------
def safe_decode(predictor, puzzle, method, k, seed, max_rounds):
    try:
        r = decode(predictor, puzzle, method, k=k, seed=seed, max_rounds=max_rounds)
        r["error"] = None
        return r
    except Exception:
        return {"method": method, "k": k, "success": False,
                "fail_reason": "EXCEPTION", "error": traceback.format_exc(),
                "nfe": predictor.nfe, "rounds": -1, "round_submissions": [],
                "final_board": None, "elapsed_sec": -1,
                "forward_time_sec": 0.0, "violations": {}}


def record(result, puzzle_info, k, seed):
    v = result.get("violations", {})
    return {
        "puzzle_id": puzzle_info["id"],
        "group": puzzle_info["group"],
        "givens_count": puzzle_info["n_givens_actual"],
        "method": result["method"],
        "k": k,
        "success": bool(result["success"]),
        "failure_reason": result.get("fail_reason"),
        "nfe": result.get("nfe", 0),
        "rounds": result.get("rounds", 0),
        "committed_cells": sum(result.get("round_submissions", [])),
        "total_time": round(result.get("elapsed_sec", 0.0), 4),
        "forward_time": round(result.get("forward_time_sec", 0.0), 4),
        "final_board": board_to_str(result["final_board"])
                       if result.get("final_board") else None,
        "row_violations": v.get("row_conflicts", -1),
        "col_violations": v.get("col_conflicts", -1),
        "box_violations": v.get("box_conflicts", -1),
        "total_violations": v.get("total_conflicts", -1),
        "givens_modified": not v.get("givens_preserved", True),
        "random_seed": seed,
        "error": result.get("error"),
    }


def summarize_rows(records, key_fields):
    groups = {}
    for r in records:
        key = tuple(r[f] for f in key_fields)
        groups.setdefault(key, []).append(r)
    rows = []
    for key, rs in sorted(groups.items()):
        n = len(rs)
        succ = sum(x["success"] for x in rs)
        lo, hi = wilson_ci(succ, n)
        reasons = Counter(x["failure_reason"] or "（成功）"
                          for x in rs if not x["success"])
        row = {f: kv for f, kv in zip(key_fields, key)}
        row.update({
            "n_puzzles": n, "n_success": succ,
            "success_rate": round(succ / n, 4),
            "wilson95_lo": round(lo, 4), "wilson95_hi": round(hi, 4),
            "avg_nfe": round(sum(x["nfe"] for x in rs) / n, 2),
            "avg_rounds": round(sum(x["rounds"] for x in rs) / n, 2),
            "avg_committed": round(sum(x["committed_cells"] for x in rs) / n, 2),
            "n_violation_records": sum(1 for x in rs if x["total_violations"] > 0),
            "row_conflicts": sum(x["row_violations"] for x in rs),
            "col_conflicts": sum(x["col_violations"] for x in rs),
            "box_conflicts": sum(x["box_violations"] for x in rs),
            "total_violations": sum(x["total_violations"] for x in rs),
            "avg_total_time": round(sum(x["total_time"] for x in rs) / n, 4),
            "n_failed": n - succ,
            "fail_reasons": "; ".join(f"{k}x{v}" for k, v in reasons.most_common()),
        })
        rows.append(row)
    return rows


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def paired_comparison(records, k_values):
    """M6 vs M7 同题配对比较（按 k 分组）。"""
    rows = []
    for k in k_values:
        m6 = {r["puzzle_id"]: r for r in records
              if r["method"] == "M6" and r["k"] == k}
        m7 = {r["puzzle_id"]: r for r in records
              if r["method"] == "M7" and r["k"] == k}
        common = sorted(set(m6) & set(m7))
        pairs = [(int(m6[pid]["success"]), int(m7[pid]["success"]))
                 for pid in common]
        b = sum(1 for m6s, m7s in pairs if m7s == 1 and m6s == 0)  # M7 独赢
        c = sum(1 for m6s, m7s in pairs if m6s == 1 and m7s == 0)  # M6 独赢
        p = mcnemar_exact(b, c)
        boot_lo, boot_hi = paired_bootstrap_diff(pairs) if pairs else (0, 0)
        s6, s7 = sum(p[0] for p in pairs), sum(p[1] for p in pairs)
        rows.append({
            "k": k, "n_paired": len(pairs),
            "m6_success": s6, "m7_success": s7,
            "m6_rate": round(s6 / len(pairs), 4) if pairs else 0,
            "m7_rate": round(s7 / len(pairs), 4) if pairs else 0,
            "both_fail": sum(1 for a, bb in pairs if a == 0 and bb == 0),
            "m6_only_win": c, "m7_only_win": b,
            "mcnemar_exact_p": round(p, 4),
            "boot_diff_lo95": round(boot_lo, 4),
            "boot_diff_hi95": round(boot_hi, 4),
            "m6_violation_records": sum(1 for pid in common
                                        if m6[pid]["total_violations"] > 0),
            "m7_violation_records": sum(1 for pid in common
                                        if m7[pid]["total_violations"] > 0),
            "m6_total_violations": sum(m6[pid]["total_violations"] for pid in common),
            "m7_total_violations": sum(m7[pid]["total_violations"] for pid in common),
        })
    return rows


def main():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = cfg["decode"]["seed"]
    max_rounds = cfg["decode"]["max_rounds"]

    data = json.load(open(ROOT / "data" / "formal" / "puzzles.json", encoding="utf-8"))
    puzzles = data["puzzles"]
    assert len(puzzles) == 90, "正式测试集题数不是 90！"
    print(f"[数据] 正式集 {len(puzzles)} 道，种子 {data['seed']}")

    predictor = SudokuDiTPredictor(device="cpu")
    blank = str_to_board(puzzles[0]["puzzle"])
    predictor.predict(blank, 81)
    print(f"[性能] 单次 forward 预热: {predictor.last_forward_time * 1000:.1f} ms")

    run_plan = [(m, 1) for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]]
    run_plan += [(m, k) for m in ["M6", "M7"] for k in (2, 4, 8)]
    # 防重复: 每个 (method, k) 只出现一次
    assert len(run_plan) == len(set(run_plan)) == 14

    records = []
    t0 = time.perf_counter()
    for pi, p in enumerate(puzzles):
        puzzle = str_to_board(p["puzzle"])
        for m, k in run_plan:
            r = safe_decode(predictor, puzzle, m, k, seed, max_rounds)
            records.append(record(r, p, k, seed))
        if (pi + 1) % 10 == 0 or pi == 0:
            print(f"  题 {pi + 1}/{len(puzzles)} 完成 ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
    total_time = time.perf_counter() - t0

    # ---------- 保存原始记录 ----------
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_OUT, "w", encoding="utf-8") as f:
        json.dump({"config": {"decode_seed": seed, "max_rounds": max_rounds,
                              "device": "cpu",
                              "model": "tchauffi/sudoku-dit (1.28M params)"},
                   "dataset": {"name": "formal", "seed": data["seed"],
                               "n": len(puzzles)},
                   "total_elapsed_sec": round(total_time, 1),
                   "records": records}, f, ensure_ascii=False, indent=2)

    # ---------- 汇总表 ----------
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    part1 = [r for r in records if r["k"] == 1]
    part2 = [r for r in records if r["method"] in ("M6", "M7")]
    summary_rows = summarize_rows(part1, ["method"])
    density_rows = summarize_rows(part1, ["method", "group"])
    k_rows = summarize_rows(part2, ["method", "k"])
    paired_rows = paired_comparison(records, [1, 2, 4, 8])
    write_csv(TABLE_DIR / "phase5_summary.csv", summary_rows)
    write_csv(TABLE_DIR / "phase5_by_density.csv", density_rows)
    write_csv(TABLE_DIR / "phase5_k_comparison.csv", k_rows)
    write_csv(TABLE_DIR / "phase5_paired_comparison.csv", paired_rows)

    errs = [r for r in records if r["error"]]
    mr = [r for r in records if r["failure_reason"] == "超过最大轮数"]
    gm = [r for r in records if r["givens_modified"]]

    # ---------- 控制台摘要 ----------
    print(f"\n[完成] {len(records)} 条记录, 总耗时 {total_time:.0f}s")
    print(f"[异常] {len(errs)} 条 | [max_rounds] {len(mr)} 条 | "
          f"[givens 被修改] {len(gm)} 条")
    print("\n===== 方法总体比较 (k=1, Wilson 95% CI) =====")
    for row in summary_rows:
        print(f"{row['method']}: {row['n_success']}/{row['n_puzzles']} = "
              f"{row['success_rate']:.1%} "
              f"[{row['wilson95_lo']:.3f}, {row['wilson95_hi']:.3f}] "
              f"NFE={row['avg_nfe']} 轮数={row['avg_rounds']} "
              f"耗时={row['avg_total_time']}s 违规={row['total_violations']} "
              f"| {row['fail_reasons']}")
    print("\n===== M6 vs M7 配对比较 =====")
    for row in paired_rows:
        print(f"k={row['k']}: M6 {row['m6_success']}/{row['n_paired']} vs "
              f"M7 {row['m7_success']}/{row['n_paired']} "
              f"(M6独赢={row['m6_only_win']}, M7独赢={row['m7_only_win']}, "
              f"McNemar p={row['mcnemar_exact_p']}, "
              f"bootCI=[{row['boot_diff_lo95']:.3f},{row['boot_diff_hi95']:.3f}], "
              f"违规 M6={row['m6_total_violations']} M7={row['m7_total_violations']})")

    # ---------- 简明报告 ----------
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# 阶段五正式实验报告（简明版）\n",
             f"- 数据集: formal, 种子 {data['seed']}, {len(puzzles)} 题 "
             f"(high 30x35, mid 30x28, low 30x24, 全部唯一解)\n",
             f"- 环境: Windows, Python 3.10, PyTorch 2.14.1+cpu, 模型 tchauffi/sudoku-dit (1.28M 参数)\n",
             f"- 运行量: {len(records)} 条 = 90 题 x 14 设置, 顺序执行, 总耗时 {total_time:.0f}s\n",
             f"- 异常 {len(errs)} 条, max_rounds 触发 {len(mr)} 条, givens 被修改 {len(gm)} 条\n\n",
             "## 方法总体 (k=1)\n\n| 方法 | 成功 | 成功率 | Wilson95%CI | 平均NFE | 平均轮数 | 平均耗时s | 违规 |\n",
             "|---|---|---|---|---|---|---|---|\n"]
    for row in summary_rows:
        lines.append(f"| {row['method']} | {row['n_success']}/{row['n_puzzles']} | "
                     f"{row['success_rate']:.1%} | [{row['wilson95_lo']:.3f},{row['wilson95_hi']:.3f}] | "
                     f"{row['avg_nfe']} | {row['avg_rounds']} | {row['avg_total_time']} | "
                     f"{row['total_violations']} |\n")
    lines.append("\n## M6 vs M7 配对比较\n\n| k | M6 成功 | M7 成功 | M6独赢 | M7独赢 | McNemar p | Boot CI(diff) | M6违规 | M7违规 |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|\n")
    for row in paired_rows:
        lines.append(f"| {row['k']} | {row['m6_success']}/{row['n_paired']} | "
                     f"{row['m7_success']}/{row['n_paired']} | {row['m6_only_win']} | "
                     f"{row['m7_only_win']} | {row['mcnemar_exact_p']} | "
                     f"[{row['boot_diff_lo95']:.3f},{row['boot_diff_hi95']:.3f}] | "
                     f"{row['m6_total_violations']} | {row['m7_total_violations']} |\n")
    lines.append("\n## 结果文件\n\n- results/raw/phase5_formal.json\n"
                 "- results/tables/phase5_summary.csv\n"
                 "- results/tables/phase5_by_density.csv\n"
                 "- results/tables/phase5_k_comparison.csv\n"
                 "- results/tables/phase5_paired_comparison.csv\n")
    with open(REPORT_OUT, "w", encoding="utf-8") as f:
        f.writelines(lines)
    print(f"\n[保存] {RAW_OUT}\n[保存] {TABLE_DIR}/phase5_*.csv\n[保存] {REPORT_OUT}")


if __name__ == "__main__":
    main()
