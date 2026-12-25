# -*- coding: utf-8 -*-
"""阶段四冒烟测试：验证完整实验链路。

第一部分: M0-M7 在 30 道冒烟题上联跑（统一 k=1）；
第二部分: M6/M7 在相同 30 题上测试 k = 1/2/4/8。

逐题记录（不删失败样本，异常保存 traceback）:
  puzzle_id / givens / method / k / success / fail_reason / NFE / 轮数 /
  已提交格子数 / 总耗时 / forward 时间 / 最终棋盘 / 行列宫违规 / givens 保留

输出:
  results/raw/phase4_smoke.json
  results/tables/phase4_summary.csv        （按方法汇总）
  results/tables/phase4_by_density.csv     （方法 x 线索组）
  results/tables/phase4_k_comparison.csv   （M6/M7 x k x 线索组）
"""
import csv
import json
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

RAW_OUT = ROOT / "results" / "raw" / "phase4_smoke.json"
TABLE_DIR = ROOT / "results" / "tables"


def safe_decode(predictor, puzzle, method, k, seed, max_rounds):
    """运行单次解码；任何异常都捕获并记录 traceback，不让单个失败中断实验。"""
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


def record(result, puzzle_info, k):
    """整理一条逐题记录。"""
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
        "submitted_cells": sum(result.get("round_submissions", [])),
        "elapsed_sec": round(result.get("elapsed_sec", 0.0), 4),
        "forward_time_sec": round(result.get("forward_time_sec", 0.0), 4),
        "final_board": board_to_str(result["final_board"])
                       if result.get("final_board") else None,
        "row_violations": v.get("row_conflicts", -1),
        "col_violations": v.get("col_conflicts", -1),
        "box_violations": v.get("box_conflicts", -1),
        "total_violations": v.get("total_conflicts", -1),
        "givens_preserved": v.get("givens_preserved"),
        "error": result.get("error"),
    }


def summarize_rows(records, key_fields):
    """按 key_fields 分组汇总。"""
    groups = {}
    for r in records:
        key = tuple(r[f] for f in key_fields)
        groups.setdefault(key, []).append(r)
    rows = []
    for key, rs in sorted(groups.items()):
        n = len(rs)
        row = {f: k for f, k in zip(key_fields, key)}
        reasons = Counter(x["failure_reason"] or ("OK" if x["success"] else "unknown")
                          for x in rs if not x["success"])
        row.update({
            "n_puzzles": n,
            "success_rate": round(sum(x["success"] for x in rs) / n, 4),
            "avg_nfe": round(sum(x["nfe"] for x in rs) / n, 2),
            "avg_rounds": round(sum(x["rounds"] for x in rs) / n, 2),
            "avg_submitted": round(sum(x["submitted_cells"] for x in rs) / n, 2),
            "total_violations": sum(x["total_violations"] for x in rs),
            "avg_elapsed_sec": round(sum(x["elapsed_sec"] for x in rs) / n, 4),
            "n_failed": sum(1 for x in rs if not x["success"]),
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


def main():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = cfg["decode"]["seed"]
    max_rounds = cfg["decode"]["max_rounds"]
    k_main = 1

    data = json.load(open(ROOT / "data" / "smoke" / "puzzles.json", encoding="utf-8"))
    puzzles = data["puzzles"]
    print(f"[数据] 冒烟测试集 {len(puzzles)} 道，种子 {data['seed']}")
    for g in ["high", "mid", "low"]:
        gp = [p for p in puzzles if p["group"] == g]
        avg = sum(p["n_givens_actual"] for p in gp) / len(gp)
        print(f"  {g}: {len(gp)} 道, 平均 givens={avg:.1f}, "
              f"唯一解 {sum(p['unique'] for p in gp)}/{len(gp)}")

    predictor = SudokuDiTPredictor(device="cpu")
    blank = str_to_board(puzzles[0]["puzzle"])
    predictor.predict(blank, 81)   # 预热
    print(f"[性能] 单次 forward 预热: {predictor.last_forward_time * 1000:.1f} ms")

    records = []

    # ---------- 第一部分: M0-M7, k=1 ----------
    print("\n[第一部分] M0-M7 联跑 (k=1) ...")
    t0 = time.perf_counter()
    methods = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
    for pi, p in enumerate(puzzles):
        puzzle = str_to_board(p["puzzle"])
        for m in methods:
            r = safe_decode(predictor, puzzle, m, k_main, seed, max_rounds)
            records.append(record(r, p, k_main))
        print(f"  题 {pi + 1}/{len(puzzles)} ({p['id']}) 完成 "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # ---------- 第二部分: M6/M7 x k ----------
    print("\n[第二部分] M6/M7 k 扫描 (k=1/2/4/8) ...")
    for pi, p in enumerate(puzzles):
        puzzle = str_to_board(p["puzzle"])
        for m in ["M6", "M7"]:
            for k in cfg["decode"]["k_values"]:
                r = safe_decode(predictor, puzzle, m, k, seed, max_rounds)
                records.append(record(r, p, k))
        print(f"  题 {pi + 1}/{len(puzzles)} ({p['id']}) 完成 "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)

    total_time = time.perf_counter() - t0

    # ---------- 保存 ----------
    RAW_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(RAW_OUT, "w", encoding="utf-8") as f:
        json.dump({"config": {"seed": seed, "max_rounds": max_rounds,
                              "k_main": k_main},
                   "dataset_seed": data["seed"],
                   "total_elapsed_sec": round(total_time, 1),
                   "records": records}, f, ensure_ascii=False, indent=2)

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    part1 = [r for r in records if not (r["method"] in ("M6", "M7") and r["k"] != k_main)
             and r["method"] in methods]
    # 第一部分 = 全部 k=1 记录；第二部分 = M6/M7 所有 k
    part1 = [r for r in records if r["k"] == k_main]
    part2 = [r for r in records if r["method"] in ("M6", "M7")]

    summary_rows = summarize_rows(part1, ["method"])
    density_rows = summarize_rows(part1, ["method", "group"])
    k_rows = summarize_rows(part2, ["method", "k", "group"])
    k_rows_overall = summarize_rows(part2, ["method", "k"])
    for r in k_rows_overall:
        r["group"] = "ALL"
        k_rows.append(r)

    write_csv(TABLE_DIR / "phase4_summary.csv", summary_rows)
    write_csv(TABLE_DIR / "phase4_by_density.csv", density_rows)
    write_csv(TABLE_DIR / "phase4_k_comparison.csv", k_rows)

    # ---------- 控制台摘要 ----------
    print(f"\n[完成] 总记录 {len(records)} 条, 总耗时 {total_time:.0f}s")
    print(f"[保存] {RAW_OUT}")
    print(f"[保存] {TABLE_DIR}/phase4_*.csv")

    print("\n===== 方法汇总 (k=1) =====")
    for row in summary_rows:
        print(f"{row['method']}: 成功率={row['success_rate']:.1%} "
              f"NFE={row['avg_nfe']:.1f} 轮数={row['avg_rounds']:.1f} "
              f"耗时={row['avg_elapsed_sec']:.3f}s "
              f"违规={row['total_violations']} "
              f"失败={row['n_failed']} ({row['fail_reasons']})")

    errs = [r for r in records if r["error"]]
    mr = [r for r in records if r["failure_reason"] == "超过最大轮数"]
    print(f"\n[异常] EXCEPTION 记录 {len(errs)} 条")
    for e in errs[:5]:
        print(e["puzzle_id"], e["method"], e["k"])
        print(e["error"])
    print(f"[检查] 触发 max_rounds 的记录 {len(mr)} 条")
    print(f"[检查] givens 被修改的记录 "
          f"{sum(1 for r in records if r['givens_preserved'] is False)} 条")


if __name__ == "__main__":
    main()
