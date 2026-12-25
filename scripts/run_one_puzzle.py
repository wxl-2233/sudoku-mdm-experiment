# -*- coding: utf-8 -*-
"""阶段三演示脚本：一道数独题在 M0-M7 下的实际运行。

在一道调试题上运行全部方法（M1-M7 用统一 k，另加 M7 的 k 扫描），
打印真实 NFE / 解码轮数 / 耗时，并把逐题结果保存到 results/raw/。
"""
import json
import sys
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_wrapper import SudokuDiTPredictor          # noqa: E402
from decoding_strategies import decode                # noqa: E402
from sudoku_rules import board_to_str, str_to_board   # noqa: E402


def main():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    seed = cfg["decode"]["seed"]
    max_rounds = cfg["decode"]["max_rounds"]
    k_main = 1                              # 主对比统一用 k=1

    # 取一道 high 组调试题
    data = json.load(open(ROOT / "data" / "debug" / "puzzles.json", encoding="utf-8"))
    p = next(x for x in data["puzzles"] if x["group"] == "high")
    puzzle = str_to_board(p["puzzle"])
    print(f"题目 {p['id']} | givens={p['n_givens_actual']} | unique={p['unique']}")
    for r in range(9):
        print("  " + " ".join(p["puzzle"][r * 9:(r + 1) * 9]))
    print()

    predictor = SudokuDiTPredictor(device="cpu")
    predictor.predict(puzzle, n_initial_blanks=81 - p["n_givens_actual"])  # 预热
    fwd_ms = predictor.last_forward_time * 1000
    print(f"[性能] CPU 单次 forward 预热耗时: {fwd_ms:.1f} ms")
    print()

    results = []
    print(f"{'方法':<6}{'k':<4}{'成功':<8}{'NFE':<6}{'轮数':<6}"
          f"{'总耗时(s)':<12}{'forward(s)':<12}{'失败原因'}")
    print("-" * 80)
    for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        r = decode(predictor, puzzle, m, k=k_main, seed=seed, max_rounds=max_rounds)
        r["puzzle_id"] = p["id"]
        results.append(r)
        print(f"{m:<6}{k_main:<4}{str(r['success']):<8}{r['nfe']:<6}"
              f"{r['rounds']:<6}{r['elapsed_sec']:<12.3f}"
              f"{r.get('forward_time_sec', 0.0):<12.3f}{r['fail_reason'] or ''}")

    print()
    print("M7 不同 k 的扫描：")
    print(f"{'k':<6}{'成功':<8}{'NFE':<8}{'轮数':<8}{'总耗时(s)'}")
    print("-" * 50)
    for k in cfg["decode"]["k_values"]:
        r = decode(predictor, puzzle, "M7", k=k, seed=seed, max_rounds=max_rounds)
        r["puzzle_id"] = p["id"]
        results.append(r)
        print(f"{k:<6}{str(r['success']):<8}{r['nfe']:<8}{r['rounds']:<8}"
              f"{r['elapsed_sec']:.3f}")

    out = ROOT / "results" / "raw" / "phase3_one_puzzle.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\n逐题结果已保存: {out}")

    # 附带：各方法解出的棋盘是否合法
    print("\n[校验] 各方法最终棋盘违规统计（行/列/宫/givens）:")
    for r in results[:8]:
        v = r["violations"]
        print(f"  {r['method']}: row={v['row_conflicts']} col={v['col_conflicts']} "
              f"box={v['box_conflicts']} givens_ok={v['givens_preserved']}")


if __name__ == "__main__":
    main()
