# -*- coding: utf-8 -*-
"""数据集生成脚本：支持 debug（阶段二）与 smoke（阶段四）两种数据集。

用法:
  python scripts/generate_dataset.py debug   # 10 道调试题（不覆盖已生成则跳过）
  python scripts/generate_dataset.py smoke   # 30 道冒烟测试题（每组 10 道）

每道题记录：随机种子、题目、完整解、实际 givens 数量、
独立唯一解检查结果、生成统计（尝试次数、耗时、成功率）。

输出:
  data/<name>/puzzles.json    — 逐题记录
  data/<name>/metadata.json   — 汇总统计
"""
import json
import random
import sys
import time
from pathlib import Path

import yaml

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sudoku_generator import generate_puzzle, count_solutions  # noqa: E402
from sudoku_rules import board_to_str, is_valid_board           # noqa: E402


def generate(name: str, cfg: dict):
    groups = cfg["givens_groups"]
    if name == "debug":
        dc = cfg["debug_dataset"]
        seed = dc["seed"]
        counts = {"high": dc["per_group"], "mid": dc["per_group"],
                  "low": dc["per_group_low"]}
        max_dig = dc["max_dig_attempts"]
        max_board = dc["max_board_attempts"]
        exact = False
    elif name == "smoke":
        dc = cfg["smoke_dataset"]
        seed = dc["seed"]
        counts = {g: dc["per_group"] for g in ["high", "mid", "low"]}
        max_dig = dc["max_dig_attempts"]
        max_board = dc["max_board_attempts"]
        exact = False
    elif name == "formal":
        dc = cfg["formal_dataset"]
        seed = dc["seed"]
        counts = {g: dc["per_group"] for g in ["high", "mid", "low"]}
        max_dig = dc["max_dig_attempts"]
        max_board = dc["max_board_attempts"]
        exact = dc.get("exact_givens", False)
    else:
        raise ValueError(f"未知数据集: {name}")

    out_dir = ROOT / "data" / name
    existing = []
    if (out_dir / "puzzles.json").exists():
        print(f"[跳过] {out_dir / 'puzzles.json'} 已存在，不覆盖既有数据。")
        print("       如需重新生成，请先手动删除该文件。")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    puzzles = []
    t_start = time.perf_counter()

    for group_name in ["high", "mid", "low"]:
        n_givens = groups[group_name]
        n_target = counts[group_name]
        group_t0 = time.perf_counter()
        n_ok = 0
        n_attempted = 0

        while n_ok < n_target and n_attempted < n_target * max_board:
            n_attempted += 1
            result = generate_puzzle(n_givens, rng,
                                     max_board_attempts=1,
                                     max_dig_attempts=max_dig)
            if not result["unique"]:
                continue
            if exact and result["n_givens_actual"] != n_givens:
                continue            # 精确 givens 模式：数量不符直接弃用
            puzzle, solution = result["puzzle"], result["solution"]

            # 三重 Sanity check
            assert is_valid_board(solution), "生成的完整解不合法！"
            assert is_valid_board(puzzle), "生成的题目初始状态不合法！"
            assert all(p == 0 or p == s for p, s in zip(puzzle, solution))
            assert count_solutions(puzzle, limit=2) == 1

            n_ok += 1
            puzzles.append({
                "id": f"{name}-{group_name}-{n_ok:03d}",
                "group": group_name,
                "target_givens": n_givens,
                "n_givens_actual": result["n_givens_actual"],
                "unique": True,
                "puzzle": board_to_str(puzzle),
                "solution": board_to_str(solution),
                "gen_stats": result["stats"],
            })

        group_elapsed = time.perf_counter() - group_t0
        print(f"[{group_name}] 目标 {n_target} 道 (givens={n_givens})，"
              f"成功 {n_ok} 道，尝试 {n_attempted} 次，"
              f"唯一解率 {n_ok / max(n_attempted, 1):.1%}，"
              f"耗时 {group_elapsed:.2f}s")
        if n_ok < n_target:
            print("  警告: 未达目标数量，仅保存实际生成部分")

    total_elapsed = time.perf_counter() - t_start
    with open(out_dir / "puzzles.json", "w", encoding="utf-8") as f:
        json.dump({"seed": seed, "puzzles": puzzles}, f, ensure_ascii=False, indent=2)

    metadata = {
        "dataset": name, "seed": seed, "device_note": "CPU 环境",
        "total_puzzles": len(puzzles),
        "total_elapsed_sec": round(total_elapsed, 3),
        "groups": {},
    }
    for g in ["high", "mid", "low"]:
        gp = [p for p in puzzles if p["group"] == g]
        metadata["groups"][g] = {
            "count": len(gp),
            "unique_count": sum(1 for p in gp if p["unique"]),
            "avg_givens": (sum(p["n_givens_actual"] for p in gp) / len(gp)) if gp else 0,
        }
    with open(out_dir / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\n[汇总] 共生成 {len(puzzles)} 道（{name}），总耗时 {total_elapsed:.2f}s")
    print(f"[输出] {out_dir / 'puzzles.json'}")
    print(f"[输出] {out_dir / 'metadata.json'}")


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "debug"
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    generate(name, cfg)


if __name__ == "__main__":
    main()
