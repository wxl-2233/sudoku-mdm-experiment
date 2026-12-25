# -*- coding: utf-8 -*-
"""M0-M7 解码策略实现。

所有策略共用同一个解码主循环 `decode`，每个策略只负责回答一个问题：
"本轮提交哪些 (位置, 数字)？"（M0 例外：不使用模型，纯规则传播）。

主循环统一保证的公平性与安全约束：
- 每轮至多调用一次模型 forward（M0 完全不调用，NFE=0）；
- 只向当前空格提交，绝不修改 givens（每轮断言检查）；
- 任何空格出现 0 个合法候选 -> 判定失败；
- 本轮无格可提交 -> 判定失败（不会无限循环）；
- 轮数超过 max_rounds -> 判定失败（双保险）；
- 分别记录 NFE 与解码轮数（二者概念不同，只是在本实现中通常相等）。

概率与类别的对应关系：预测概率矩阵第 j 列 = 数字 j+1。
M3/M4/M5 使用模型原始概率（不过滤）；
M6/M7 使用规则过滤后重新归一化的概率——两套概率不能混用。
"""
import random
from typing import List, Sequence, Tuple

import numpy as np

from sudoku_rules import candidates, check_success

# 类别 j <-> 数字 j+1
NUM_DIGITS = 9


# ----------------------------------------------------------------------
# 各策略的"本轮提交"选择函数
# 统一签名: fn(board, probs, k, rng) -> List[(pos, digit)]
#   board: 长度 81 的列表；probs: (81, 9) 概率矩阵；rng: 随机数发生器
# ----------------------------------------------------------------------

def _blank_positions(board: Sequence[int]) -> List[int]:
    """返回所有空格的位置索引。"""
    return [i for i, v in enumerate(board) if v == 0]


def _argmax_digit(probs_row: np.ndarray) -> int:
    """概率行 -> 模型最看好的数字（类别 argmax + 1）。"""
    return int(probs_row.argmax()) + 1


def select_m1_random(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M1 随机顺序：随机打乱空格顺序，取前 k 个提交模型 argmax 数字。"""
    blanks = _blank_positions(board)
    rng.shuffle(blanks)
    return [(pos, _argmax_digit(probs[pos])) for pos in blanks[:k]]


def select_m2_fixed_order(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M2 固定从左到右：按位置索引升序取前 k 个（非自回归，只是固定顺序）。"""
    blanks = _blank_positions(board)          # 索引天然升序
    return [(pos, _argmax_digit(probs[pos])) for pos in blanks[:k]]


def select_m3_max_conf(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M3 最大置信度：按原始概率 max(P(1..9)) 降序，取前 k 个。"""
    blanks = _blank_positions(board)
    blanks.sort(key=lambda p: probs[p].max(), reverse=True)
    return [(pos, _argmax_digit(probs[pos])) for pos in blanks[:k]]


def _entropy(probs_row: np.ndarray) -> float:
    """预测分布的香农熵（自然对数），衡量不确定性。"""
    p = probs_row[probs_row > 0]
    return float(-(p * np.log(p)).sum())


def select_m4_min_entropy(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M4 最小熵：按预测熵升序（最确定优先），取前 k 个。"""
    blanks = _blank_positions(board)
    blanks.sort(key=lambda p: _entropy(probs[p]))
    return [(pos, _argmax_digit(probs[pos])) for pos in blanks[:k]]


def select_m5_margin(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M5 Margin：按 top1-top2 概率差降序，取前 k 个。"""
    blanks = _blank_positions(board)

    def margin(p):
        top2 = np.partition(probs[p], -2)[-2:]
        return float(top2[1] - top2[0])

    blanks.sort(key=margin, reverse=True)
    return [(pos, _argmax_digit(probs[pos])) for pos in blanks[:k]]


def _legal_filtered_probs(board, probs):
    """M6/M7 共用：逐格规则过滤 + 重新归一化。

    对每个空格：
    1. 计算合法候选数字（行/列/宫约束）；
    2. 把不合法数字的概率置 0；
    3. 剩余概率重新归一化。

    输出: dict {pos: (过滤后概率行, 合法候选列表)}；
    若某空格没有合法候选，输出中不含该 pos（由主循环判失败）。
    """
    result = {}
    for pos in _blank_positions(board):
        legal = candidates(board, pos)
        if not legal:
            continue                          # 0 候选：交给主循环判失败
        row = probs[pos].copy()
        legal_cols = [d - 1 for d in legal]   # 数字 d -> 列 d-1
        mask = np.zeros(NUM_DIGITS, dtype=bool)
        mask[legal_cols] = True
        row[~mask] = 0.0
        total = row.sum()
        if total <= 0:                        # 模型概率全落在非法数字上（极端情况）
            row[legal_cols] = 1.0 / len(legal_cols)  # 退化为均匀合法分布
        else:
            row /= total                      # 重新归一化
        result[pos] = (row, legal)
    return result


def select_m6_rule_filtered(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M6 最大置信度 + 规则过滤。

    按"最大合法候选概率"（过滤归一化后）降序取前 k 个，
    提交每格的 argmax 合法数字。
    注意：本轮被选中的格子之间不做任何冲突检查，
    因此 M6 仍可能同轮提交相互冲突的数字（这是设计使然，
    用于与 M7 形成消融）。
    """
    filtered = _legal_filtered_probs(board, probs)
    ranked = sorted(filtered.keys(),
                    key=lambda p: filtered[p][0].max(), reverse=True)
    return [(pos, int(filtered[pos][0].argmax()) + 1) for pos in ranked[:k]]


def _same_unit(p1: int, p2: int) -> bool:
    """两个位置是否同行、同列或同宫。"""
    r1, c1 = divmod(p1, 9)
    r2, c2 = divmod(p2, 9)
    return (r1 == r2 or c1 == c2
            or (r1 // 3, c1 // 3) == (r2 // 3, c2 // 3))


def select_m7_conflict_aware(board, probs, k, rng) -> List[Tuple[int, int]]:
    """M7 冲突感知自适应提交（核心方法）。

    在 M6 过滤归一化的基础上，按最大合法候选概率从高到低贪心选择：
    - 每个位置取自己的 argmax 合法数字；
    - 若该数字与"本轮已选位置"同行/列/宫且数字相同，跳过该位置，
      继续检查后续候选位置（不换第二候选数字，保持策略简单）；
    - 最多提交 k 个，不足 k 个时提交实际可选的（不补随机格）；
    - 一个位置都不剩可选 -> 返回空列表，由主循环判失败。

    不回溯、不重新遮罩、不修改已提交的格子。
    """
    filtered = _legal_filtered_probs(board, probs)
    ranked = sorted(filtered.keys(),
                    key=lambda p: filtered[p][0].max(), reverse=True)
    picks: List[Tuple[int, int]] = []
    for pos in ranked:
        if len(picks) >= k:
            break
        digit = int(filtered[pos][0].argmax()) + 1
        # 与本轮已选冲突检查：同单元且数字相同才冲突
        if any(_same_unit(pos, q) and digit == d for q, d in picks):
            continue
        picks.append((pos, digit))
    return picks


def m0_naked_single_step(board) -> List[Tuple[int, int]]:
    """M0 纯规则裸单数（Naked Single）单轮传播。

    找出当前所有"合法候选恰好为 1 个"的空格，全部填入。
    不使用隐藏单数等高级技巧，不使用回溯；找不到裸单数则返回空列表。
    """
    picks = []
    for pos in _blank_positions(board):
        c = candidates(board, pos)
        if len(c) == 1:
            picks.append((pos, c[0]))
    return picks


# 策略名 -> 选择函数（M0 单独处理）
STRATEGIES = {
    "M1": select_m1_random,
    "M2": select_m2_fixed_order,
    "M3": select_m3_max_conf,
    "M4": select_m4_min_entropy,
    "M5": select_m5_margin,
    "M6": select_m6_rule_filtered,
    "M7": select_m7_conflict_aware,
}


# ----------------------------------------------------------------------
# 统一解码主循环
# ----------------------------------------------------------------------

def run_m0(puzzle: Sequence[int], max_rounds: int = 200) -> dict:
    """M0 纯规则裸单数求解（NFE 恒为 0）。"""
    import time
    board = list(puzzle)
    rounds_log = []
    t0 = time.perf_counter()
    rounds = 0
    fail_reason = None

    while any(v == 0 for v in board):
        rounds += 1
        if rounds > max_rounds:
            fail_reason = "超过最大轮数"
            break
        # 任意空格 0 候选 -> 矛盾，失败
        if any(len(candidates(board, p)) == 0
               for p in _blank_positions(board)):
            fail_reason = "出现零候选空格（矛盾）"
            break
        picks = m0_naked_single_step(board)
        if not picks:
            fail_reason = "stalled：无裸单数可填（规则无法继续推进）"
            break
        for pos, digit in picks:
            board[pos] = digit
        rounds_log.append(len(picks))

    elapsed = time.perf_counter() - t0
    res = check_success(puzzle, board)
    if fail_reason is None and not res["success"] and res["complete"]:
        fail_reason = "棋盘已填满但存在规则冲突"
    return {
        "method": "M0", "success": bool(res["success"]),
        "fail_reason": None if res["success"] else fail_reason,
        "nfe": 0, "rounds": rounds,
        "round_submissions": rounds_log,
        "final_board": list(board),
        "elapsed_sec": elapsed,
        "violations": {k: res[k] for k in
                       ["row_conflicts", "col_conflicts", "box_conflicts",
                        "total_conflicts", "givens_preserved", "complete"]},
    }


def decode(predictor, puzzle: Sequence[int], method: str,
           k: int = 1, seed: int = 42, max_rounds: int = 200) -> dict:
    """统一解码主循环：驱动 M1-M7 求解一道题并记录全部指标。

    输入:
        predictor — 统一推理接口（有 predict/reset_counters/nfe）；
        puzzle    — 长度 81 的题目（0 = 空格）；
        method    — 'M1'..'M7'；
        k         — 每轮最多提交的位置数；
        seed      — 随机策略（M1）的固定种子；
        max_rounds— 轮数上限（防无限循环）。
    输出: dict，包含 success / nfe / rounds / 逐轮提交数 /
          最终棋盘 / 违规统计 / 耗时 / 失败原因。
    """
    import time
    if method == "M0":
        return run_m0(puzzle, max_rounds)
    if method not in STRATEGIES:
        raise ValueError(f"未知方法: {method}")

    select_fn = STRATEGIES[method]
    rng = random.Random(seed)                 # 固定种子，保证 M1 可复现
    board = list(puzzle)
    givens = list(puzzle)
    n_initial_blanks = sum(1 for v in board if v == 0)

    predictor.reset_counters()
    t0 = time.perf_counter()
    rounds = 0
    rounds_log: List[int] = []
    fail_reason = None

    while any(v == 0 for v in board):
        rounds += 1
        if rounds > max_rounds:
            fail_reason = "超过最大轮数"
            break
        # 任意空格 0 合法候选 -> 判定失败（对 M6/M7 这是显式要求，
        # 对其他方法同样适用：继续解码已无意义）
        if any(len(candidates(board, p)) == 0
               for p in _blank_positions(board)):
            fail_reason = "出现零候选空格（矛盾）"
            break

        probs = predictor.predict(board, n_initial_blanks)  # 每轮唯一一次 forward
        picks = select_fn(board, probs, k, rng)
        if not picks:
            fail_reason = "本轮无可提交位置"
            break
        for pos, digit in picks:
            assert board[pos] == 0, "试图覆盖已确定的格子！"
            assert givens[pos] == 0, "试图修改 givens！"
            board[pos] = digit
        rounds_log.append(len(picks))

    elapsed = time.perf_counter() - t0
    res = check_success(puzzle, board)
    # 棋盘被填满但存在规则冲突时，给出明确的失败原因
    # （否则 fail_reason 为 None，汇总表中会显示为 unknown）
    if fail_reason is None and not res["success"] and res["complete"]:
        fail_reason = "棋盘已填满但存在规则冲突"
    return {
        "method": method,
        "k": k,
        "success": bool(res["success"]),
        "fail_reason": None if res["success"] else fail_reason,
        "nfe": predictor.nfe,
        "rounds": rounds,
        "round_submissions": rounds_log,
        "final_board": list(board),
        "elapsed_sec": elapsed,
        "forward_time_sec": getattr(predictor, "forward_time_total", 0.0),
        "violations": {kk: res[kk] for kk in
                       ["row_conflicts", "col_conflicts", "box_conflicts",
                        "total_conflicts", "givens_preserved", "complete"]},
    }
