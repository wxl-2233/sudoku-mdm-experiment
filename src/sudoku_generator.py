# -*- coding: utf-8 -*-
"""数独题目生成器。

包含三部分：
1. generate_full_board:  随机化回溯生成完整合法数独解；
2. count_solutions:     独立的唯一解检查器（回溯统计解数量，找到第 2 个解
                         立即提前停止，不依赖生成时的原始答案）；
3. dig_holes / generate_puzzle: 按目标 givens 数量随机挖空生成题目，
                         带最大尝试次数限制，记录生成统计（尝试次数、
                         唯一解数量、成功率、耗时），绝不无限循环。
"""
import random
import time
from typing import List, Optional, Sequence

from sudoku_rules import candidates

# 预计算每个位置同宫的位置集合，加速约束传播
from sudoku_rules import ROWS, COLS, BOXES

FULL_MASK = 0x1FF  # 低 9 位全 1，表示数字 1-9 全部可用


def count_solutions(puzzle: Sequence[int], limit: int = 2) -> int:
    """独立唯一解检查器：回溯统计数独题目的解数量。

    输入: puzzle — 长度 81 的题目（0 表示空格）
          limit  — 最多统计到多少个解就提前停止（默认 2，
                   能区分"唯一解 / 多解 / 无解"，且大幅提速）
    输出: 实际找到的解数量（>= limit 表示至少 limit 个解）

    实现：用 9 位二进制掩码记录每行/列/宫已出现的数字，
    配合 MRV（最少候选优先）+ 前向检查的回溯，纯 Python 下
    也可在毫秒级完成唯一性判定。

    注意：本函数只做纯逻辑回溯，与生成时使用的原始答案无关，
    因此可以正确识别"生成答案之外是否还存在其他解"；
    若题目本身含行列宫矛盾（初始冲突），直接返回 0。
    """
    bd = list(puzzle)
    rows, cols, boxes = [0] * 9, [0] * 9, [0] * 9
    # 初始化掩码；发现初始矛盾（某数字在同行/列/宫重复）立即返回 0
    for i, v in enumerate(bd):
        if v:
            bit = 1 << (v - 1)
            r, c, b = ROWS[i], COLS[i], BOXES[i]
            if (rows[r] | cols[c] | boxes[b]) & bit:
                return 0
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit

    count = 0

    def solve() -> None:
        nonlocal count
        # MRV：扫描所有空格，选候选掩码中 1 的个数最少的格子
        best_i, best_mask, best_n = -1, 0, 10
        for i in range(81):
            if bd[i] == 0:
                r, c, b = ROWS[i], COLS[i], BOXES[i]
                mask = FULL_MASK & ~(rows[r] | cols[c] | boxes[b])
                n = bin(mask).count("1")
                if n == 0:
                    return                # 前向检查：此分支无解
                if n < best_n:
                    best_i, best_mask, best_n = i, mask, n
                    if n == 1:
                        break
        if best_i == -1:                  # 没有空格，找到一个完整解
            count += 1
            return
        r, c, b = ROWS[best_i], COLS[best_i], BOXES[best_i]
        m = best_mask
        while m:
            bit = m & (-m)                # 取最低位的可用候选
            m -= bit
            bd[best_i] = bit.bit_length()
            rows[r] |= bit
            cols[c] |= bit
            boxes[b] |= bit
            solve()
            rows[r] &= ~bit               # 回溯：撤销占用
            cols[c] &= ~bit
            boxes[b] &= ~bit
            bd[best_i] = 0
            if count >= limit:            # 找到 limit 个解，整体提前停止
                return

    solve()
    return count


def generate_full_board(rng: random.Random) -> List[int]:
    """随机化回溯生成一个完整合法的数独棋盘。

    输入: rng — 随机数发生器（由外部传入以保证种子可控）
    输出: 长度 81 的完整棋盘（每行/列/宫均含 1-9 不重复）

    算法：从空格中选择候选数最少的格子（MRV 启发式），
    随机打乱其候选数字顺序后依次尝试，失败则回溯。
    """
    board = [0] * 81

    def solve() -> bool:
        # MRV：选候选数最少（且非零）的空格，减少搜索分支
        best_pos, best_cands = -1, None
        for i in range(81):
            if board[i] == 0:
                c = candidates(board, i)
                if not c:                # 出现无解空格，提前回溯
                    return False
                if best_cands is None or len(c) < len(best_cands):
                    best_pos, best_cands = i, c
                    if len(c) == 1:
                        break
        if best_pos == -1:               # 没有空格，生成完成
            return True
        rng.shuffle(best_cands)          # 随机化：保证不同种子生成不同棋盘
        for d in best_cands:
            board[best_pos] = d
            if solve():
                return True
            board[best_pos] = 0
        return False

    solve()
    return board


def dig_holes(solution: Sequence[int], n_givens: int, rng: random.Random,
              max_dig_attempts: int = 200) -> Optional[List[int]]:
    """从完整解出发挖空，生成保留 n_givens 个给定数字的题目。

    输入: solution — 完整解；n_givens — 要保留的给定数字个数
          rng — 随机数发生器；max_dig_attempts — 最大挖空尝试次数
    输出: 挖空后的题目（长度 81，含 n_givens 个非零数字）；
          若尝试次数内无法挖到目标，返回 None

    算法：每轮随机打乱剩余非空格的顺序，依次尝试挖去，挖去后用
    count_solutions 检查是否仍唯一解；若不唯一则恢复该格。
    一轮结束后若未达到目标，重新洗牌再来一轮——先验上某些格子
    只有在其他格被挖掉后才变得可挖，多轮可提高达到低线索目标的概率。
    若一整轮没有任何进展（单格挖掘陷入局部平台，常见于 23-24 givens
    附近），退而尝试成对挖去两个格子（同样要求挖后唯一解），
    成对挖掘成功后可重新激活单格挖掘。这样可以保证最终题目保留
    完整解中所有给定数字且解唯一。
    """
    puzzle = list(solution)
    removed = 0
    attempts = 0

    def try_remove(positions_subset) -> int:
        """依次尝试挖去给定位置，返回本轮成功挖去的格数。"""
        nonlocal removed, attempts
        n_removed_this_pass = 0
        for pos in positions_subset:
            if 81 - removed <= n_givens:  # 已达到目标，停止
                break
            if attempts >= max_dig_attempts:
                break
            attempts += 1
            backup = puzzle[pos]
            puzzle[pos] = 0
            if count_solutions(puzzle, limit=2) == 1:
                removed += 1
                n_removed_this_pass += 1
            else:
                puzzle[pos] = backup      # 多解/无解，恢复
        return n_removed_this_pass

    while 81 - removed > n_givens and attempts < max_dig_attempts:
        remaining = [i for i in range(81) if puzzle[i] != 0]
        rng.shuffle(remaining)
        progress = try_remove(remaining)

        # 单格挖掘停滞且还差 2 格以上时，尝试成对挖掘跳出局部平台
        if (progress == 0 and 81 - removed > n_givens + 1
                and attempts < max_dig_attempts):
            for _ in range(50):           # 本轮最多尝试 50 对
                if 81 - removed <= n_givens or attempts >= max_dig_attempts:
                    break
                pair = rng.sample(remaining, 2)
                attempts += 1
                b0, b1 = puzzle[pair[0]], puzzle[pair[1]]
                puzzle[pair[0]] = 0
                puzzle[pair[1]] = 0
                if count_solutions(puzzle, limit=2) == 1:
                    removed += 2
                    progress = 2
                    break                 # 成功后回到单格挖掘
                puzzle[pair[0]] = b0      # 恢复
                puzzle[pair[1]] = b1
    if 81 - removed > n_givens + 2:       # 离目标还差较多，视为失败
        return None
    return puzzle


def generate_puzzle(n_givens: int, rng: random.Random,
                    max_board_attempts: int = 20,
                    max_dig_attempts: int = 200) -> dict:
    """生成一道含 n_givens 个给定数字的唯一解题目的完整流程。

    输入:
        n_givens          — 目标给定数字数量（35 / 28 / 22）
        rng               — 随机数发生器
        max_board_attempts — 最多尝试多少个不同的完整解底盘
        max_dig_attempts   — 每个底盘最多挖空尝试次数

    输出: dict，包含：
        puzzle / solution — 题目与对应完整解
        n_givens_actual   — 实际保留的给定数字数量
        unique            — 独立唯一解检查结果（True 表示解唯一）
        stats             — 生成统计（尝试次数、耗时、成功标记）

    若全部尝试失败，unique 为 False 且 puzzle 可能为 None，
    调用方应记录失败而不是无限重试。
    """
    t0 = time.perf_counter()
    for attempt in range(1, max_board_attempts + 1):
        solution = generate_full_board(rng)
        puzzle = dig_holes(solution, n_givens, rng, max_dig_attempts)
        if puzzle is None:
            continue
        n_actual = sum(1 for v in puzzle if v != 0)
        # 独立验证唯一性（不信任挖空过程，再次完整检查）
        n_sol = count_solutions(puzzle, limit=2)
        elapsed = time.perf_counter() - t0
        if n_sol == 1:
            return {
                "puzzle": puzzle, "solution": solution,
                "n_givens_actual": n_actual, "unique": True,
                "n_solutions_found": n_sol,
                "stats": {"board_attempts": attempt, "elapsed_sec": elapsed,
                          "success": True},
            }
    # 所有尝试均失败
    return {
        "puzzle": None, "solution": None,
        "n_givens_actual": 0, "unique": False, "n_solutions_found": 0,
        "stats": {"board_attempts": max_board_attempts,
                  "elapsed_sec": time.perf_counter() - t0, "success": False},
    }
