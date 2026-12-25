# -*- coding: utf-8 -*-
"""数独规则工具模块。

棋盘统一表示为长度为 81 的列表 / numpy 数组（按行展平），0 表示空格，1-9 表示数字。

提供功能：
1. 棋盘合法性检查（行、列、3x3 宫是否有重复数字）；
2. 行 / 列 / 宫冲突统计（明确统计口径，避免重复计数）；
3. 指定空格的合法候选数字计算；
4. givens 保护检查（给定数字是否被修改）；
5. 最终成功判定（无空格 + 行列宫合法 + givens 未被修改）。
"""
from typing import List, Sequence

# 每个位置所属的行号、列号、宫号（0 起始），预计算避免重复计算
ROWS = [i // 9 for i in range(81)]
COLS = [i % 9 for i in range(81)]
BOXES = [(ROWS[i] // 3) * 3 + COLS[i] // 3 for i in range(81)]


def _units():
    """返回全部 27 个单元（9 行 + 9 列 + 9 宫），每个单元是其 9 个位置的索引列表。"""
    units = []
    units += [[r * 9 + c for c in range(9)] for r in range(9)]          # 行
    units += [[r * 9 + c for r in range(9)] for c in range(9)]          # 列
    for br in range(3):
        for bc in range(3):
            units.append([(br * 3 + dr) * 9 + (bc * 3 + dc)
                          for dr in range(3) for dc in range(3)])       # 宫
    return units


UNITS = _units()


def count_conflicts(board: Sequence[int]) -> dict:
    """统计棋盘中的规则冲突数量。

    统计口径：对每个单元（行/列/宫）分别统计"出现了重复的非零数字"的
    不同数字种数。例如一行中数字 5 出现 3 次，只计 1 次行冲突；
    一行中 5 和 7 都重复，计 2 次行冲突。跨单元不合并，
    因此一个数字可能同时产生行冲突和列冲突，这是有意为之
    （三种冲突分别报告）。

    输入: board — 长度 81，0 表示空格
    输出: dict，包含 row / col / box 冲突数及冲突数字明细
    """
    board = list(board)
    row_conf, col_conf, box_conf = 0, 0, 0
    details = {"row": [], "col": [], "box": []}

    for ui, unit in enumerate(UNITS):
        seen = {}
        for pos in unit:
            v = board[pos]
            if v != 0:
                seen.setdefault(v, []).append(pos)
        dups = {v: ps for v, ps in seen.items() if len(ps) > 1}
        if ui < 9:
            row_conf += len(dups)
            details["row"].append(dups)
        elif ui < 18:
            col_conf += len(dups)
            details["col"].append(dups)
        else:
            box_conf += len(dups)
            details["box"].append(dups)

    return {
        "row_conflicts": row_conf,
        "col_conflicts": col_conf,
        "box_conflicts": box_conf,
        "total_conflicts": row_conf + col_conf + box_conf,
        "details": details,
    }


def is_valid_board(board: Sequence[int]) -> bool:
    """检查棋盘当前状态是否合法（无行列宫冲突）。

    允许存在空格；只检查是否有重复数字。
    """
    return count_conflicts(board)["total_conflicts"] == 0


def is_complete(board: Sequence[int]) -> bool:
    """检查棋盘是否已填满（无空格）。"""
    return all(v != 0 for v in board)


def candidates(board: Sequence[int], pos: int) -> List[int]:
    """计算指定空格的合法候选数字。

    输入: board — 长度 81；pos — 位置索引 0-80（该位置必须为空格）
    输出: 按升序排列的合法候选数字列表（1-9 中未在同行、同列、同宫出现过的数字）
    """
    board = list(board)
    if board[pos] != 0:
        return []
    used = set(board[r * 9 + COLS[pos]] for r in range(9))      # 同列
    used |= set(board[ROWS[pos] * 9 + c] for c in range(9))     # 同行
    box = BOXES[pos]
    used |= set(board[p] for p in range(81) if BOXES[p] == box)  # 同宫
    return [d for d in range(1, 10) if d not in used]


def all_empty_candidates(board: Sequence[int]):
    """计算所有空格的候选数字。

    输出: dict {位置索引: 候选数字列表}，仅包含空格。
    """
    return {i: candidates(board, i) for i in range(81) if board[i] == 0}


def givens_preserved(puzzle: Sequence[int], board: Sequence[int]) -> bool:
    """检查原始给定数字（givens）是否被完整保留。

    输入: puzzle — 原始题目（0 表示空格）；board — 待检查的棋盘
    输出: 所有非零 givens 在 board 中保持不变则返回 True
    """
    return all(board[i] == v for i, v in enumerate(puzzle) if v != 0)


def check_success(puzzle: Sequence[int], board: Sequence[int]) -> dict:
    """最终成功判定。

    必须同时满足：
    1. 棋盘无空格；
    2. 行、列、3x3 宫均无重复数字；
    3. 原始 givens 未被修改。

    输出: dict，包含 success 布尔值与各项明细（供 evaluator 使用）
    """
    conf = count_conflicts(board)
    complete = is_complete(board)
    preserved = givens_preserved(puzzle, board)
    success = complete and conf["total_conflicts"] == 0 and preserved
    return {
        "success": success,
        "complete": complete,
        "givens_preserved": preserved,
        **{k: v for k, v in conf.items() if k != "details"},
    }


def board_to_str(board: Sequence[int]) -> str:
    """棋盘转 81 字符字符串（0 显示为 .），便于保存和打印。"""
    return "".join(str(v) if v != 0 else "." for v in board)


def str_to_board(s: str) -> List[int]:
    """81 字符字符串转棋盘（'.' 或 '0' 视为空格）。"""
    s = s.strip()
    return [0 if c in ".0" else int(c) for c in s]
