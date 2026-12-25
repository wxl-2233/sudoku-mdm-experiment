# -*- coding: utf-8 -*-
"""数独规则工具自动测试（阶段二验收用）。

覆盖：
1. 正常合法完整棋盘 —— 无冲突、判定成功；
2. 人工制造行冲突 —— 能识别且计为行冲突；
3. 人工制造列冲突 —— 能识别且计为列冲突；
4. 人工制造宫冲突 —— 能识别且计为宫冲突；
5. 候选数字计算 —— 已知答案的格子核对候选集；
6. givens 被修改的情况 —— 成功判定必须失败；
7. 唯一解与多解题目的识别 —— count_solutions 分别返回 1 / >=2；
8. 生成器生成的题目 —— 完整解合法、题目合法、题目是完整解子集。

所有断言实际执行，任一失败则脚本非零退出。
"""
import random
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from sudoku_rules import (UNITS, board_to_str, candidates, check_success,  # noqa: E402
                          count_conflicts, givens_preserved, is_complete,
                          is_valid_board, str_to_board)
from sudoku_generator import (count_solutions, generate_full_board,  # noqa: E402
                              generate_puzzle)

# 一道已知合法完整解（来自官方模型卡示例的标准答案）
VALID_SOLUTION = str_to_board(
    "482659371613874295759312684971483562836295147524167938398721456265948713147536829"
)


def check(name: str, cond: bool):
    """记录一条测试结果；cond 为 False 时立即抛出 AssertionError。"""
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}")
    assert cond, f"测试失败: {name}"


def test_valid_board():
    print("测试1: 正常合法完整棋盘")
    conf = count_conflicts(VALID_SOLUTION)
    check("无行冲突", conf["row_conflicts"] == 0)
    check("无列冲突", conf["col_conflicts"] == 0)
    check("无宫冲突", conf["box_conflicts"] == 0)
    check("棋盘合法", is_valid_board(VALID_SOLUTION))
    check("棋盘已满", is_complete(VALID_SOLUTION))
    res = check_success(VALID_SOLUTION, VALID_SOLUTION)
    check("成功判定为 True", res["success"])


def test_row_conflict():
    print("测试2: 人工制造行冲突")
    b = list(VALID_SOLUTION)
    # 第 0 行已有数字 4（位置0），把位置 2 的 2 改成 4，制造行内重复。
    # 由于合法完整解中每列、每宫也恰好含 1-9，数字 4 在位置 2 的
    # 同列（位置 47）和同宫中必然各出现一次，因此一次修改会同时
    # 产生行、列、宫各 1 次冲突——这正是统计口径独立、不合并的意义。
    assert b[0] == 4 and b[2] == 2
    b[2] = 4
    conf = count_conflicts(b)
    check("检测到 1 次行冲突", conf["row_conflicts"] == 1)
    check("同列的 4 被识别（列冲突 1 次）", conf["col_conflicts"] == 1)
    check("同宫的 4 被识别（宫冲突 1 次）", conf["box_conflicts"] == 1)
    check("棋盘被判为不合法", not is_valid_board(b))
    check("成功判定为 False", not check_success(VALID_SOLUTION, b)["success"])


def test_col_conflict():
    print("测试3: 人工制造列冲突")
    b = list(VALID_SOLUTION)
    # 位置 0 (r0c0) = 4 与位置 9 (r1c0) 同列；把位置 9 改成 4 制造列冲突
    # （位置 0、9 也同属第 0 宫，因此同时产生宫冲突，这里只断言列冲突口径）
    assert b[0] == 4 and b[9] == 6
    b[9] = 4
    conf = count_conflicts(b)
    check("检测到 1 次列冲突", conf["col_conflicts"] == 1)
    check("棋盘被判为不合法", not is_valid_board(b))


def test_box_conflict():
    print("测试4: 人工制造宫冲突")
    b = list(VALID_SOLUTION)
    # 位置 0 (r0c0) = 4 与位置 10 (r1c1) = 1 同属第 0 宫；把位置 10 改成 4
    assert b[0] == 4 and b[10] == 1
    b[10] = 4
    conf = count_conflicts(b)
    check("检测到 1 次宫冲突", conf["box_conflicts"] == 1)
    check("棋盘被判为不合法", not is_valid_board(b))


def test_candidates():
    print("测试5: 候选数字计算")
    # 从完整解挖掉位置 0 的 4，候选集应恰好是 {4}（其余 8 个数字都在行列宫中）
    b = list(VALID_SOLUTION)
    b[0] = 0
    c = candidates(b, 0)
    check(f"挖掉唯一候选位置后候选 = {c}", c == [4])
    # 全空棋盘任意位置的候选应为 1-9 全部
    empty = [0] * 81
    c_empty = candidates(empty, 40)
    check("全空棋盘候选为 1-9", c_empty == list(range(1, 10)))
    # 非空位置候选为空列表
    check("非空位置候选为空", candidates(VALID_SOLUTION, 0) == [])
    # 构造一个"隐性唯一候选"：挖掉 r0c0(=4) 和 r0c1(=8) 后，
    # 位置 0 的行内缺 {4,8}，但其第 0 列仍含 8（r4c0=8），
    # 因此位置 0 的候选实际只剩 [4]——位置 1 才是双候选 {4,8}
    b2 = list(VALID_SOLUTION)
    b2[0] = 0
    b2[1] = 0
    c2 = candidates(b2, 0)
    check(f"隐性唯一候选: 位置0候选 = {c2}", c2 == [4])
    # 构造多候选：只填入第 0 行（4 8 2 6 5 9 3 7 1），其余全空。
    # 位置 9 (r1c0)：行内无数、列内见 {4}、宫内见 {4,8,2}，
    # 候选应为 1-9 中去掉 {2,4,8} 的 6 个数字
    b3 = [0] * 81
    b3[0:9] = VALID_SOLUTION[0:9]
    c4 = candidates(b3, 9)
    check(f"多候选: 位置9候选 = {c4}", c4 == [1, 3, 5, 6, 7, 9])


def test_givens_protection():
    print("测试6: givens 被修改的情况")
    # 以合法完整解为 givens，把一个 given 改错
    puzzle = list(VALID_SOLUTION)
    board = list(VALID_SOLUTION)
    board[5] = (board[5] % 9) + 1       # 修改位置 5 的给定数字
    check("givens_preserved 检测出修改", not givens_preserved(puzzle, board))
    res = check_success(puzzle, board)
    check("成功判定为 False", not res["success"])
    check("失败原因含 givens 被修改", res["givens_preserved"] is False)
    # 棋盘未填满时也必须失败
    partial = list(VALID_SOLUTION)
    partial[0] = 0
    check("含空格不判成功", not check_success(VALID_SOLUTION, partial)["complete"])


def test_uniqueness():
    print("测试7: 唯一解 / 多解 / 无解识别")
    # 唯一解：官方示例题
    p_unique = str_to_board(
        "402609001000000000700002084000080500030005007004060930008021406005000000147030000"
    )
    check("官方示例题唯一解 (n=1)", count_solutions(p_unique, limit=2) == 1)
    # 多解：只保留第一行的 5 个 givens，必然多解
    p_multi = [0] * 81
    p_multi[0], p_multi[1], p_multi[2], p_multi[3], p_multi[4] = 4, 8, 2, 6, 5
    n_multi = count_solutions(p_multi, limit=2)
    check(f"稀疏题多解 (n={n_multi} >= 2)", n_multi >= 2)
    # 无解：第一行放入两个 4
    p_none = [0] * 81
    p_none[0], p_none[1] = 4, 4
    check("矛盾题无解 (n=0)", count_solutions(p_none, limit=2) == 0)
    # 完整解本身唯一
    check("完整棋盘唯一解", count_solutions(VALID_SOLUTION, limit=2) == 1)


def test_generator():
    print("测试8: 生成器端到端（含种子可复现性）")
    t0 = time.perf_counter()
    r1 = generate_puzzle(28, random.Random(123), max_board_attempts=3)
    t_gen = time.perf_counter() - t0
    check("生成成功", r1["unique"])
    check("givens 数量接近目标", abs(r1["n_givens_actual"] - 28) <= 1)
    check("完整解合法", is_valid_board(r1["solution"]))
    check("题目初始合法", is_valid_board(r1["puzzle"]))
    check("题目是完整解的子集",
          all(p == 0 or p == s for p, s in zip(r1["puzzle"], r1["solution"])))
    check("独立复查唯一解", count_solutions(r1["puzzle"], limit=2) == 1)
    check("用题目+完整解判成功", check_success(r1["puzzle"], r1["solution"])["success"])
    print(f"  [信息] 28 givens 单题生成耗时 {t_gen:.2f}s，挖空尝试 {r1['stats']}")

    # 相同种子应生成完全相同的题目（可复现）
    r2 = generate_puzzle(28, random.Random(123), max_board_attempts=3)
    check("相同种子可复现", r2["unique"] and r2["puzzle"] == r1["puzzle"])
    # 不同种子应生成不同题目
    r3 = generate_puzzle(28, random.Random(456), max_board_attempts=3)
    check("不同种子生成不同题目", r3["unique"] and r3["puzzle"] != r1["puzzle"])


def main():
    tests = [test_valid_board, test_row_conflict, test_col_conflict,
             test_box_conflict, test_candidates, test_givens_protection,
             test_uniqueness, test_generator]
    t0 = time.perf_counter()
    for t in tests:
        t()
    elapsed = time.perf_counter() - t0
    print(f"\n全部 {len(tests)} 组测试通过，总耗时 {elapsed:.2f}s ✔")


if __name__ == "__main__":
    main()
