# -*- coding: utf-8 -*-
"""阶段三单元测试：模型接口 + M0-M7 解码策略。

设计原则：
- 排序 / 过滤 / 冲突逻辑用 StaticPredictor（固定概率矩阵）做确定性测试；
- 与真实模型相关的维度、概率、givens 保护、NFE 用集成测试；
- 全部断言实际执行，任一失败非零退出。
"""
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from model_wrapper import SudokuDiTPredictor, StaticPredictor          # noqa: E402
from decoding_strategies import (STRATEGIES, _entropy, _argmax_digit,  # noqa: E402
                                 _same_unit, decode, select_m6_rule_filtered,
                                 select_m7_conflict_aware)
from sudoku_rules import str_to_board  # noqa: E402

# ---------------- 测试夹具 ----------------
PUZZLE = str_to_board(
    "402609001000000000700002084000080500030005007004060930008021406005000000147030000"
)
# 空棋盘 + 静态概率：位置0、1 的最高概率数字都是 1，其余位置均匀
PROBS_CONFLICT = np.full((81, 9), 1.0 / 9)
PROBS_CONFLICT[0][0] = 0.9   # 位置 0 -> 数字 1
PROBS_CONFLICT[1][0] = 0.9   # 位置 1（与 0 同行）-> 数字 1


def check(name, cond):
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {name}")
    assert cond, f"测试失败: {name}"


# ---------------- 模型接口测试（真模型，只加载一次） ----------------
predictor = None


def get_predictor():
    global predictor
    if predictor is None:
        predictor = SudokuDiTPredictor(device="cpu")
    return predictor


def test_wrapper_dims():
    """测试1-2: 接口输出维度与概率归一性。"""
    print("测试1-2: 模型接口维度 / logits->9类概率")
    p = get_predictor()
    p.reset_counters()
    probs = p.predict(PUZZLE, n_initial_blanks=53)
    check("输出形状 (81, 9)", probs.shape == (81, 9))
    sums = probs.sum(axis=1)
    check("每行概率和=1", np.allclose(sums, 1.0, atol=1e-8))
    check("概率非负", (probs >= 0).all())
    check("一次 predict 计 1 次 NFE", p.nfe == 1)
    check("记录 forward 耗时", p.last_forward_time > 0)


def test_digit_class_mapping():
    """测试3: 数字与类别映射（类别 j -> 数字 j+1）。"""
    print("测试3: 数字与类别映射")
    probs = np.full((81, 9), 0.01)
    probs[:, 4] = 0.9            # 所有位置第 4 列（类别4 -> 数字5）概率最高
    check("argmax 类别4 -> 数字5", _argmax_digit(probs[7]) == 5)
    one_hot = np.zeros(9)
    one_hot[8] = 1.0
    check("one-hot 类别8 -> 数字9", _argmax_digit(one_hot) == 9)


def test_m3_ordering():
    """测试5: M3 按原始最大置信度排序。"""
    print("测试5: M3 排序")
    probs = np.full((81, 9), 0.01)
    probs[10][2] = 0.9           # 位置10 max=0.9（数字3）
    probs[20][5] = 0.7           # 位置20 max=0.7（数字6）
    probs[30][8] = 0.5           # 位置30 max=0.5（数字9）
    board = [0] * 81
    picks = STRATEGIES["M3"](board, probs, k=2, rng=random.Random(0))
    check("k=2 取置信度最高的两个位置", [p for p, _ in picks] == [10, 20])
    check("提交的是 argmax 数字", picks[0] == (10, 3) and picks[1] == (20, 6))


def test_m4_entropy():
    """测试6: M4 熵计算与排序。"""
    print("测试6: M4 最小熵")
    uniform = np.full(9, 1.0 / 9)
    check("均匀分布熵 = ln9", abs(_entropy(uniform) - np.log(9)) < 1e-10)
    one_hot = np.zeros(9)
    one_hot[0] = 1.0
    check("one-hot 熵 = 0", _entropy(one_hot) == 0.0)
    probs = np.tile(uniform, (81, 1))
    probs[40] = one_hot          # 位置40 完全确定
    board = [0] * 81
    picks = STRATEGIES["M4"](board, probs, k=1, rng=random.Random(0))
    check("最确定的位置优先提交", picks[0][0] == 40)


def test_m5_margin():
    """测试7: M5 Margin = top1 - top2。"""
    print("测试7: M5 Margin")
    probs = np.full((81, 9), 0.01)
    probs[5][0] = 0.60
    probs[5][1] = 0.10           # margin 0.50
    probs[6][0] = 0.50
    probs[6][1] = 0.40           # margin 0.10
    board = [0] * 81
    picks = STRATEGIES["M5"](board, probs, k=1, rng=random.Random(0))
    check("Margin 大的位置优先", picks[0][0] == 5)


def test_m6_filter_renormalize():
    """测试8: M6 过滤非法数字并重新归一化。

    用真实题目 PUZZLE：位置 1 (r0c1) 的合法候选为 {5,8}，
    构造模型概率：非法数字 1 占 0.8，合法数字 5 占 0.2，
    过滤归一化后应只保留数字 5 且概率和为 1。
    """
    print("测试8: M6 规则过滤 + 归一化")
    from decoding_strategies import _legal_filtered_probs
    probs = np.zeros((81, 9))
    probs[1][0] = 0.8            # 非法数字 1
    probs[1][4] = 0.2            # 合法数字 5（列索引 4）
    filtered = _legal_filtered_probs(PUZZLE, probs)
    row, legal = filtered[1]
    check("合法候选确为 {5,8}", legal == [5, 8])
    check("非法数字概率被置 0", row[0] == 0.0)
    check("归一化后合法概率和=1", abs(row.sum() - 1.0) < 1e-10)
    check("过滤后 argmax 是合法数字 5", int(row.argmax()) + 1 == 5)


def test_m6_allows_conflict():
    """测试9: M6 不具备同轮冲突消解能力（设计使然，消融对照）。"""
    print("测试9: M6 同轮冲突不被消解")
    board = [0] * 81
    picks = select_m6_rule_filtered(board, PROBS_CONFLICT, k=2,
                                    rng=random.Random(0))
    pos_list = [p for p, _ in picks]
    check("M6 同时提交位置0和1", 0 in pos_list and 1 in pos_list)
    check("两者都提交数字1（同行冲突）",
          all(d == 1 for p, d in picks if p in (0, 1)))
    check("位置0与1确属同一单元", _same_unit(0, 1))


def test_m7_skips_conflict():
    """测试10: M7 跳过与本轮已选冲突的候选位置。"""
    print("测试10: M7 跳过同轮冲突候选")
    board = [0] * 81
    picks = select_m7_conflict_aware(board, PROBS_CONFLICT, k=2,
                                     rng=random.Random(0))
    check("位置0被提交", picks[0] == (0, 1))
    check("位置1（同行同数字）被跳过", all(p != 1 for p, _ in picks))
    for i in range(len(picks)):
        for j in range(i + 1, len(picks)):
            same_digit = picks[i][1] == picks[j][1]
            check(f"提交对 ({picks[i]}, {picks[j]}) 无冲突",
                  not (same_digit and _same_unit(picks[i][0], picks[j][0])))


def test_m7_max_k():
    """测试11: M7 最多提交 k 个位置。"""
    print("测试11: M7 提交数不超过 k")
    board = [0] * 81
    for k in (1, 2, 4, 8):
        picks = select_m7_conflict_aware(board, PROBS_CONFLICT, k=k,
                                         rng=random.Random(0))
        check(f"k={k} 时提交数 <= k 且尽量填满", len(picks) == min(k, 81))
        for i in range(len(picks)):
            for j in range(i + 1, len(picks)):
                check(f"k={k} 提交无同轮冲突",
                      not (picks[i][1] == picks[j][1]
                           and _same_unit(picks[i][0], picks[j][0])))


def test_deadlock_exit():
    """测试12: 无可提交位置 / 零候选时能正常退出，不会卡死。"""
    print("测试12: 死锁与退出路径")
    # 12a: 零候选空格 -> 主循环判失败
    board = str_to_board(
        "482659371613874295759312684971483562836295147524167938398721456265948713147536829"
    )
    board[0] = 0
    board[1] = 4                 # 让行0/列1/宫0 重新凑齐 1-9 -> 位置0 零候选
    static = StaticPredictor(np.full((81, 9), 1.0 / 9))
    r = decode(static, board, "M7", k=1, seed=42, max_rounds=50)
    check("零候选判失败", not r["success"])
    check("失败原因为零候选", "零候选" in (r["fail_reason"] or ""))
    check("轮数很少（无循环）", r["rounds"] <= 2)
    # 12b: 选择函数直接对零候选棋盘返回空
    picks = select_m7_conflict_aware(board, np.full((81, 9), 1.0 / 9),
                                     k=4, rng=random.Random(0))
    check("M7 对零候选棋盘返回空提交", picks == [])
    picks6 = select_m6_rule_filtered(board, np.full((81, 9), 1.0 / 9),
                                     k=4, rng=random.Random(0))
    check("M6 对零候选棋盘返回空提交", picks6 == [])


def test_no_infinite_loop():
    """测试13: 轮数上限防无限循环；且每轮至多一次 forward。"""
    print("测试13: 无限循环防护")
    static = StaticPredictor(np.full((81, 9), 1.0 / 9))
    static.predict = static.predict          # 保持接口
    r = decode(static, [0] * 81, "M3", k=1, seed=42, max_rounds=3)
    check("超过轮数上限即失败", not r["success"])
    check("失败原因为超过最大轮数", "最大轮数" in (r["fail_reason"] or ""))
    # 每轮恰一次 forward（NFE=3）；第 4 轮被轮数上限拦下，未发生 forward。
    # 轮数恰比 NFE 多 1——这正是"NFE 与解码轮数必须分别记录"的原因
    # （成功求解时二者才相等）
    check("NFE == 3（每轮恰一次 forward）", r["nfe"] == 3)
    check("轮数 == NFE + 1（上限检查在 forward 前）", r["rounds"] == r["nfe"] + 1)


def test_nfe_rounds():
    """测试14: NFE 与解码轮数记录正确（真模型，一道题）。"""
    print("测试14: NFE / 轮数记录（真模型）")
    p = get_predictor()
    r = decode(p, PUZZLE, "M3", k=2, seed=42, max_rounds=200)
    check("求解成功", r["success"])
    check("NFE == 轮数 == 提交记录长度",
          r["nfe"] == r["rounds"] == len(r["round_submissions"]))
    check("每轮提交数 <= k", all(c <= 2 for c in r["round_submissions"]))
    r0 = decode(p, PUZZLE, "M0", max_rounds=200)
    check("M0 的 NFE 恒为 0", r0["nfe"] == 0)


def test_givens_protection_all_methods():
    """测试4: M0-M7 全方法集成跑一道题，givens 永不覆盖、能正常终止。"""
    print("测试4: 全方法 givens 保护集成测试（真模型）")
    p = get_predictor()
    for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        r = decode(p, PUZZLE, m, k=1, seed=42, max_rounds=200)
        check(f"{m} givens 未被修改", r["violations"]["givens_preserved"])
        check(f"{m} 正常终止（rounds<=200, NFE<=200）",
              r["rounds"] <= 200 and r["nfe"] <= 200)


def main():
    tests = [test_wrapper_dims, test_digit_class_mapping, test_m3_ordering,
             test_m4_entropy, test_m5_margin, test_m6_filter_renormalize,
             test_m6_allows_conflict, test_m7_skips_conflict, test_m7_max_k,
             test_deadlock_exit, test_no_infinite_loop, test_nfe_rounds,
             test_givens_protection_all_methods]
    for t in tests:
        t()
    print(f"\n全部 {len(tests)} 组单元测试通过 ✔")


if __name__ == "__main__":
    main()
