# -*- coding: utf-8 -*-
"""阶段一最小验证脚本：加载 Sudoku-DiT 并完成一次前向推理。

验证目标（对应阶段一验收条件）：
1. 官方预训练权重能够成功加载（model.safetensors + config.json）；
2. 在一道人为构造的数独题上完成一次前向推理；
3. 输出 logits 形状为 (B, 81, 9)，即 81 个位置各自的 1-9 数字分布；
4. 能解释 MASK token、数字 token 和时间步 t 的含义。

数独题与标准答案取自官方模型卡（tchauffi/sudoku-dit），
属于"人为构造 + 官方验证过"的样例。
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

# Windows 终端默认 GBK，强制 UTF-8 输出避免中文乱码
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# 将项目根目录与 vendor 目录加入模块搜索路径，使用官方未修改的源码
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor"))

from nonet.model import SudokuDiT          # 官方模型定义（未修改）
from nonet.pipeline import SudokuSolver, MASK_TOKEN, NUM_DIGITS
from nonet.schedueler import LinearScheduler

MODELS_DIR = ROOT / "models"

# 官方模型卡给出的示例题目（0 表示空格/MASK）与标准答案
PUZZLE_STR = "402609001000000000700002084000080500030005007004060930008021406005000000147030000"
SOLUTION_STR = "482659371613874295759312684971483562836295147524167938398721456265948713147536829"


def load_model(device: str = "cpu") -> SudokuDiT:
    """从本地 models/ 目录加载官方预训练 SudokuDiT。

    输入: device — 运行设备（本机无 NVIDIA GPU，使用 cpu）
    输出: 加载好权重、处于 eval 模式的 SudokuDiT 模型
    """
    with open(MODELS_DIR / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    print(f"[配置] config.json = {cfg}")
    # config.json 中的 "schedule" 属于调度器配置，不是模型构造参数，
    # SudokuDiT.__init__ 不接受该关键字，这里显式剔除
    cfg = {k: v for k, v in cfg.items() if k != "schedule"}

    model = SudokuDiT(**cfg)
    from safetensors.torch import load_file
    state_dict = load_file(str(MODELS_DIR / "model.safetensors"), device=device)
    model.load_state_dict(state_dict)
    model.to(device).eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] 参数量 = {n_params:,}（官方标称 1.28M）")
    return model


def print_board(board: torch.Tensor, title: str):
    """以 9x9 网格形式打印棋盘（board 为长度 81 的向量，0 表示空格）。"""
    print(f"--- {title} ---")
    for r in range(9):
        row = board[r * 9:(r + 1) * 9]
        print(" ".join(str(v) if v != 0 else "." for v in row.tolist()))


def main():
    device = "cpu"
    torch.manual_seed(42)

    # ---------- 1. 加载模型 ----------
    model = load_model(device)
    solver = SudokuSolver(model, LinearScheduler())

    # ---------- 2. 构造输入 ----------
    # 输入约定（来自官方源码 pipeline.py / tokenizer.py）：
    #   x 形状 (B, 81)，每格取值为 0-9；
    #   0   = [MASK] / 空格；
    #   1-9 = 数字 token，数字 d 对应模型输出类别 d-1。
    puzzle = torch.tensor([[int(c) for c in PUZZLE_STR]], device=device)  # (1, 81)
    solution = torch.tensor([int(c) for c in SOLUTION_STR], device=device)  # (81,)
    n_blank = int((puzzle == MASK_TOKEN).sum().item())
    print(f"\n[输入] 题目含 {n_blank} 个空格（MASK token id = {MASK_TOKEN}）")
    print_board(puzzle[0].cpu(), "输入题目")

    # 时间步 t 的含义（来自官方源码）：
    #   t ∈ [0, 1] 连续时间；线性调度下 alpha(t) = 1 - t 表示一个 token
    #   被保留（未掩码）的概率。t=1 表示全部掩码，t=0 表示全部确定。
    #   解码时官方用当前棋盘的实际掩码比例作为 t（忠实于线性调度）。
    t_val = n_blank / 81.0
    t = torch.tensor([t_val], device=device)
    print(f"[时间步] t = 空格比例 = {t_val:.4f}（线性调度 alpha = 1 - t）")

    # ---------- 3. 一次前向推理 ----------
    with torch.no_grad():
        logits = model(puzzle, t)  # (B, 81, 9)

    print(f"\n[输出] logits 形状 = {tuple(logits.shape)}  （应为 (1, 81, 9)）")
    assert logits.shape == (1, 81, NUM_DIGITS), "logits 维度不符合预期！"

    # softmax 得到每个位置对数字 1-9 的概率（类别 j 对应数字 j+1）
    probs = F.softmax(logits, dim=-1)  # (1, 81, 9)
    prob_sums = probs.sum(dim=-1)
    print(f"[输出] 概率形状 = {tuple(probs.shape)}，每格概率和 ∈ "
          f"[{prob_sums.min().item():.6f}, {prob_sums.max().item():.6f}]（应恒等于 1）")

    # ---------- 4. 检查预测结果与标准答案的吻合度 ----------
    conf, pred_cls = probs.max(dim=-1)          # (1, 81) 最大概率与对应类别
    pred_digit = pred_cls + 1                   # 类别 0-8 -> 数字 1-9
    blank_idx = (puzzle[0] == MASK_TOKEN).nonzero().flatten()

    print("\n[抽查] 前 8 个空格的预测（概率最高的数字 vs 标准答案）：")
    n_correct = 0
    for i in blank_idx[:8]:
        print(f"  位置 {i.item():2d}: 预测 {pred_digit[0, i].item()} "
              f"(置信度 {conf[0, i].item():.4f}) | 答案 {solution[i].item()}")
    n_correct = (pred_digit[0, blank_idx] == solution[blank_idx]).sum().item()
    print(f"[单次前向] 空格一步预测 cell accuracy = {n_correct}/{len(blank_idx)} "
          f"= {n_correct / len(blank_idx):.3f}")

    # givens 位置的输出不应影响求解（官方求解器会 clamp），这里仅观察
    given_idx = (puzzle[0] != MASK_TOKEN).nonzero().flatten()
    givens_match = (pred_digit[0, given_idx] == puzzle[0, given_idx]).sum().item()
    print(f"[givens] 模型对给定格的一步预测与题目一致数: {givens_match}/{len(given_idx)}"
          f"（求解时给定格被强制保留，不参与提交）")

    # ---------- 5. 官方解码器端到端验证 ----------
    print("\n[官方解码器] solver.solve(conf_threshold=0.999) 端到端求解：")
    solved = solver.solve(puzzle, conf_threshold=0.999, num_steps=81)
    print_board(solved[0].cpu(), "模型求解结果")
    is_valid = bool((solved[0] == solution).all().item())
    print(f"[结果] 与模型卡标准答案完全一致: {is_valid}")

    print("\n阶段一最小验证：全部通过 ✔" if is_valid else "\n求解结果与标准答案不一致，需检查！")


if __name__ == "__main__":
    main()
