# -*- coding: utf-8 -*-
"""Sudoku-DiT 统一推理接口。

对阶段一已验证的官方模型做薄封装，为 M1-M7 解码策略提供统一调用方式：

- 输入: 当前棋盘（长度 81 的列表，0 = 空格/MASK，1-9 = 数字）；
- 输出: (81, 9) 的 numpy 概率矩阵，每一行是该位置属于数字 1-9 的概率
        （类别 j 对应数字 j+1）；
- 时间步 t = 当前空格数 / 该题初始空格数（与官方自适应解码器一致）。
  注意三个概念不要混淆：
    空格比例 = 当前空格数 / 初始空格数 = t；
    已填比例 = 1 - t（初始空格中已被填掉的比例）；
    保留概率 alpha(t) = 1 - t（线性调度下某个 token 保持未掩码的概率，
    在 t=1 时全掩码、t=0 时全确定）。
  解码从满空格（t=1）走向完成（t→0），因此本接口的 t 随解码推进递减。
- 推理使用 eval() + torch.no_grad()，模型实例全程复用，不重新加载；
- 真实记录 forward 调用次数（NFE）与累计 forward 耗时。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "vendor"))

from nonet.model import SudokuDiT  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

MODELS_DIR = ROOT / "models"


class SudokuDiTPredictor:
    """Sudoku-DiT 统一推理器（每个实验进程只应创建一个实例）。"""

    def __init__(self, device: str = "cpu"):
        with open(MODELS_DIR / "config.json", encoding="utf-8") as f:
            cfg = json.load(f)
        cfg.pop("schedule", None)  # config.json 中的调度器字段不属于模型构造参数
        self.model = SudokuDiT(**cfg)
        state_dict = load_file(str(MODELS_DIR / "model.safetensors"), device=device)
        self.model.load_state_dict(state_dict)
        self.model.to(device).eval()   # 推理模式：关闭 dropout 等训练行为

        self.device = device
        self.nfe = 0                   # Number of Function Evaluations（forward 次数）
        self.forward_time_total = 0.0  # 累计 forward 耗时（秒）
        self.last_forward_time = 0.0

    def predict(self, board, n_initial_blanks: int) -> np.ndarray:
        """执行一次前向推理，返回 81 个位置的数字概率。

        输入: board — 长度 81 的列表/数组，0 表示空格；
              n_initial_blanks — 该题初始空格数（用于把 t 归一到 1→0）
        输出: (81, 9) numpy 数组，[i, j] = 位置 i 是数字 j+1 的概率。
              调用方只应读取当前空格对应的行；给定格子的输出行不参与解码。
        """
        blanks = sum(1 for v in board if v == 0)
        # t = 当前空格比例（相对初始空格）；棋盘全部填完时 t=0
        t_val = blanks / max(n_initial_blanks, 1)
        x = torch.tensor([list(board)], dtype=torch.long, device=self.device)
        t = torch.tensor([t_val], dtype=torch.float32, device=self.device)

        start = time.perf_counter()
        with torch.no_grad():              # 推理关闭梯度，省内存、提速
            logits = self.model(x, t)      # (1, 81, 9)
        self.last_forward_time = time.perf_counter() - start
        self.forward_time_total += self.last_forward_time
        self.nfe += 1

        probs = F.softmax(logits, dim=-1)[0]           # (81, 9)
        return probs.cpu().numpy().astype(np.float64)

    def reset_counters(self):
        """清空 NFE 与耗时计数（每道新题开始前调用）。"""
        self.nfe = 0
        self.forward_time_total = 0.0
        self.last_forward_time = 0.0


class StaticPredictor:
    """测试用的假预测器：返回固定概率矩阵，用于单元测试解码逻辑。

    输入构造: probs — 形状 (81, 9) 的数组，[i, j] = 位置 i 是数字 j+1 的概率。
    不验证行和是否为 1，方便构造极端用例。
    """

    def __init__(self, probs):
        self.probs = np.asarray(probs, dtype=np.float64)
        self.nfe = 0
        self.forward_time_total = 0.0
        self.last_forward_time = 0.0

    def predict(self, board, n_initial_blanks: int) -> np.ndarray:
        self.nfe += 1
        return self.probs

    def reset_counters(self):
        self.nfe = 0
