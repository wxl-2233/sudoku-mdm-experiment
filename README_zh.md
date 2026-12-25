# 面向数独的掩码扩散模型冲突感知解码

**Conflict-Aware Decoding for Sudoku with Masked Diffusion Models**

在统一的掩码扩散模型与同一批数独题目上，比较 8 种解码策略（随机/固定顺序、置信度排序、规则过滤、冲突感知提交），分析解码顺序、局部约束处理与推理成本对端到端求解表现的影响。课程研究实验项目。

[English README](README.md)

## 项目简介

掩码扩散模型（Masked Diffusion Models, MDM）推理时可以自由选择"先填哪个位置"，但不同解码顺序与提交策略对生成质量的影响，在结构化离散任务上缺乏系统的对照研究。数独是一个约束完全显式、可廉价判定的约束满足问题（CSP），适合把"神经网络预测的置信度"与"显式规则约束"严格分离并分别注入解码过程。

本项目固定使用 Hugging Face 上的预训练模型 **Sudoku-DiT**（约 1.28M 参数，[模型卡](https://huggingface.co/tchauffi/sudoku-dit)，Apache-2.0），**不训练、不微调任何权重**，在 90 道经独立唯一解检查的数独题上比较 8 种解码策略（M0–M7）与 4 种每轮提交数量（k=1/2/4/8），共 1260 条正式运行记录。项目不提出新的扩散模型。

**主要结论**：

- 置信度类排序策略（成功率 85.6%–86.7%）大幅优于随机顺序（13.3%）、固定顺序（18.9%）与纯规则裸单数基线（27.8%）；
- 逐格规则过滤与同轮冲突消解（M7）能完全消除同轮提交冲突（违规数 0），但在本实验中没有显著提升端到端成功率（k=8 时仅多 2 题，McNemar p=0.5，Bootstrap CI 含 0）；
- k 每翻倍，模型前向调用次数（NFE）近似减半，但成功率随之下降，存在明确的准确率—调用次数权衡。

## 研究问题

- **RQ1**：同一模型权重下，不同置信度类解码顺序（最大置信度 / 最小熵 / 最大 Margin）的效果有何差异？
- **RQ2**：加入数独规则约束能否改善求解成功率？逐格规则过滤与同轮冲突感知提交分别发挥什么作用？
- **RQ3**：每轮提交数量 k 对求解成功率与推理成本（NFE）有什么影响？

## 方法：M0–M7

| 方法 | 说明 |
|---|---|
| M0 | Naked Single 纯规则基线（无模型、无回溯，无法推进记 stalled） |
| M1 | 随机位置顺序（固定种子） |
| M2 | 固定从左到右位置顺序 |
| M3 | 最大原始置信度 $\max_d P_i(d)$ 降序 |
| M4 | 最小预测熵 $H_i=-\sum_d P_i(d)\ln P_i(d)$ 升序 |
| M5 | 最大 Margin（top1 − top2 概率差）降序 |
| M6 | 逐格合法候选过滤（非法概率置零并归一化）+ 最大合法置信度排序 |
| M7 | M6 + 同轮冲突感知贪心提交（最多 k 个，冲突即跳过该位置，不换第二候选） |

**M6 与 M7 的关键区别**：M6 只保证"每个提交单独看合法"，同一轮被选中的多个位置之间**不做**冲突检查，因此仍可能同轮提交相互冲突的数字；M7 在 M6 的排序上贪心选择最多 k 个位置，新提交不得与当前棋盘及本轮已选位置在行、列、宫上冲突。两者都不回溯、不 remask、不修改已提交内容。M3–M5 使用模型原始概率，M6/M7 使用过滤后重新归一化的概率。

## 实验结果

总体结果（k=1，n=90 道唯一解数独，成功率 = 完整且合法且保留 givens 的题目占比）：

| 方法 | M0 | M1 | M2 | M3 | M4 | M5 | M6 | M7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 成功率 | 27.8% | 13.3% | 18.9% | 86.7% | 86.7% | 85.6% | 86.7% | 86.7% |

M6/M7 在不同 k 下（n=90/设置）：

| k | M6 | M7 | M6 违规记录数 | M7 违规记录数 |
|---|---:|---:|---:|---:|
| 1 | 86.7% | 86.7% | 0 | 0 |
| 2 | 85.6% | 85.6% | 6 | 0 |
| 4 | 80.0% | 80.0% | 10 | 0 |
| 8 | 67.8% | 70.0% | 18 | 0 |

必须说明：**M7 在 k=2/4/8 下确实消除了同轮冲突（违规恒为 0），但没有证据证明它显著提高了端到端求解成功率**（k=8 时 McNemar 精确检验 p=0.5，配对 Bootstrap 95% CI [0, 0.0556] 含 0）；k 增大时 NFE 从约 49 降至约 6，但成功率同步下降。

![总体成功率](paper/figures/fig1_overall_success_rate.png)

![不同线索密度](paper/figures/fig2_success_by_clue_density.png)

![k 对成功率的影响](paper/figures/fig3_success_by_k.png)

![约束违规对比](paper/figures/fig4_constraint_violations.png)

更多图表见 [`paper/figures/`](paper/figures/)，统计口径见 [`paper/experiment_statistics.md`](paper/experiment_statistics.md)。

## 环境安装

已验证环境：Windows 11 + Conda，Python 3.10.20，PyTorch 2.14.1+cpu（CPU 环境）。

```bash
git clone <repository-url>
cd sudoku-mdm-experiment

# 任选其一创建环境
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

## 模型下载

模型权重 **不入库**（见 `.gitignore`）。运行前从 Hugging Face 下载并放入 `models/`：

- 模型页面：<https://huggingface.co/tchauffi/sudoku-dit>（Apache-2.0 许可）
- 需要文件：`model.safetensors` 与 `config.json`
- 若 huggingface.co 直连不通，可使用镜像：

```bash
mkdir -p models
curl -L -o models/model.safetensors https://hf-mirror.com/tchauffi/sudoku-dit/resolve/main/model.safetensors
curl -L -o models/config.json https://hf-mirror.com/tchauffi/sudoku-dit/resolve/main/config.json
```

`vendor/nonet/` 为官方源码（Apache-2.0），已随仓库提供，无需额外克隆。

## 运行方式

```bash
python scripts/check_environment.py     # 环境检查
python scripts/test_model.py            # 阶段一：模型加载与前向验证（需 models/ 权重）
python scripts/test_rules.py            # 阶段二：规则工具单元测试
python scripts/test_decoding.py         # 阶段三：解码策略单元测试
python scripts/generate_dataset.py debug   # 生成 10 道调试题（data/debug/）
python scripts/generate_dataset.py smoke   # 生成 30 道冒烟题（data/smoke/）
python scripts/generate_dataset.py formal  # 生成 90 道正式题（data/formal/，种子 20261225）
python scripts/run_one_puzzle.py        # 单题 M0–M7 演示
python scripts/run_formal_experiment.py  # 正式实验（90 题 × 14 设置，CPU 约 3 分钟）
python scripts/make_paper_outputs.py    # 从原始 JSON 重新生成论文图表与表格
python scripts/build_docx.py            # 由 paper/main.md 构建 paper/main.docx
```

**注意**：正式实验已经完成，结果保存在 `results/raw/phase5_formal.json`（1260 条）。重新运行 `run_formal_experiment.py` 会用相同数据/模型/种子产生**新的**记录文件并覆盖该 JSON；如需保留原始结果请先备份。`run_smoke_test.py`（冒烟测试）与 `audit_phase5.py`（结果复核）亦可选运行。

## 实验复现说明

| 项 | 值 |
|---|---|
| Python / PyTorch | 3.10.20 / 2.14.1+cpu |
| 模型 | tchauffi/sudoku-dit（1,282,185 参数，hidden 128 / heads 4 / blocks 4） |
| 设备 | CPU（正式实验在 CPU 运行，总耗时约 191s；耗时不代表 GPU 性能） |
| 数据集 | 90 道唯一解数独（high 35×30 / mid 28×30 / low 24×30 givens），种子 20261225 |
| 解码种子 | 42（`config.yaml`） |
| 运行量 | 14 设置 × 90 题 = 1260 条记录（M6/M7 k=1 不重复计入） |
| 指标 | 成功率（完整+合法+givens 保留）、NFE、解码轮数、违规记录数/冲突总计、运行时间 |
| 统计检验 | Wilson 95% CI；M6/M7 同题配对 McNemar 精确检验与配对 Bootstrap（种子 42，10000 次） |
| 原始结果 | `results/raw/phase5_formal.json`；汇总 `results/tables/phase5_*.csv` |

调试集（`data/debug/`，10 题）与冒烟测试集（`data/smoke/`，30 题）仅用于开发验证，**正式结论只来自 formal 集**；阶段四冒烟结果见 `results/raw/phase4_smoke.json`，与正式结果分开保存。

## 论文与引用

- 论文（中文初稿）：[`paper/main.md`](paper/main.md) / [`paper/main.docx`](paper/main.docx)
- 参考文献：[`paper/references.md`](paper/references.md)（GB/T 7714）/ [`paper/references.bib`](paper/references.bib)
- 相关工作初稿与文献核查记录：[`paper/related_work.md`](paper/related_work.md) / [`paper/literature_review.md`](paper/literature_review.md)
- 图表：[`paper/figures/`](paper/figures/)、[`paper/tables/`](paper/tables/)、[`paper/figure_captions.md`](paper/figure_captions.md)

## 许可证

- 本项目实验代码：许可证待定（建议 MIT，待确认后补充 LICENSE 文件）。
- `vendor/nonet/`（Sudoku-DiT 官方源码）与模型权重：Apache-2.0，版权归 Thibaut Chauffier 所有；本项目不主张对模型权重与官方代码的任何权利。

## 目录结构

```text
├── README.md / README_zh.md
├── requirements.txt / config.yaml / .gitignore
├── src/            # 规则工具、生成器、模型封装、M0–M7 解码策略、评估器
├── scripts/        # 环境检查、测试、数据生成、实验运行、图表生成、论文构建
├── models/         # 模型权重（不入库）与模型卡
├── vendor/nonet/   # Sudoku-DiT 官方源码（Apache-2.0）
├── data/           # debug / smoke / formal 三个数据集
├── results/        # raw 逐题记录 + tables 汇总
└── paper/          # 论文、图表、表格、文献
```
