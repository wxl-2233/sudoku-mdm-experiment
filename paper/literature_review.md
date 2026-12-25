# 文献核查记录（阶段六 · 第二步）

> 核查日期：2026-12-25。核查方式：访问官方会议出版页面 / arXiv 页面 / 模型卡原文。
> 标注说明：**【官方页面+摘要】** = 核实了出版信息、作者与摘要，未逐页精读 PDF 全文；
> **【全文】** = 获取并阅读了完整文本。所有结论性描述均不超出所核实范围。

---

## 1. Kim et al., Train for the Worst, Plan for the Best: Understanding Token Ordering in Masked Diffusions

- **状态**：【官方页面+摘要】[PMLR v267 官方页面](https://proceedings.mlr.press/v267/kim25ah.html)
- **作者**：Jaeyeon Kim, Kulin Shah, Vasilis Kontonis, Sham M. Kakade, Sitan Chen
- **发表**：ICML 2025（PMLR 267: 30749–30768）
- **研究问题**：掩码扩散模型（MDM）训练时必须学习指数级多的填充子问题，但推理时可以任意顺序解码；论文研究这两个效应如何权衡。
- **核心方法**：理论+实证分析 MDM 的训练难度；提出自适应 token 解码顺序策略。
- **关键结论（摘要层面）**：在数独等逻辑谜题上，自适应推理顺序可将预训练 MDM 求解准确率从 <7% 提升到约 90%。
- **与本研究的关系**：直接说明"解码顺序对 MDM 求解数独至关重要"，是本研究 M1–M5 顺序对比的最直接动机文献；其自适应顺序基于模型自身信号，与本研究 M3 类似但具体策略不同。
- **可用于支撑**：MDM 解码顺序研究价值、数独作为测试任务的有效性。
- **不能直接用于支撑**：其 <7%→90% 的数字是其模型与设置下的结果，不得写成本研究的结果。

## 2. Ye et al., Beyond Autoregression: Discrete Diffusion for Complex Reasoning and Planning

- **状态**：【官方页面+摘要】[ICLR 2025 官方页面](https://proceedings.iclr.cc/paper_files/paper/2025/hash/c1b3d1e2cf53bb28cabd801bd58b3521-Abstract-Conference.html)；作者列表经 [OpenReview/ICLR 虚拟会议页面](https://iclr.cc/virtual/2025/session/31973) 交叉核实
- **作者**：Jiacheng Ye, Jiahui Gao, Shansan Gong, Lin Zheng, Xin Jiang, Zhenguo Li, Lingpeng Kong
- **发表**：ICLR 2025（Poster）
- **研究问题**：自回归模型在复杂推理与长期规划任务上存在困难；离散扩散是否是替代方案。
- **核心方法**：从"子目标不均衡"（subgoal imbalance）视角分析，提出多粒度扩散建模（MGDM），在训练时按难度优先学习子目标。
- **关键结论（摘要层面）**：在 Countdown、数独、布尔可满足性问题（SAT）上无搜索即显著超过自回归模型（数独 100% 对 20.7%）。
- **与本研究的关系**：证明离散扩散适合数独等结构化推理任务；但其改进在训练阶段（MGDM），本研究完全不动模型权重、只改推理解码。
- **可用于支撑**：离散扩散 × 结构化推理任务的背景。
- **不能直接用于支撑**：其成功率数字不可移植；其方法需要训练，与本研究免训练定位不同。

## 3. Wang et al., Remasking Discrete Diffusion Models with Inference-Time Scaling

- **状态**：【官方页面+摘要】[NeurIPS 2025 官方页面](https://proceedings.neurips.cc/paper_files/paper/2025/hash/d877ea0dd78bdbe54830670618c1de09-Abstract-Conference.html)；作者经 [arXiv:2503.00307](https://arxiv.org/abs/2503.00307) 核实
- **作者**：Guanghan Wang, Yair Schiff, Subham Sekhar Sahoo, Volodymyr Kuleshov
- **发表**：NeurIPS 2025
- **研究问题**：掩码离散扩散中 token 一旦生成就不能修改，丧失了迭代精修能力。
- **核心方法**：ReMDM——从自定义重掩码（remasking）反向过程推导的采样器，可对已解码 token 重新掩码修改，实现推理时计算扩展（inference-time compute scaling）。
- **与本研究的关系**：代表"修改已提交内容"的路线；本研究 M7 明确不回溯、不重掩码、不修改已提交格子，是与之对照的"单向提交"路线。
- **可用于支撑**：推理时策略空间的重掩码方向；说明本研究选择不重掩码的边界。
- **不能直接用于支撑**：其语言/分子任务上的结论不可直接推广到数独。

## 4. Chen et al., Beyond Confidence: Adaptive and Coherent Decoding for Diffusion Language Models

- **状态**：【官方页面+摘要】[PMLR v306 官方页面](https://proceedings.mlr.press/v306/chen26ci.html)
- **作者**：Kecheng Chen, Ziru Liu, Xijia Tao, Hui Liu, Xinyu Fu, Suiyun Zhang, Dandan Tu, Lingpeng Kong, Rui Liu, Haoliang Li
- **发表**：ICML 2026（PMLR 306: 15658–15677）
- **研究问题**：现有扩散语言模型推理依赖局部即时的置信度/熵指标，缺乏更可靠的视角。
- **核心方法**：Coherent Contextual Decoding（CCD）——利用历史上下文近似 token 预测的边际分布，早期拒绝次优路径；在高度并行解码下性能退化更温和。
- **与本研究的关系**：同样关注"每轮提交哪些 token"，且指出局部置信度的局限；本研究 M3/M4/M5 正是局部置信度类指标的对照组。
- **可用于支撑**：局部置信度指标是已有基线、存在已知局限。
- **不能直接用于支撑**：CCD 需要历史上下文重放机制，本研究未实现，不得描述为本研究的方法。

## 5. Li et al., The Confidence Paradox: Unveiling the Latent Discriminative Power of Diffusion Large Language Models in Mathematical Reasoning

- **状态**：【官方页面+摘要】[ACL Anthology 官方页面](https://aclanthology.org/2026.findings-acl.2142/)
- **作者**：Yansi Li, Gongshen Liu, Zhuosheng Zhang
- **发表**：Findings of ACL 2026（pp. 43179–43196，DOI:10.18653/v1/2026.findings-acl.2142）
- **研究问题**：扩散大语言模型（DLLM）原生置信度的语义与校准性。
- **核心发现（摘要层面）**：LLaDA-8B 在数学推理上校准性差（ECE 31.2%）但区分能力强（AUROC 0.826）；扩散置信度更像"结构一致性"的代理而非正确率；轻量后处理校准可调和。
- **与本研究的关系**：支撑"原始置信度可排序但不可尽信"的动机；本研究 M6 的规则过滤相当于一种任务特定的置信度校正。
- **不能直接用于支撑**：其结论基于 LLaDA-8B 文本任务，不代表 Sudoku-DiT 的校准性质（本研究未测 ECE/AUROC）。

## 6. LLaDA: Large Language Diffusion Models

- **状态**：【官方页面+摘要】[arXiv:2502.09992](https://arxiv.org/abs/2502.09992)
- **作者**：Shen Nie, Fengqi Zhu, Zebin You, Xiaolu Zhang, Jingyang Ou, Jun Hu, Jun Zhou, Yankai Lin, Ji-Rong Wen, Chongxuan Li
- **发表**：arXiv 预印本（2025-02-14 提交，v3 2025-10-18），无正式会议信息（以页面为准）
- **研究问题**：LLM 能力是否必然依赖自回归建模。
- **核心方法**：LLaDA——掩码式扩散语言模型，预训练+SFT，8B 规模与 LLaMA3-8B 有竞争力的上下文学习。
- **与本研究的关系**：掩码扩散在语言尺度可行性的代表工作。
- **不能直接用于支撑**：其通用语言结论与数独约束求解无直接关系。

## 7. Sudoku-DiT 模型卡（tchauffi/sudoku-dit）

- **状态**：【全文】（阶段一已下载原文：models/model_card.md；[Hugging Face 页面](https://huggingface.co/tchauffi/sudoku-dit)）
- **作者/发布者**：Thibaut Chauffier（tchauffi），配套代码仓库 github.com/tchauffi/nonet
- **许可**：Apache-2.0
- **内容核实**：1.28M 参数 DiT（hidden=128, heads=4, blocks=4），MDLM 式掩码扩散，MaskGIT 式置信度优先解码；81 token（0=MASK，1–9=数字）；报告 held-out valid 99.8%、exact match 94.3%、平均 3.6 步（τ=0.999 自适应解码）。
- **与本研究的关系**：本研究的基座模型与官方解码器来源。
- **不能直接用于支撑**：其 99.8% 等数字是官方在其数据分布上的结果，不是本研究生成数据上的结果。

## 8. Guided Discrete Diffusion for Constraint Satisfaction Problems

- **状态**：【arXiv 摘要】[arXiv:2512.14765](https://arxiv.org/abs/2512.14765)（注明：2025-01 首发于 SpringtailAI 博客；单作者预印本，未经同行评审）
- **作者**：Justin Jung（仅一人，"Jung et al." 的写法不准确）
- **研究问题**：为 CSP 设计离散扩散引导（guidance），在无监督条件下解数独。
- **核心方法（摘要层面）**：离散扩散 guidance 求解 CSP，并在数独上无监督验证。
- **与本研究的关系**：最接近的"扩散 × CSP"工作；但其是训练/引导框架层面的方法，本研究是在固定预训练模型上做免训练的解码时约束提交，二者层次不同。
- **不能直接用于支撑**：该文为未经评审的预印本/博客转投，引用时应注明状态；其具体实验数字未在摘要中给出，不得转述。

---

## 补充经典文献（作为背景，元数据为学术界公认信息）

- Austin et al., D3PM（NeurIPS 2021）：离散状态空间扩散奠基工作之一。
- Sahoo et al., MDLM（ICML 2024）：简化掩码扩散语言模型；Sudoku-DiT 官方代码的损失函数即基于该文（arXiv:2406.07524）的连续时间 NELBO。
- Chang et al., MaskGIT（CVPR 2022）：置信度优先并行解码的图像领域源头，Sudoku-DiT 自述受其启发。
- Devlin et al., BERT（NAACL 2019）：掩码建模范式的代表。

## 核实状态汇总

| 文献 | 核实深度 |
|---|---|
| Kim et al. ICML 2025 | 官方页面+摘要+BibTeX |
| Ye et al. ICLR 2025 | 官方页面+摘要+作者交叉核实 |
| Wang et al. NeurIPS 2025 | 官方页面+摘要+作者交叉核实 |
| Chen et al. ICML 2026 | 官方页面+摘要+BibTeX |
| Li et al. Findings ACL 2026 | 官方页面（含页码/DOI）+摘要 |
| LLaDA | arXiv 页面+提交历史 |
| Sudoku-DiT 模型卡 | 全文（本地留存） |
| Jung, Guided Discrete Diffusion for CSP | arXiv 摘要（单作者，未评审，已标注） |

无无法核实的文献；无编造信息。
