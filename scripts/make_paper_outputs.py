# -*- coding: utf-8 -*-
"""阶段六·第三步：从正式实验原始 JSON 生成论文图表。

统计来源唯一: results/raw/phase5_formal.json。
内置一致性校验（任一失败即中止，不生成图表）:
  - 每个 (method, k) 组合恰 90 条（k=1 无重复运行）;
  - 成功判定内部一致（成功 => 无违规且 givens 未修改）;
  - Wilson 95% CI 与 results/tables/phase5_summary.csv 一致;
  - McNemar 精确检验与配对 Bootstrap（种子 42）与 phase5_paired_comparison.csv 一致。

输出:
  paper/tables/table1-4 .csv
  paper/figures/fig1-5 (.png + .pdf, 300 DPI)
  paper/figure_captions.md
  paper/experiment_statistics.md
"""
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results/raw/phase5_formal.json"
TABLES = ROOT / "paper" / "tables"
FIGS = ROOT / "paper" / "figures"
METHODS = ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]
K_VALUES = [1, 2, 4, 8]
GROUPS = ["high", "mid", "low"]

# 统一配色：M6/M7 在所有图中保持一致
C_M6, C_M7 = "#1f77b4", "#d62728"
DENSITY_COLORS = {"high": "#2ca02c", "mid": "#ff7f0e", "low": "#9467bd"}
DENSITY_LABELS = {"high": "high (35 givens)", "mid": "mid (28 givens)",
                  "low": "low (24 givens)"}

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "font.size": 10,
})


# ---------------- 统计函数（独立实现，种子固定） ----------------
def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired_bootstrap(pairs, n_boot=10000, seed=42):
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(pairs[i][1] - pairs[i][0] for i in idx) / n)
    diffs.sort()
    return diffs[250], diffs[9749]


def fmt_p(p):
    # 与 run_formal_experiment.py 的 round(p, 4) 写入格式保持一致
    return str(round(p, 4))


# ---------------- 读取与校验 ----------------
def load_and_verify():
    data = json.load(open(RAW, encoding="utf-8"))
    recs = data["records"]
    errors = []

    # 1. 组合数与去重
    c = Counter((r["method"], r["k"]) for r in recs)
    if len(recs) != 1260 or len(c) != 14 or any(v != 90 for v in c.values()):
        errors.append(f"记录构成异常: 总数={len(recs)}, 组合数={len(c)}, "
                      f"非90组合={[k for k, v in c.items() if v != 90]}")
    # 2. 成功判定内部一致
    bad = [r for r in recs if r["success"] and
           (r["total_violations"] != 0 or r["givens_modified"])]
    if bad:
        errors.append(f"成功但带违规/givens修改: {len(bad)} 条")
    # 3. 每组 30 题
    gcount = Counter((r["method"], r["group"]) for r in recs if r["k"] == 1)
    if any(v != 30 for v in gcount.values()):
        errors.append("线索分组题数不是每组 30")
    # 4. Wilson CI 与既有 summary 表一致
    saved = {r["method"]: r for r in csv.DictReader(
        open(ROOT / "results/tables/phase5_summary.csv", encoding="utf-8-sig"))}
    for m in METHODS:
        rs = [r for r in recs if r["method"] == m and r["k"] == 1]
        s = sum(x["success"] for x in rs)
        lo, hi = wilson(s, len(rs))
        sv = saved[m]
        if (str(s) != sv["n_success"]
                or round(lo, 4) != float(sv["wilson95_lo"])
                or round(hi, 4) != float(sv["wilson95_hi"])):
            errors.append(f"{m} 与 phase5_summary.csv 不一致: "
                          f"{s}/{len(rs)} [{lo:.4f},{hi:.4f}] vs csv "
                          f"{sv['n_success']}/{sv['n_puzzles']} "
                          f"[{sv['wilson95_lo']},{sv['wilson95_hi']}]")
    # 5. 配对统计与既有 paired 表一致（同题配对 90 对）
    saved_p = {int(r["k"]): r for r in csv.DictReader(
        open(ROOT / "results/tables/phase5_paired_comparison.csv",
             encoding="utf-8-sig"))}
    for k in K_VALUES:
        m6 = {r["puzzle_id"]: r for r in recs if r["method"] == "M6" and r["k"] == k}
        m7 = {r["puzzle_id"]: r for r in recs if r["method"] == "M7" and r["k"] == k}
        common = sorted(set(m6) & set(m7))
        if len(common) != 90:
            errors.append(f"k={k} 配对题数 {len(common)} != 90")
            continue
        pairs = [(int(m6[p]["success"]), int(m7[p]["success"])) for p in common]
        b = sum(1 for a, bb in pairs if bb == 1 and a == 0)
        cc = sum(1 for a, bb in pairs if a == 1 and bb == 0)
        p = mcnemar_exact(b, cc)
        blo, bhi = paired_bootstrap(pairs)
        sv = saved_p[k]
        if (str(b) != sv["m7_only_win"] or str(cc) != sv["m6_only_win"]
                or fmt_p(p) != sv["mcnemar_exact_p"]
                or str(round(blo, 4)) != sv["boot_diff_lo95"]
                or str(round(bhi, 4)) != sv["boot_diff_hi95"]):
            errors.append(f"k={k} 配对统计与 csv 不一致: "
                          f"b={b} vs {sv['m7_only_win']}, c={cc} vs {sv['m6_only_win']}, "
                          f"p={fmt_p(p)} vs {sv['mcnemar_exact_p']}, "
                          f"boot=[{round(blo, 4)},{round(bhi, 4)}] vs "
                          f"[{sv['boot_diff_lo95']},{sv['boot_diff_hi95']}]")
    if errors:
        print("!!! 一致性校验失败，停止生成图表：")
        for e in errors:
            print("  -", e)
        sys.exit(1)
    print("[校验] 1260 条记录构成、成功判定、Wilson CI、配对统计全部与既有报告一致。")
    return recs


# ---------------- 表 1-4 ----------------
def make_tables(recs):
    TABLES.mkdir(parents=True, exist_ok=True)
    part1 = [r for r in recs if r["k"] == 1]

    rows1 = []
    for m in METHODS:
        rs = [r for r in part1 if r["method"] == m]
        s = sum(x["success"] for x in rs)
        lo, hi = wilson(s, len(rs))
        rows1.append({
            "方法": m, "成功题数": s, "总题数": len(rs),
            "成功率": f"{s / len(rs):.1%}",
            "Wilson95%CI": f"[{lo:.3f}, {hi:.3f}]",
            "平均NFE": round(sum(x["nfe"] for x in rs) / len(rs), 2),
            "平均解码轮数": round(sum(x["rounds"] for x in rs) / len(rs), 2),
            "平均运行时间s": round(sum(x["total_time"] for x in rs) / len(rs), 4),
            "违规记录数": sum(1 for x in rs if x["total_violations"] > 0),
            "违规总计数": sum(x["total_violations"] for x in rs),
        })
    _write(TABLES / "table1_overall_results.csv", rows1)

    rows2 = []
    for m in METHODS:
        row = {"方法": m}
        for g in GROUPS:
            rs = [r for r in part1 if r["method"] == m and r["group"] == g]
            s = sum(x["success"] for x in rs)
            row[DENSITY_LABELS[g]] = f"{s}/{len(rs)} ({s / len(rs):.1%})"
        rows2.append(row)
    _write(TABLES / "table2_clue_density.csv", rows2)

    rows3, rows4 = [], []
    for m in ["M6", "M7"]:
        for k in K_VALUES:
            rs = [r for r in recs if r["method"] == m and r["k"] == k]
            s = sum(x["success"] for x in rs)
            rows3.append({
                "方法": m, "k": k, "成功题数": s, "总题数": len(rs),
                "成功率": f"{s / len(rs):.1%}",
                "平均NFE": round(sum(x["nfe"] for x in rs) / len(rs), 2),
                "平均解码轮数": round(sum(x["rounds"] for x in rs) / len(rs), 2),
                "平均运行时间s": round(sum(x["total_time"] for x in rs) / len(rs), 4),
                "违规记录数": sum(1 for x in rs if x["total_violations"] > 0),
                "违规总计数": sum(x["total_violations"] for x in rs),
            })
    _write(TABLES / "table3_k_comparison.csv", rows3)

    for k in K_VALUES:
        m6 = {r["puzzle_id"]: r for r in recs if r["method"] == "M6" and r["k"] == k}
        m7 = {r["puzzle_id"]: r for r in recs if r["method"] == "M7" and r["k"] == k}
        common = sorted(set(m6) & set(m7))
        pairs = [(int(m6[p]["success"]), int(m7[p]["success"])) for p in common]
        b = sum(1 for a, bb in pairs if bb == 1 and a == 0)
        cc = sum(1 for a, bb in pairs if a == 1 and bb == 0)
        p = mcnemar_exact(b, cc)
        blo, bhi = paired_bootstrap(pairs)
        rows4.append({
            "k": k,
            "M6成功数": sum(x["success"] for x in m6.values()),
            "M7成功数": sum(x["success"] for x in m7.values()),
            "M6独赢": cc, "M7独赢": b,
            "McNemar精确p": fmt_p(p),
            "Bootstrap成功率差(M7-M6)": round(
                sum(p[1] - p[0] for p in pairs) / len(pairs), 4),
            "Bootstrap95%CI": f"[{blo:.4f}, {bhi:.4f}]",
        })
    _write(TABLES / "table4_paired_tests.csv", rows4)
    return rows1, rows3, rows4


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[表格] {path.name}")


# ---------------- 图 1-5 ----------------
def _save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGS / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"[图] {name}.png/.pdf")


def make_figures(recs, rows1, rows3):
    part1 = [r for r in recs if r["k"] == 1]

    # 图1: 总体成功率 + Wilson CI
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    xs = np.arange(len(METHODS))
    rates, los, his, labels = [], [], [], []
    for m in METHODS:
        rs = [r for r in part1 if r["method"] == m]
        s = sum(x["success"] for x in rs)
        lo, hi = wilson(s, len(rs))
        rates.append(s / len(rs) * 100)
        los.append((s / len(rs) - lo) * 100)
        his.append((hi - s / len(rs)) * 100)
        labels.append(f"{s}/{len(rs)}")
    bars = ax.bar(xs, rates, color="#4c78a8", width=0.65, zorder=3)
    ax.errorbar(xs, rates, yerr=[los, his], fmt="none", ecolor="black",
                capsize=3, linewidth=1.2, zorder=4)
    for x, rate, lab in zip(xs, rates, labels):
        ax.text(x, rate + 4.5, lab, ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(xs)
    ax.set_xticklabels(METHODS)
    ax.set_ylim(0, 105)
    ax.set_ylabel("求解成功率 (%)")
    ax.set_xlabel("解码策略 (k=1)")
    ax.set_title("图1  M0–M7 总体求解成功率（误差线为 Wilson 95% CI，标注为 成功题数/90）")
    ax.grid(axis="y", alpha=0.3, zorder=0)
    _save(fig, "fig1_overall_success_rate")

    # 图2: 线索密度
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    w = 0.26
    for gi, g in enumerate(GROUPS):
        rates = []
        for m in METHODS:
            rs = [r for r in part1 if r["method"] == m and r["group"] == g]
            rates.append(sum(x["success"] for x in rs) / len(rs) * 100)
        ax.bar(xs + (gi - 1) * w, rates, width=w,
               color=DENSITY_COLORS[g], label=DENSITY_LABELS[g], zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels(METHODS)
    ax.set_ylim(0, 105)
    ax.set_ylabel("求解成功率 (%)")
    ax.set_xlabel("解码策略 (k=1)")
    ax.set_title("图2  不同线索密度下的求解成功率（线索密度 ≠ 标准难度等级）")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    _save(fig, "fig2_success_by_clue_density")

    # 图3: M6/M7 成功率随 k
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for m, color, dy in [("M6", C_M6, -18), ("M7", C_M7, 8)]:
        rates, ns = [], []
        for k in K_VALUES:
            rs = [r for r in recs if r["method"] == m and r["k"] == k]
            s = sum(x["success"] for x in rs)
            rates.append(s / len(rs) * 100)
            ns.append(f"{s}/90")
        ax.plot(K_VALUES, rates, marker="o", color=color, label=m,
                linewidth=1.8, zorder=3)
        for k, rate, n in zip(K_VALUES, rates, ns):
            ax.annotate(n, (k, rate), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=8.5, color=color)
    ax.set_xticks(K_VALUES)
    ax.set_xlabel("每轮提交数量 k")
    ax.set_ylabel("求解成功率 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("图3  M6 与 M7 在不同 k 下的求解成功率（标注为 成功题数/90）")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3, zorder=0)
    _save(fig, "fig3_success_by_k")

    # 图4: 约束违规（左: 违规记录数 M6 vs M7; 右: M6 行/列/宫冲突总计分解）
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    width = 0.36
    xt = np.arange(len(K_VALUES))
    nrec_m6 = [sum(1 for r in recs if r["method"] == "M6" and r["k"] == k
                   and r["total_violations"] > 0) for k in K_VALUES]
    nrec_m7 = [sum(1 for r in recs if r["method"] == "M7" and r["k"] == k
                   and r["total_violations"] > 0) for k in K_VALUES]
    axes[0].bar(xt - width / 2, nrec_m6, width, color=C_M6, label="M6", zorder=3)
    axes[0].bar(xt + width / 2, nrec_m7, width, color=C_M7, label="M7", zorder=3)
    for i, (a, b) in enumerate(zip(nrec_m6, nrec_m7)):
        axes[0].text(i - width / 2, a + 0.4, str(a), ha="center", fontsize=9)
        axes[0].text(i + width / 2, b + 0.4, str(b), ha="center", fontsize=9)
    axes[0].set_xticks(xt)
    axes[0].set_xticklabels([str(k) for k in K_VALUES])
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("违规记录数（条）")
    axes[0].set_title("违规记录数（M7 全 k 为 0）")
    axes[0].legend(frameon=False)
    axes[0].set_ylim(0, max(20, max(nrec_m6) + 3))
    axes[0].grid(axis="y", alpha=0.3, zorder=0)
    # 右图：M6 行/列/宫冲突总计（k=1 全 0 仍画出以保留完整 k 轴）
    comp = {"行冲突": ([r["row_violations"] for r in recs
                      if r["method"] == "M6"], "#4c78a8"),
            "列冲突": ([r["col_violations"] for r in recs
                      if r["method"] == "M6"], "#f58518"),
            "宫冲突": ([r["box_violations"] for r in recs
                      if r["method"] == "M6"], "#54a24b")}
    for j, (label, (vals, color)) in enumerate(comp.items()):
        totals = [sum(r["row_violations"] if j == 0 else
                      r["col_violations"] if j == 1 else
                      r["box_violations"] for r in recs
                      if r["method"] == "M6" and r["k"] == k)
                  for k in K_VALUES]
        axes[1].bar(xt + (j - 1) * width, totals, width, color=color,
                    label=label, zorder=3)
    axes[1].set_xticks(xt)
    axes[1].set_xticklabels([str(k) for k in K_VALUES])
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("冲突总计数（次，口径见说明）")
    axes[1].set_title("M6 的行/列/宫冲突总计（M7 全为 0）")
    axes[1].legend(frameon=False)
    axes[1].grid(axis="y", alpha=0.3, zorder=0)
    fig.suptitle("图4  M6/M7 的约束违规比较：违规记录数 与 行列宫冲突总计数（两个口径不得混用）")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    _save(fig, "fig4_constraint_violations")

    # 图4b: M6 的行列宫冲突分解（附加信息，合入图4 PDF 不单独成图，
    # 以表格形式体现在 experiment_statistics.md）
    # 图5: 成功率-NFE 权衡（双子图）
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4))
    for m, color in [("M6", C_M6), ("M7", C_M7)]:
        rates = [sum(x["success"] for x in recs if x["method"] == m
                     and x["k"] == k) / 90 * 100 for k in K_VALUES]
        nfes = [sum(x["nfe"] for x in recs if x["method"] == m
                    and x["k"] == k) / 90 for k in K_VALUES]
        axes[0].plot(K_VALUES, rates, marker="o", color=color, label=m,
                     linewidth=1.8)
        axes[1].plot(K_VALUES, nfes, marker="s", color=color, label=m,
                     linewidth=1.8)
    axes[0].set_xlabel("每轮提交数量 k")
    axes[0].set_ylabel("求解成功率 (%)")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("成功率")
    axes[1].set_xlabel("每轮提交数量 k")
    axes[1].set_ylabel("平均 NFE（次/题）")
    axes[1].set_title("平均 NFE（模型 forward 次数，≠ 总计算成本）")
    for ax in axes:
        ax.set_xticks(K_VALUES)
        ax.legend(frameon=False)
        ax.grid(alpha=0.3)
    fig.suptitle("图5  求解成功率与推理成本（NFE）的权衡：M6 vs M7")
    _save(fig, "fig5_success_nfe_tradeoff")


# ---------------- 图注与统计说明 ----------------
def make_docs(recs, rows1, rows3, rows4):
    # M6 行列宫分解（写进统计说明）
    decomp = {}
    for k in K_VALUES:
        rs = [r for r in recs if r["method"] == "M6" and r["k"] == k]
        decomp[k] = (sum(x["row_violations"] for x in rs),
                     sum(x["col_violations"] for x in rs),
                     sum(x["box_violations"] for x in rs))

    captions = """# 图注（figure captions）

## 图1 不同解码策略的总体求解成功率
- 中文图名：不同解码策略的总体求解成功率（k=1）
- 英文图名：Overall puzzle success rate of decoding strategies (k=1)
- 图注：M0–M7 八种解码策略在 90 道唯一解数独上的求解成功率（成功=棋盘完整、行列宫合法且 givens 保留）。黑色误差线为 Wilson 95% 置信区间；柱顶标注为 成功题数/90。M6/M7 仅展示 k=1 的结果。
- 核心观察：置信度类排序（M3–M5，约 86%）显著高于随机/固定顺序（M1/M2，13–19%）与纯规则基线（M0，28%）；M3 与 M6/M7 在 k=1 下成功率相同（78/90）。

## 图2 不同线索密度下的求解成功率
- 中文图名：不同线索密度下的求解成功率（k=1）
- 英文图名：Success rate by clue density (k=1)
- 图注：三种线索密度分组（high=35 givens、mid=28、low=24；仅表示初始线索数量，不等同于标准数独难度等级）下各方法的成功率，每组 30 题。
- 核心观察：模型类方法随线索减少成功率下降（M3/M6/M7：high 96.7% → low 76.7%）；纯规则基线 M0 在 mid/low 组几乎完全停滞。

## 图3 M6 与 M7 在不同 k 下的成功率
- 中文图名：M6 与 M7 在不同每轮提交数量 k 下的求解成功率
- 英文图名：Success rate of M6 and M7 across k
- 图注：M6（逐格规则过滤）与 M7（冲突感知提交）在 k=1/2/4/8 下的成功率，各点标注 成功题数/90，n=90/点。
- 核心观察：两曲线在 k=1/2/4 完全重合；仅 k=8 时 M7（63/90）比 M6（61/90）多 2 题，McNemar 精确检验 p=0.5、配对 Bootstrap 95% CI 含 0，不构成统计显著差异。

## 图4 M6 与 M7 的约束违规比较
- 中文图名：M6 与 M7 在不同 k 下的约束违规比较
- 英文图名：Constraint violations of M6 and M7 across k
- 图注：左图：违规记录数（= 最终棋盘存在至少一次行/列/宫冲突的运行记录条数），M6 与 M7 并列。右图：M6 的行、列、宫冲突总计数（三种单元独立计数、不合并；同一记录可含多个冲突），M7 在全部 k 下两类口径均为 0。
- 核心观察：M7 完全消除了同轮提交冲突（违规记录数与行列宫冲突总计均为 0）；M6 的两类口径均随 k 增大（违规记录数 k=2/4/8 为 6/10/18 条；冲突总计为 13/35/66 次）。

## 图5 求解成功率与推理成本的权衡
- 中文图名：求解成功率与推理调用次数（NFE）的权衡
- 英文图名：Success–NFE trade-off across k
- 图注：左：成功率随 k 的变化；右：平均 NFE（一次求解中模型 forward 的次数，不含规则计算与其他开销，不等于总计算成本）。M6/M7 曲线几乎重合。
- 核心观察：k 每翻倍，NFE 约减半（约 49→25→13→6），但成功率自 k≥4 起下降；CPU 环境下平均运行时间从 k=1 的约 0.28s 降至 k=8 的约 0.04s（仅本实验环境内参考）。
"""
    (ROOT / "paper/figure_captions.md").write_text(captions, encoding="utf-8")
    print("[文档] figure_captions.md")

    stats = f"""# 实验统计说明（experiment statistics）

## 统计口径
- 唯一数据来源：results/raw/phase5_formal.json（1260 条 = 90 题 × 14 个设置；每个 (method, k) 恰 90 条，M6/M7 k=1 无重复运行）。
- 成功判定：棋盘无空格 + 行/列/宫无重复数字 + givens 完整保留（三者同时满足）。
- 违规记录数：存在 ≥1 次冲突的运行记录条数；违规总计数：行/列/宫冲突计数之和（口径：每个单元内重复数字按种数计，三种单元独立计数不合并）。两者不得混用。
- NFE：一次求解中模型 forward 的调用次数；解码轮数：解码迭代轮数；运行时间：单题端到端墙钟时间。三者分别记录。NFE 不等于总计算成本（不含规则计算等开销）。
- M0 的 NFE 恒为 0；其失败一律标记为 stalled（规则无法推进），未使用 unsolvable 表述。

## 主要结果（均由原始 JSON 重算，并与既有汇总表核对一致）
{json.dumps(rows1, ensure_ascii=False, indent=1)}

## M6/M7 的违规分解
- M6 行/列/宫冲突总计（k=2/4/8）：{decomp[2]} / {decomp[4]} / {decomp[8]}（k=1 为 0）。
- M7 全 k 为 0（违规记录数与总计数均为 0）。

## 置信区间与显著性检验
{json.dumps(rows4, ensure_ascii=False, indent=1)}

- Wilson 95% CI：小样本友好，所有成功率均已给出（见表1）。
- McNemar 精确检验：以 90 对同题配对为输入；k=8 时 b=2, c=0 → p=0.5（双侧）。
- 配对 Bootstrap：以 puzzle 为单位有放回重采样 10000 次，种子固定为 42；k=8 的成功率差 95% CI 为 [0.0000, 0.0556]，包含 0。
- 结论边界：没有任何设置下 M7 相对 M6 的成功率提升达到统计显著；k=8 的 +2 题只能作为不显著的微弱信号报告。

## 实验局限
- 单一模型（Sudoku-DiT 1.28M）、单一题目生成器、固定种子生成的 90 道唯一解题；
- 结论适用于本实验设置，不能推广到所有掩码扩散模型或 CSP 任务；
- CPU 环境耗时仅在本实验环境内有参考意义；
- 线索密度分组 ≠ 标准数独难度等级。

## 图表与原始数据的对应关系
- 图1/表1 ← (method, k=1) 各 90 条记录的 success 字段；
- 图2/表2 ← 同上 + group 字段（high/mid/low 各 30）；
- 图3/表3 ← method∈{{M6,M7}} × k∈{{1,2,4,8}} 的记录；
- 图4 ← total_violations 与行/列/宫分列（row/col/box_violations）；
- 图5 ← success 与 nfe 字段（耗时取 total_time）；
- 表4 ← 按 puzzle_id 配对后的 McNemar 与 Bootstrap。
"""
    (ROOT / "paper/experiment_statistics.md").write_text(stats, encoding="utf-8")
    print("[文档] experiment_statistics.md")


def main():
    recs = load_and_verify()
    rows1, rows3, rows4 = make_tables(recs)
    make_figures(recs, rows1, rows3)
    make_docs(recs, rows1, rows3, rows4)
    print("\n全部图表与文档生成完成。")


if __name__ == "__main__":
    main()
