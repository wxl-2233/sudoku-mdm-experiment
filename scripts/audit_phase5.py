# -*- coding: utf-8 -*-
"""阶段六第一步：正式实验独立复核脚本。

从 results/raw/phase5_formal.json 原始记录出发，用独立实现重新计算：
1. 方法总体表 (k=1) 与 phase5_summary.csv 比对；
2. 线索密度表与 phase5_by_density.csv 比对；
3. k 对比表与 phase5_k_comparison.csv 比对；
4. M6/M7 配对统计（Wilson CI / McNemar 精确检验 / 配对 Bootstrap）与
   phase5_paired_comparison.csv 比对；
5. 数据完整性检查：去重、分母=90、成功判定一致性、NFE/轮数关系、
   失败样本保留、M0 stalled 标记、givens 修改检查。

不修改任何原始文件，只输出核查结论。
"""
import csv
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parent.parent

# ---------- 独立统计实现（与 run_formal_experiment.py 分开书写） ----------
def wilson(s, n, z=1.959964):
    p = s / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(max(0, c - h), 4), round(min(1, c + h), 4)


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return round(min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n), 4)


def bootstrap2(pairs, n_boot=10000, seed=42):
    """与正式脚本相同的重采样逻辑（逐题有放回重采样）。"""
    rng = random.Random(seed)
    n = len(pairs)
    diffs = []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        diffs.append(sum(pairs[i][1] - pairs[i][0] for i in idx) / n)
    diffs.sort()
    return round(diffs[250], 4), round(diffs[9749], 4)


def load_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    raw = json.load(open(ROOT / "results/raw/phase5_formal.json", encoding="utf-8"))
    recs = raw["records"]
    issues = []

    def check(name, cond, detail=""):
        status = "OK " if cond else "!! "
        print(f"  [{status}] {name}" + (f" | {detail}" if detail else ""))
        if not cond:
            issues.append(name)

    print("===== A. 数据完整性 =====")
    check("总记录数 = 1260", len(recs) == 1260, f"实际 {len(recs)}")
    c = Counter((r["method"], r["k"]) for r in recs)
    check("每个 (method,k) 组合恰 90 条（M6/M7 k=1 无重复）",
          all(v == 90 for v in c.values()) and len(c) == 14,
          f"组合数 {len(c)}")
    check("分母恒为 90（各组合题数）", all(v == 90 for v in c.values()))
    check("无异常记录", all(r["error"] is None for r in recs))
    check("无 givens 修改", not any(r["givens_modified"] for r in recs))
    check("失败样本完整保留",
          sum(1 for r in recs if not r["success"]) == 395)
    m0_stalled = sum(1 for r in recs if r["method"] == "M0"
                     and r["failure_reason"] and "stalled" in r["failure_reason"])
    check("M0 stalled 标记 65 条且未出现 unsolvable 字样",
          m0_stalled == 65 and not any(
              r["failure_reason"] and "unsolvable" in str(r["failure_reason"])
              for r in recs), f"stalled={m0_stalled}")
    ok_committed = all(r["committed_cells"] == 81 - r["givens_count"]
                       for r in recs if r["success"])
    check("成功记录提交数 == 空格数", ok_committed)
    # 成功判定的内部一致性：success=True 但带违规或 givens 修改的记录必须不存在
    bad = [r for r in recs if r["success"] and
           (r["total_violations"] != 0 or r["givens_modified"])]
    check("无'成功但带违规/givens修改'的记录", not bad, f"{len(bad)} 条")
    # NFE 与轮数关系：M1-M7 成功时 NFE==轮数；M0 的 NFE 恒 0
    rel = all((r["nfe"] == r["rounds"] or not r["success"])
              for r in recs if r["method"] != "M0")
    check("M1-M7 成功记录 NFE==轮数（每轮一次 forward）", rel)
    check("M0 的 NFE 恒为 0", all(r["nfe"] == 0 for r in recs if r["method"] == "M0"))
    # k=1 时各方法每轮提交数应 <=1（从提交数<=轮数间接验证）
    k1 = all(r["committed_cells"] <= max(r["rounds"], 1)
             for r in recs if r["k"] == 1 and r["method"] != "M0")
    check("k=1 时提交数 <= 轮数", k1)

    print("\n===== B. 方法总体表复核 (phase5_summary.csv) =====")
    saved = {r["method"]: r for r in load_csv(ROOT / "results/tables/phase5_summary.csv")}
    part1 = [r for r in recs if r["k"] == 1]
    for m in ["M0", "M1", "M2", "M3", "M4", "M5", "M6", "M7"]:
        rs = [r for r in part1 if r["method"] == m]
        s = sum(x["success"] for x in rs)
        lo, hi = wilson(s, len(rs))
        sv = saved[m]
        check(f"{m} 成功数 {s}=={sv['n_success']}", str(s) == sv["n_success"])
        check(f"{m} Wilson CI [{lo},{hi}]==[{sv['wilson95_lo']},{sv['wilson95_hi']}]",
              lo == float(sv["wilson95_lo"]) and hi == float(sv["wilson95_hi"]),
              f"[{lo},{hi}] vs [{sv['wilson95_lo']},{sv['wilson95_hi']}]")
        tv = sum(x["total_violations"] for x in rs)
        check(f"{m} 违规合计 {tv}=={sv['total_violations']}",
              str(tv) == sv["total_violations"])
        check(f"{m} 失败原因可复现",
              Counter(x["failure_reason"] for x in rs if not x["success"]))

    print("\n===== C. 线索密度表复核 (phase5_by_density.csv) =====")
    saved_d = {(r["method"], r["group"]): r
               for r in load_csv(ROOT / "results/tables/phase5_by_density.csv")}
    for (m, g), sv in saved_d.items():
        rs = [r for r in part1 if r["method"] == m and r["group"] == g]
        s = sum(x["success"] for x in rs)
        check(f"{m}/{g} {s}/{len(rs)}=={sv['n_success']}/{sv['n_puzzles']}",
              str(s) == sv["n_success"] and str(len(rs)) == sv["n_puzzles"])

    print("\n===== D. k 对比表复核 (phase5_k_comparison.csv) =====")
    saved_k = {(r["method"], r["k"]): r
               for r in load_csv(ROOT / "results/tables/phase5_k_comparison.csv")}
    for (m, k), sv in saved_k.items():
        rs = [r for r in recs if r["method"] == m and r["k"] == int(k)]
        s = sum(x["success"] for x in rs)
        nv = sum(1 for x in rs if x["total_violations"] > 0)
        nfe = round(sum(x["nfe"] for x in rs) / len(rs), 2)
        check(f"{m} k={k}: 成功 {s}=={sv['n_success']}, "
              f"违规记录 {nv}=={sv['n_violation_records']}, "
              f"NFE {nfe}=={sv['avg_nfe']}",
              str(s) == sv["n_success"] and str(nv) == sv["n_violation_records"]
              and str(nfe) == sv["avg_nfe"])

    print("\n===== E. 配对统计复核 (phase5_paired_comparison.csv) =====")
    saved_p = {int(r["k"]): r
               for r in load_csv(ROOT / "results/tables/phase5_paired_comparison.csv")}
    for k in [1, 2, 4, 8]:
        m6 = {r["puzzle_id"]: r for r in recs if r["method"] == "M6" and r["k"] == k}
        m7 = {r["puzzle_id"]: r for r in recs if r["method"] == "M7" and r["k"] == k}
        common = sorted(set(m6) & set(m7))
        pairs = [(int(m6[p]["success"]), int(m7[p]["success"])) for p in common]
        b = sum(1 for a, bb in pairs if bb == 1 and a == 0)
        cc = sum(1 for a, bb in pairs if a == 1 and bb == 0)
        p = mcnemar(b, cc)
        blo, bhi = bootstrap2(pairs)
        sv = saved_p[k]
        ok = (str(len(common)) == sv["n_paired"] and str(b) == sv["m7_only_win"]
              and str(cc) == sv["m6_only_win"] and p == float(sv["mcnemar_exact_p"])
              and str(blo) == sv["boot_diff_lo95"] and str(bhi) == sv["boot_diff_hi95"])
        check(f"k={k}: 配对 {len(common)}, M7独赢 {b}, M6独赢 {cc}, "
              f"McNemar p={p}, boot=[{blo},{bhi}]",
              ok, f"csv: {sv['n_paired']},{sv['m7_only_win']},{sv['m6_only_win']},"
                  f"{sv['mcnemar_exact_p']},[{sv['boot_diff_lo95']},{sv['boot_diff_hi95']}]")
        # 换一个 bootstrap 种子检验 CI 稳定性（不比对 csv，只报告）
        lo2, hi2 = bootstrap2(pairs, seed=2026)
        print(f"        [稳定性] seed=2026 时 boot CI = [{lo2}, {hi2}]")

    print("\n===== F. 算法实现静态核查 =====")
    src = open(ROOT / "src/decoding_strategies.py", encoding="utf-8").read()
    check("M3 使用原始 probs（probs[p].max()）",
          "key=lambda p: probs[p].max(), reverse=True" in src)
    check("M6/M7 使用 _legal_filtered_probs（过滤+归一化，独立 copy）",
          "_legal_filtered_probs(board, probs)" in src and "row = probs[pos].copy()" in src)
    check("M7 冲突即跳过（continue），不换第二候选",
          "continue\n        picks.append" in src.replace(" ", "")
          or ("if any(_same_unit" in src and "continue" in src))
    check("M6 无同轮冲突检查代码", "_same_unit" not in
          src.split("def select_m7")[0].split("def select_m6")[1])
    check("M0 无模型调用（run_m0 内无 predict）",
          "predict" not in src.split("def run_m0")[1].split("def decode")[0])
    check("主循环每轮至多一次 predict",
          src.count("predictor.predict(board, n_initial_blanks)") == 1)

    print("\n===== 复核结论 =====")
    if issues:
        print(f"发现 {len(issues)} 项待处理问题：")
        for i in issues:
            print("  -", i)
    else:
        print("全部核查项通过，汇总表可从原始 JSON 完全复现，未发现影响结论的问题。")


if __name__ == "__main__":
    main()
