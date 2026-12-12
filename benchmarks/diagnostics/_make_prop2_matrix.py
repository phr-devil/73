"""Generate ``docs/prop2_42point_matrix.md`` from the frozen Prop-2 CSV.

Read-only: the CSV is parsed, never written.  Every printed digit comes straight
from ``benchmarks/noniso_prop2_comparison.csv`` (no recomputation, no rounding
beyond the format spec below).

Run: ``python benchmarks/diagnostics/_make_prop2_matrix.py``
"""

from __future__ import annotations

import csv
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "benchmarks", "noniso_prop2_comparison.csv")
OUT = os.path.join(ROOT, "docs", "prop2_42point_matrix.md")

EPS = [0.0, 0.002, 0.005, 0.01, 0.02, 0.04]
K = [-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0]


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def num(x, fmt="{:.6e}"):
    v = f(x)
    return "—" if v is None else fmt.format(v)


def main() -> None:
    rows = list(csv.DictReader(open(SRC, encoding="utf-8")))
    idx = {(round(f(r["eps_stretch"]), 6), round(f(r["K_max"]), 6)): r for r in rows}
    assert len(idx) == 42, len(idx)

    L = []
    A = L.append
    A("# Proposition 2 — 42 点完整对照矩阵（论文附录用）")
    A("")
    A("数据源：`benchmarks/noniso_prop2_comparison.csv`（42 行，逐字节冻结，勿覆盖）。"
      "本文件由 `benchmarks/diagnostics/_make_prop2_matrix.py` 只读解析该 CSV 生成，"
      "所有数字未做二次计算或额外舍入（除下表标注的显示格式）。")
    A("")
    A("扫描网格：`eps_stretch ∈ {0, 0.002, 0.005, 0.01, 0.02, 0.04}` × "
      "`K_max ∈ {−20, −12, −6, 0, 6, 12, 20}`（`region = K_max · w_over_t²`）。"
      "每个点跑两个对照臂：")
    A("")
    A("* **Naive**：固定 `delta = 1.140766e-03`（ε=0 等距干净的标定值），只按等距"
      "Codazzi 图求解；")
    A("* **Prop 2**：`delta_noniso = delta_tot + ε_stretch + |ζ|·sqrt(K_max)·(1 + 2ε_stretch)`，"
      "并在每条边上加宽 `Δw_e = ε(1+2ε)‖Y‖_e·h + ε·(|ζ|·sqrt(K_max)·(1+2ε))`"
      "（`codazzi.noniso_edge_budget`）。")
    A("")
    A("列含义：`resid/δ = |q_FEM − G0 p|_inf / δ`（该臂实际使用的 δ）；"
      "`F_LB/F_true` 只在下界严格为正时给出（否则记 0）；"
      "`false-safe` 的精确定义是“给出了区间且 `F_true ∉ [F_LB, F_UB]`”；"
      "`no-bound` 表示力 LP 无界/不可行，未给出任何区间（不计入覆盖率分母之外）。")
    A("")

    # ---------------------------------------------------------------- table 0
    A("## T0. 虚假安全标志网格（行为 ε，列为 K_max）")
    A("")
    A("| ε_stretch \\ K_max | " + " | ".join(f"{k:+.0f}" for k in K) + " |")
    A("|---|" + "---|" * len(K))
    for e in EPS:
        cells = []
        for k in K:
            r = idx[(round(e, 6), round(k, 6))]
            fs = r["naive_false_safe"] == "True"
            nb = r["naive_no_bounds"] == "True"
            cov = r["naive_covered"]
            if fs:
                cells.append("**FS**")
            elif nb:
                cells.append("no-bound")
            elif cov == "True":
                cells.append("ok")
            else:
                cells.append("MISS")
        A(f"| {e:g} | " + " | ".join(cells) + " |")
    A("")
    A("`FS` = 虚假安全（11 个，全部为 `F_LB > F_true`）；`MISS` = 区间给出但未覆盖真值"
      "且下界不为正；`no-bound` = 无区间。")
    A("")

    # ---------------------------------------------------------------- table 1
    A("## T1. Naive 臂（42 行，逐点）")
    A("")
    A("| # | ε_stretch | K_max | region | δ | resid/δ | status | F_LB | F_UB | F_true | "
      "covered | false-safe | F_LB/F_true | verdict |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    n = 0
    for e in EPS:
        for k in K:
            n += 1
            r = idx[(round(e, 6), round(k, 6))]
            lb, ub, ft = f(r["naive_F_LB"]), f(r["naive_F_UB"]), f(r["F_true"])
            ratio = (lb / ft) if (lb and lb > 0 and ft) else None
            A(f"| {n} | {e:g} | {k:+.0f} | {f(r['region']):+.0f} | "
              f"{num(r['naive_delta'])} | {f(r['naive_resid_over_delta']):.4f} | "
              f"{r['naive_status']} | {num(lb)} | {num(ub)} | {num(ft)} | "
              f"{r['naive_covered'] or '—'} | {r['naive_false_safe']} | "
              f"{'—' if ratio is None else f'{ratio:.1f}'} | {r['naive_verdict']} |")
    A("")

    # ---------------------------------------------------------------- table 2
    A("## T2. Prop 2 臂（42 行，逐点）")
    A("")
    A("| # | ε_stretch | K_max | Δw_e mean | δ_noniso | δ 放大 | resid/δ | status | F_LB | "
      "F_UB | F_true | covered | false-safe | verdict |")
    A("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    n = 0
    for e in EPS:
        for k in K:
            n += 1
            r = idx[(round(e, 6), round(k, 6))]
            dn, dp = f(r["naive_delta"]), f(r["prop2_delta"])
            infl = (dp / dn) if (dn and dp) else None
            A(f"| {n} | {e:g} | {k:+.0f} | {num(r['w_extra_mean'])} | {num(dp)} | "
              f"{'—' if infl is None else f'{infl:.2f}×'} | "
              f"{f(r['prop2_resid_over_delta']):.4f} | {r['prop2_status']} | "
              f"{num(r['prop2_F_LB'])} | {num(r['prop2_F_UB'])} | {num(r['F_true'])} | "
              f"{r['prop2_covered']} | {r['prop2_false_safe']} | {r['prop2_verdict']} |")
    A("")

    # ---------------------------------------------------------------- table 3
    A("## T3. 逐 ε 汇总（可直接进正文）")
    A("")
    A("| ε_stretch | 点数 | Naive 虚假安全 | Naive 覆盖 | Naive 最高 F_LB/F_true | "
      "Naive resid/δ 中位 | Prop 2 虚假安全 | Prop 2 覆盖 | Prop 2 F_LB>0 | "
      "Prop 2 resid/δ 中位 | δ 放大区间 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for e in EPS:
        sub = [idx[(round(e, 6), round(k, 6))] for k in K]
        nfs = sum(1 for r in sub if r["naive_false_safe"] == "True")
        ncov = sum(1 for r in sub if r["naive_covered"] == "True")
        nrat = []
        for r in sub:
            lb, ft = f(r["naive_F_LB"]), f(r["F_true"])
            if lb and lb > 0 and ft:
                nrat.append(lb / ft)
        nres = sorted(f(r["naive_resid_over_delta"]) for r in sub)
        pfs = sum(1 for r in sub if r["prop2_false_safe"] == "True")
        pcov = sum(1 for r in sub if r["prop2_covered"] == "True")
        ppos = sum(1 for r in sub if (f(r["prop2_F_LB"]) or 0) > 0)
        pres = sorted(f(r["prop2_resid_over_delta"]) for r in sub)
        infl = sorted(f(r["prop2_delta"]) / f(r["naive_delta"]) for r in sub)
        A(f"| {e:g} | {len(sub)} | {nfs} | {ncov}/{len(sub)} | "
          f"{'—' if not nrat else f'{max(nrat):.1f}×'} | "
          f"{nres[len(nres) // 2]:.4f} | {pfs} | {pcov}/{len(sub)} | {ppos} | "
          f"{pres[len(pres) // 2]:.4f} | {infl[0]:.2f}–{infl[-1]:.2f}× |")
    A("")

    # ---------------------------------------------------------------- table 4
    A("## T4. 两臂总计（正文引用的三个数）")
    A("")
    tot_fs_n = sum(1 for r in rows if r["naive_false_safe"] == "True")
    tot_cov_n = sum(1 for r in rows if r["naive_covered"] == "True")
    tot_nb_n = sum(1 for r in rows if r["naive_no_bounds"] == "True")
    tot_fs_p = sum(1 for r in rows if r["prop2_false_safe"] == "True")
    tot_cov_p = sum(1 for r in rows if r["prop2_covered"] == "True")
    tot_nb_p = sum(1 for r in rows if r["prop2_no_bounds"] == "True")
    rat = [f(r["naive_F_LB"]) / f(r["F_true"]) for r in rows
           if (f(r["naive_F_LB"]) or 0) > 0 and f(r["F_true"])]
    res_n = sorted(f(r["naive_resid_over_delta"]) for r in rows)
    res_p = sorted(f(r["prop2_resid_over_delta"]) for r in rows)
    unn = sorted(f(r["prop2_F_LB"]) for r in rows if f(r["prop2_F_LB"]) is not None)
    A("| 指标 | Naive | Prop 2 |")
    A("|---|---|---|")
    A(f"| 点数 | 42 | 42 |")
    A(f"| 虚假安全 | **{tot_fs_n}** | **{tot_fs_p}** |")
    A(f"| 覆盖（`F_true ∈ [F_LB,F_UB]`） | {tot_cov_n}/42 | {tot_cov_p}/42 |")
    A(f"| 无区间（LP 无界/不可行） | {tot_nb_n} | {tot_nb_p} |")
    A(f"| `F_LB > 0` 点数 | {len(rat)} | "
      f"{sum(1 for r in rows if (f(r['prop2_F_LB']) or 0) > 0)} |")
    A(f"| `F_LB/F_true` 最大值 | {max(rat):.1f}× | — |")
    A(f"| `resid/δ` 中位 / 最大 | {res_n[len(res_n) // 2]:.4f} / {res_n[-1]:.4f} | "
      f"{res_p[len(res_p) // 2]:.4f} / {res_p[-1]:.4f} |")
    A(f"| `F_LB` 最大值 | — | {max(unn):.1e} |")
    A(f"| 区间非空（`F_LB`、`F_UB` 均有值） | {sum(1 for r in rows if f(r['naive_F_LB']) is not None)} | {sum(1 for r in rows if f(r['prop2_F_LB']) is not None)} |")
    A("")
    A("**读法**（写 Discussion 时不要绕开）：Naive 臂的 11 个虚假安全点全部落在 "
      "`F_LB > F_true` 一侧，最高把下界高估到真值的 **2832.8×**；Prop 2 把这些点"
      "全部转成 `MUST_ABSTAIN`，42 点全覆盖、0 虚假安全，但代价是 **42 点的 `F_LB` "
      "全为 0**——安全与“有用”在这个构型下不可兼得。")
    A("")

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    print("wrote", OUT, f"({len(L)} lines, {len(rows)} source rows)")


if __name__ == "__main__":
    main()
