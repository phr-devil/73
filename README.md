# Project 73 — 双层复合可展薄壳的内蕴几何感知极限与 Gauss–Codazzi 认证反演

> **面向论文合作者的总导览。** 目标期刊：*Computer Methods in Applied Mechanics and Engineering* (CMAME) / *Journal of the Mechanics and Physics of Solids* (JMPS)。
> 本仓库是**计算力学 + 形式化认证**的完整可复现研究包：理论定稿、认证求解器、三套独立 FEM 靶场、冻结原始 CSV、逐条写作交接文档均已就位。
> 合作者请从下方 [推荐阅读顺序](#2-合作者推荐阅读顺序写论文必看) 开始，写作前先读 [写作红线](#5-写作红线与关键口径提醒置顶防踩坑)。

---

## 0. 写作红线（置顶防踩坑）

写任何文字前必须遵守以下 4 条，违反其一即造成物理或口径错误：

1. **物理构型限定为双层复合可展薄壳**：高模量不可拉伸可展背板（$g\equiv I,\ \det b\equiv0$）+ 偏置低模量软感知表层。**不得**把结论笼统宣称适用于"任意单层均质薄壳"——单层均质模型在力学上自相矛盾，本研究已主动弃用。
2. **禁用"拓扑相变"**：本研究不涉及任何拓扑改变；状态坍缩只是"信息足够的单连通候选区间"，不是拓扑或相变。
3. **状态标签统一用 `SINGLE_COMPONENT`**：表示带噪全局相容集坍缩为单一连通区间，**严格区别于"点唯一识别"**。代码中已无 `UNIQUE` 标签，论文中也不得出现。
4. **3D FEM 中 `No-Geom` 与 `GC-Global` 的 `F_UB/F_LB` 比值不可直接横向比较**：两者把同一个 $\delta_{\text{tot}}$ 施加在不同对象上（`No-Geom` 作用于标量主应变峰值 `q±δ`，`GC-Global/Gauss-Only` 作用于张量三分量 `Y11/Y12/Y22` 再经 2×2 谱传播）。公平比较指标是**覆盖率与虚假安全率**（两者均 100% / 0），详见 §9.4 口径审计。

---

## 1. 项目简介与投稿定位

本项目研究**未知大变形双层复合可展薄壳上的内蕴几何感知极限**：给定布置在软感知表层的三轴平面应变花阵列观测 $Y_{i,j}$（对称 $2\times2$ 张量，允许 $Y_{12}\neq0$ 即主轴斜置），能否**带证书地**反演外部非负法向接触的总法向力 $F$ 与合力中心 $(x_c,y_c)$？核心方法是 `GC-Global`：一条四模块管线（精确有理非对角张量门 → 分量级 Codazzi 差分工图 + Bellman–Ford/SPFA → 全局常数区间交 + 回代 → 核谱外包络 OE-LP 与 Charnes–Cooper 质心认证）。当观测不足以支撑证书时，求解器**弃权（abstain）而非猜测**。

**四项核心科学发现**（详见 `docs/01_THEORY_HANDOFF_V2.md` §1.2）：

1. **几何诱导的可辨识性转变**：从 1D 不可拉伸梁的连续规范自由度（No-Go），跃迁到 2D 可展薄壳的单点有限谱分支压缩（至多两个离散分支），再经跨节点 Codazzi–Mainardi 相容方程降维为单一全局积分常数 $C$ 的认证问题。
2. **曲率空间异质性驱动全局唯一性**：几何最简单的均匀常曲率圆柱面存在不可消除的全局二值碰撞；反而形态更复杂的非均匀弯曲通过全局谱分支交集彻底排除了虚假分支。
3. **非等距拉伸的信息退化边界（上下界严格分离）**：允许面内拉伸与非零高斯曲率时，严格分离集合外含定理（Prop 2A）、条件点估计定理（Prop 2B）与 3D 拉伸球冠碰撞 minimax 下界（Prop 2C），定量证明不可拉伸可展背板的信息论优势，并指出均匀预应变处于 Codazzi 旋度盲区。
4. **"最小额外信息"层级消歧设计律（Theorem 4）**：正面建立 `单层静态 → 单层 + 1 个已知无载参考锚点 → 双层对称差分` 三级信息架构，精确刻画每级消除的几何盲区及风险界演化。

**投稿定位**：理论贡献（No-Go / 可辨识性相变 / 信息退化界 / Theorem 4）适合 *JMPS* 的力学-数学交叉定位；认证管线 + 三套独立 FEM 靶场 + 七方法消融 + 物理安全阈值适合 *CMAME* 的计算方法-验证定位。**诚实范围**：GC 在两套独立非线性 FEM 靶场上覆盖率 100%，但弃权率也常为 100%；非平凡证书（`F_LB>0`）只在复合电子皮肤 A/B 工况成立，裸壳与非等距变形下不成立——所有负结果均如实写入交接文档，不构成物理台架实验或公开实测数据集。

---

## 2. 合作者推荐阅读顺序（写论文必看）

按下列顺序阅读即可直接起草论文，**无需先读源码**：

| 顺序 | 文档 | 负责章节 |
|---|---|---|
| ① | [`docs/01_THEORY_HANDOFF_V2.md`](docs/01_THEORY_HANDOFF_V2.md) | Introduction / Theory / SI：物理构型、符号表、Theorem 1–4 与 Proposition 1–2 的完整证明、误差预算、精确有理数反例 |
| ② | [`docs/02_ALGO_EXPERIMENTS_HANDOFF_V2.md`](docs/02_ALGO_EXPERIMENTS_HANDOFF_V2.md) | Methods / Results / Limitations：M1–M4 伪代码与状态机、三套 FEM 靶场、五组定量结果、六条局限、Figures 1–5 映射、§9 独立 3D 实体 FEM 验证 |
| ③ | [`docs/03_PROP2_42POINT_MATRIX.md`](docs/03_PROP2_42POINT_MATRIX.md) | 附录表格：6 $\varepsilon_{\text{stretch}}$ × 7 $K_{\max}$ 的 42 点逐点展开（naive vs Proposition 2） |

辅助材料：`docs/acceptance_run_2026-12-12.txt`（验收 5/5 完整输出）、`docs/pytest_run_2026-12-12.txt`（早期测试输出，最新为 110 passed）。

---

## 3. 完整目录结构树

```
73/
├── README.md                         本文件：合作者总导览 + 写作红线 + 复现命令
├── SHA256SUMS.txt                    唯一校验清单：14 个冻结 CSV + 源码/测试/文档
├── .gitattributes                    * -text：全局禁用换行转换，保证校验字节一致
├── .gitignore                        忽略 .workbuddy/、__pycache__/、.pytest_cache/、
│                                     *.pyc、benchmarks/fem3d/cache/*.pkl
├── run_acceptance.py                 端到端验收脚本（5 个场景，只读、打印、不写 CSV）
├── demo.py                           最小 API 使用示例
│
├── docs/                             【交接文档】按阅读顺序编号
│   ├── 01_THEORY_HANDOFF_V2.md       理论定稿（写 Intro/Theory/SI）
│   ├── 02_ALGO_EXPERIMENTS_HANDOFF_V2.md  算法+实验交接（写 Methods/Results/Limitations，含 §9 3D FEM）
│   ├── 03_PROP2_42POINT_MATRIX.md    Prop 2 的 42 点矩阵（写附录）
│   ├── acceptance_run_2026-12-12.txt 验收输出存档
│   └── pytest_run_2026-12-12.txt     测试输出存档（早期快照）
│
├── gcglobal/                         【认证求解器】四模块管线，冻结核心代码
│   ├── tensors.py                    M1  TensorField、精确有理非对角门、λ(T) 外包
│   ├── dcs.py                        M1' 双分支证书（∧ 合并规则）
│   ├── codazzi.py                    M2  分量级 Codazzi 差分工图、Bellman–Ford/SPFA
│   ├── intervals.py                  M3  区间算术、全局常数 C 求交
│   ├── globalc.py                    M3' 回代 C → 逐节点幅值区间
│   ├── downstream.py                 M4  OE-LP 力/质心、精确有理对偶证书、三值物理安全判定
│   ├── jointlp.py                    M4' (q,p) 联合 LP：图弧 + 谱盒 + 核
│   ├── solver.py                     管线编排、SolveOptions、状态机
│   ├── synthetic.py                  解析合成场（用于验真）
│   ├── verify.py                     numpy 前端 vs Fraction 后端独立交叉校验
│   ├── acceptance.py                 5 个验收场景
│   └── __init__.py                   公共 API
│
├── benchmarks/                       【靶场与冻结数据】三套独立 FEM + 消融 + 诊断
│   ├── shell_fem.py                  靶场①：裸单层薄壳（Q1 膜 + BFS C1 弯曲）
│   ├── fem_generator.py              靶场①：标定池、样本生成、工况定义
│   ├── run_benchmarks.py             靶场①：七方法表 → raw_results.csv / results_summary.csv
│   ├── composite_skin_fem.py         靶场②：复合电子皮肤（非线性板 + 软层）
│   ├── composite_generator.py        靶场②：标定、域间隙、样本生成
│   ├── run_composite.py              靶场②：七方法表 → composite_*.csv
│   ├── gauge_ablation.py             标量化消融（v1 盒 LP / --v2 OE-LP）
│   ├── run_prop2_sweep.py            Proposition 2：6 ε × 7 K_max 闭环对比
│   ├── joint_lp_diagnostic.py        V2：分层/联合/锚点/双层对比 → joint_lp_*.csv
│   ├── safety_threshold_curve.py     V2：复合 A/B 物理安全阈值扫描
│   ├── fem3d/                        靶场③：独立 3D 实体超弹性双层 FEM（阶段 3 新增）
│   │   ├── solid_fem_q2.py           27 节点 Q2 六面体实体求解器（Neo-Hookean，稀疏牛顿）
│   │   ├── solid_fem.py              辅助 Q1 实体求解器 / 主应变工具
│   │   ├── problem.py                三工况样本生成、标定、缓存 CLI
│   │   ├── mesh_convergence.py       网格收敛（nx=8/12/16/20/24）→ mesh_convergence.csv
│   │   ├── ablation.py               七方法几何消融 + 安全曲线 → fem3d_*.csv
│   │   └── cache/                    可重算样本缓存（gitignore，不入库）
│   └── diagnostics/                  只读根因诊断脚本与 CSV（不改冻结数据）
│
└── tests/                            110 个测试：89 发布 + 14 V2 证书/Joint LP + 7 3D FEM
    ├── test_solver.py / test_globalc.py / test_dcs.py   求解器与模块单元测试
    ├── test_intervals.py / test_exact.py / test_acceptance.py / test_benchmarks.py / test_composite_skin.py
    │                                                    区间/精确后端/验收/靶场测试
    ├── test_jointlp.py / test_downstream.py             V2 证书与联合 LP
    └── test_fem3d.py                                    3D 实体 FEM 求解器与消融测试
```

---

## 4. 论文核心图表与原始 CSV 数据映射表

主图 Figures 1–5 沿用交接文档 §8 的定义；新增 3D 实体 FEM 结果建议作为 Fig. 6（若篇幅允许，否则进 SI）。所有 CSV 均为冻结原始数据，哈希见 `SHA256SUMS.txt`。

| 图 | 主题 | 原始 CSV / 数据源 | 核心指标与画法 |
|---|---|---|---|
| **Fig. 1** | 算法总览：四模块 + 三态状态机 | 手绘/draw.io；数值注释取自 `docs/acceptance_run_2026-12-12.txt` | M1→M4 箭头，M3 分叉 `SINGLE_COMPONENT/AMBIGUOUS/INFEASIBLE`，M4 分叉 `SEPARATED/COLLISION/MUST_ABSTAIN`，旁注 `2δ_tot` 钳制与 `r_safe` |
| **Fig. 2** | 规模与成本分解 | `docs/acceptance_run_2026-12-12.txt` + `benchmarks/composite_raw_results.csv` | `core` vs `M` 斜率 1.89、`BF(worst)` 斜率 4.04；堆叠柱突出 M=16 时 LP≈21×core |
| **Fig. 3** | 裸壳：标量化消融与 OE-LP 升级 | `benchmarks/gauge_ablation.csv` vs `benchmarks/gauge_ablation_v2.csv`；根因 `benchmarks/diagnostics/_diag_gauge_miss.csv` | `F_LB/F_true` 散点（v1 虚假安全红 / v2 蓝）+ 带宽箱线；`resid/δ` vs 出界节点数 |
| **Fig. 4** | Prop 2：42 点闭环 | `benchmarks/noniso_prop2_comparison.csv` | naive `F_LB/F_true` 热力图 6×7（标出 2832.8× / 2338.6×）vs prop2 `resid/δ` 全 <0.4；11 个虚假安全点 → 全转弃权 |
| **Fig. 5** | 复合电子皮肤：七方法 × 三工况主表 | `benchmarks/composite_results_summary.csv`（逐帧 `composite_raw_results.csv`） | 分组柱（覆盖/虚假安全）、`ΔF/F_true` 对数箱线、`F_LB` vs `F_UB` 逐帧误差棒（标出 `F_LB=0` 帧） |
| **Fig. 6** *(新增/SI)* | 独立 3D 实体 FEM：网格收敛 + 七方法消融 + 安全曲线 | `benchmarks/fem3d/mesh_convergence.csv`、`fem3d_ablation_summary.csv`（逐帧 `fem3d_ablation_raw.csv`）、`fem3d_safety_curve.csv` | 主应变峰值误差 <1%（nx=20 vs 24）、反力守恒 <1e-12；覆盖率/虚假安全率/中位耗时；`F_safe/F_true` 扫描。按 §5 红线 4 比较口径 |
| **Fig. A1** *(附录)* | A/B 复合扫描：预算更紧 ≠ 接受率更高 | `benchmarks/diagnostics/_diag_composite_ab.csv` | `w_mean`、`min_margin` 的 A/B 比值（1.23×/1.34×）双轴柱 + `answered` 随 `r_safe` 折线（A、B 重合） |

**冻结 CSV 全清单（14 个）**：`benchmarks/*.csv` 8 个 + `benchmarks/diagnostics/*.csv` 2 个 + `benchmarks/fem3d/*.csv` 4 个。完整路径与哈希见 `SHA256SUMS.txt`；这些是论文的原始输入，**禁止重跑覆盖**。

---

## 5. 写作红线与关键口径提醒（置顶防踩坑）

除 [§0 置顶四条](#0-写作红线置顶防踩坑)外，写作时还需注意：

- **弃权不是失败**：`F_LB=0` 或 `ABSTAIN` 表示"观测不足以支撑证书"，是诚实的安全行为；不得改写为"方法失败"或"估计为 0"。
- **"窄带 ≠ 安全"**：NLS 的 `F_UB/F_LB` 最窄（1.21–1.49）但覆盖率仅 0.40–0.83 且出现虚假安全；区间法以"全弃权换零虚假安全"。
- **V2.0 图约束"非激活"是正面结论**：复合基准上联合 LP = 分层盒 LP（1e-13 内），6–9× 带宽是单层静态观测的信息论极限，不是分层丢弃相关性；不得写成"图约束无效所以方法无价值"。
- **3D FEM 的 $\delta$ 覆盖局限**：标定在近名义曲率帧上完成，测试域含大曲率扰动；B 工况 16% 帧模型残差超 $\delta$（六方法共享局限），须如实写入 Limitations。
- **远场锚点负结果**：B 工况（波浪变号曲面）`GC-Global + Anchor` 覆盖率降至 0.86、虚假安全率 0.182，须写入 Limitations（见 §9.4）。

---

## 6. 一键复现与验真命令

```bash
# 1) 全量测试（预期 110 passed；不得修改 gcglobal/ tests/ 核心代码）
python -m pytest tests -q

# 2) 端到端验收（预期 5/5 PASS，只读打印、不写 CSV）
python run_acceptance.py

# 3) 最小 API 示例
python demo.py

# 4) 冻结 CSV 哈希校验（预期 14 项全部 OK；禁止重跑覆盖这些 CSV）
grep '\.csv' SHA256SUMS.txt | sha256sum -c -

# 5) 全量清单校验（源码/测试/文档快照；核心代码经 V2.0 合法升级后，
#    其中 12 项源码哈希为旧基线，属预期；冻结 CSV 始终全 OK）
sha256sum -c SHA256SUMS.txt
```

**记录环境**：Python 3.13.14、NumPy 2.5.4、SciPy 1.18.1、Windows、HiGHS via `scipy.optimize.linprog`。3D FEM 三工况缓存可由 `python -m benchmarks.fem3d.problem --regimes A,B,C --nx 12 --workers 6` 现场重算（写入被 gitignore 的 `cache/`），网格表与消融表分别由 `python -m benchmarks.fem3d.mesh_convergence`（可设 `FEM3D_WORKERS=6`）与 `python -m benchmarks.fem3d.ablation` 生成。

> **注意**：上表第 4 条是论文数据的验真正式口径；第 5 条中源码哈希不一致源自 V2.0 对 `gcglobal/`、`tests/` 的合法升级（新增精确有理证书、Joint LP、3D FEM 测试），**不涉及任何冻结 CSV**。

---

*最后更新：2026-12-22 · 交接版本 V2.0 · 目标期刊 CMAME / JMPS*
