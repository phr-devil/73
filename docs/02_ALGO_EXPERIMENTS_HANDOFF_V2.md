# 项目 73 · 算法 / 实验 / 复现交接书

**读者对象**：负责论文撰写与绘图的合作者。**目标**：无需读完全部源码，即可准确写出
Algorithm / Methods、Results、Discussion & Limitations，并直接调用冻结 CSV 画出主图。

| 项目 | 值 |
|---|---|
| 仓库根 | `D:/Antigravity-work/73` |
| 求解器包 | `gcglobal/`（v1.1.0，`__version__`） |
| 基准包 | `benchmarks/`（两套独立 FEM 靶场 + 三套对照实验） |
| 交接状态 | 求解器与基准**已冻结**：`pytest` **89 passed**；`run_acceptance.py` **5/5 PASS** |
| 冻结时刻 | 2026-12-12（本文件生成时的全部 CSV 均已登记 SHA-256，见 §6.3） |
| 运行环境（capture 记录） | Python **3.13.14**、NumPy **2.5.4**、SciPy **1.18.1**、Windows + Git Bash、HiGHS（`scipy.optimize.linprog` 后端） |
| 复现记录文件 | `docs/acceptance_run_2026-12-12.txt`（5/5 全量输出）、`docs/pytest_run_2026-12-12.txt`（89 passed） |

> **纪律声明**：本文件与 `docs/prop2_42point_matrix.md` 都是**只读**产物——生成过程只解析既有
> CSV 与源码，未重跑、未修改、未覆盖任何生产代码或冻结 CSV。§6.3 的校验和可用于逐字节回溯。

---

## 0. 一页速览（写 Abstract / Intro 时可直接引用）

GC-Global 是一个**全局认证（certification）求解器**：输入是一张张量场观测网格
（每个节点一个对称 2×2 张量 `Y ∈ R^{2×2}`，允许 `Y12 ≠ 0`，即主轴斜置），输出是
**一个全局常数 `C` 的区间**、**逐节点的幅值区间**、以及**下游任务量（总法向力 `F`、
接触质心 `(x_c, y_c)`）的认证区间**，并对"无法认证"明确弃权（`MUST_ABSTAIN`）。

三句话概括论文卖点：

1. **可认证性来自数据，不来自假设**：分量级 Codazzi 差分给出与谱分支无关的单一漂移，
   于是"选哪一支特征值"变成 `C` 空间求交的**结果**（`SINGLE_COMPONENT` / `AMBIGUOUS_BRANCHES`），
   而不是需要额外输入的 `aligned` 启发式。
2. **证书是双层的，且两层都出声**：M1–M3 用精确有理数算术守住"张量 → 幅值"这一层；
   M4 用 HiGHS 线性规划守住"幅值 → 任务量"这一层，并在模型不可信时**拒答**而不是猜。
3. **代价被诚实量化**：在裸壳（bare shell）与复合电子皮肤（composite skin）两套独立
   非线性 FEM 上，GC 的覆盖是 100%，但弃权率也常常是 100%；它能做到的最强结果
   （`F_LB > 0`、非平凡认证）**只在复合皮肤工况 A/B 上首次成立**（30/30），在裸壳与
   非等距工况上不成立。这既是它的结论，也是它必须写进 Limitations 的地方（§4）。

**论文可以写的**：形式化条件、算法、复杂度分解、两套 FEM 上"覆盖/虚假安全/带宽/弃权"
的同口径对比、以及全部负结果。
**论文不能写的**：任何"GC 在实用意义上优于基线"的笼统结论。基线在覆盖与带宽上常常
更好，GC 的差异在于**虚假安全率 = 0 且给出可审计的弃权理由**（见 §3.5、§4.1）。

---

## 1. 算法架构与核心伪代码（供撰写 Methods）

### 1.1 符号与输入输出

| 记号 | 含义 | 代码位置 |
|---|---|---|
| `Y_u` | 节点 `u=(i,j)` 的对称 2×2 观测张量（经平行曲面 Green–Lagrange 应变） | `gcglobal/tensors.py` |
| `δ_tot` | **总观测半径**（模型间隙 + 噪声），逐 regime 一个标量，标定得到 | `SolveOptions.delta_tot` |
| `λ_1 ≤ λ_2` | `Y_u` 的两特征值（`eigvalsh` 前端算，精确有理数后端复核） | `gcglobal/exact.py` |
| `Q_{u,k}` | 节点 `u` 第 `k` 支的**单点可行集**（闭区间，投影到 `[0,∞)`） | `TensorField.q_sets` |
| `d_e`, `w_e` | 边 `e` 的**分量级 Codazzi 漂移**与其**外向预算** | `gcglobal/codazzi.py` |
| `[L(u), U(u)]` | 以根节点为锚的相对势包络（前向/后向最短路） | `gcglobal/dcs.py` |
| `C` | 全局常数（幅值的共模分量），**唯一要解的未知量** | `gcglobal/globalc.py` |
| `[q_lb, q_ub]` | 点（幅值）约束盒；OE-LP 下由 `[A,B]` 双矩阵包络承载 | `gcglobal/downstream.py` |
| `G_0`, `A ≤ Φ ≤ B` | 弹性传播核（标定）；核谱夹逼的外包络 | 同上 |
| `F`, `(x_c,y_c)` | 总法向力、接触质心（下游任务量） | 同上 |
| `R_safe` | 过载判据的安全系数（默认 **1.25**） | `SolveOptions.r_safe` |

### 1.2 四模块流水线（伪代码，可直接改写为 Algorithm 1）

```
INPUT : tensor field Y on M×M grid, radius δ_tot, kernel G0 (or enclosure [A,B]),
        coordinates (x,y), regularity moduli (c2,c3), scheme ∈ {A,B}, policy ∈ {abstain,relax}
OUTPUT: status, C-interval(s), per-node [q_lb,q_ub], [F_LB,F_UB], centroid box, verdict

# ---------- Module 1: exact single-node feasible sets -------------------------
for each node u:
    (λ1,λ2) ← eigvalsh(Y_u)                       # float front end (fast, untrusted)
    B_k     ← outward_rational_bracket(Y_u, k)     # Fraction sqrt-bracketing
    B_k     ← B_k ⊕ [−δ_tot, +δ_tot] ⊕ ulp_pad_2x2 # outward widening only
    if B_1 and B_2 overlap:                        # double-eigenvalue regime
        require merged_branch_gate(Y_u, L, R)      # exact: P(L)≥0 ∧ P(R)≥0 ∧ L ≤ tr/2 ≤ R
    assert has_eigenvalue_in_interval(B_k)  for every live branch   # 2nd, independent predicate
    Q_{u,k} ← B_k ∩ [0,∞)                          # PROJECTION — only after the gate
gate.ok ← no failure                              # else status = GATE_FAILED (abort)

# ---------- Module 2: component-level Codazzi graph + all-pairs envelope -------
for each grid edge e = (u→v):
    d_e ← component_codazzi_increment(Y, e)        # (Δ_x Y22 − Δ_y Y12) or (Δ_y Y11 − Δ_x Y12)
    ζ_e ← max(|d_e|/h, ζ_floor)                    # floor widens only
    w_e ← 4δ_tot + |ζ_e|·c2·h²                     # scheme A (first order, C²)
       or 3δ_tot + ¼|ζ_e|·c3·h³                    # scheme B (trapezoid interior, C³)
    w_e ← w_e + Δw_e^noniso                        # optional Prop-2 widening (uniform widening)
(U, L) ← SPFA_forward_and_backward(arcs {d_e ± w_e}, root u0)   # outward-rounded, dyadic grid
if negative cycle found:                           # NOT an exception
    policy=abstain → cut violating cells (plaquette-localised), re-run, abstained nodes
    policy=relax   → inflate w on exactly the cycle's arcs, iterate (cap 1e5×), report relaxed edges
envelope:  q_u ∈ [C + L(u), C + U(u)]              # one envelope, branch-free

# ---------- Module 3: intersection in C-space, then back-substitution ---------
for each node u, each live branch k:
    C must lie in  Q_{u,k} ⊖ [L(u), U(u)] = [lo_k − U(u), hi_k − L(u)]
C_set ← ⋂_u ( ⋃_k  that interval )                 # union per node, intersection across nodes
status ∈ {SINGLE_COMPONENT, AMBIGUOUS_BRANCHES, INFEASIBLE}
for each node u:  q_u ← Q_{u,k} ∩ (C_set + [L(u), U(u)])   # back-substitution
abstained / unreachable node → (−∞,+∞): drop the constraint (sound), never a partial box

# ---------- Module 4: downstream task certification --------------------------
F_LB ← min Σ_k p_k   s.t.  B p ≥ y − δ,  A p ≤ y + δ,  p ≥ 0       # OE-LP (A=B=G0 → box LP)
F_UB ← max Σ_k p_k   same constraints
(x_c,y_c) via Charnes–Cooper  y = p/σ, t = 1/σ:
    min/max Σ_k x_k y_k  s.t.  B y − t q_ub ≤ 0, t q_lb − A y ≤ 0, Σ y = 1, y ≥ 0, t ≥ 1/F_UB
J_UB ← F_UB − R_safe·F_LB ;  J_LB ← F_LB − R_safe·F_UB
verdict ← SEPARATED (J_UB ≤ 0) | COLLISION (J_LB ≥ 0) | MUST_ABSTAIN (otherwise)
if any node was falsified/relaxed:  SEPARATED → MUST_ABSTAIN     # 禁止假安全（solver.py:443）
```

### 1.3 状态机（三态 + 降级），写 Methods 时建议原样给出这张表

| 层 | 取值 | 触发条件 | 语义 | 论文里该怎么说 |
|---|---|---|---|---|
| M1 精确门禁 | `ok` / `GATE_FAILED` | 任一支的精确判据失败 | 数值前端与精确后端不一致，或 `δ_tot` 太小 | 前置门禁失败即整体拒答，绝不继续 |
| M2 一致性 | `healthy` / `NegativeCycle` | plaquette 环量 > 四边预算之和 | 观测**不可积**（非 Codazzi） | 这不是数值噪声，是模型被证伪 |
| M3 全局常数 | `SINGLE_COMPONENT` | `C_set` 单连通 | 唯一共模幅值 | 主结果 |
| M3 | `AMBIGUOUS_BRANCHES` | `C_set` 为多个分离区间 | 两支都空间常值（如常数柱面），数据本身不可分辨 | 诚实歧义，**不是**失败 |
| M3 | `INFEASIBLE` | `C_set` 为空 | 没有任何单一 `C` 能解释全部节点 | 定位到冲突节点 |
| 整体 | `CERTIFIED` | 门禁通过、无证伪、`C` 已解 | 幅值层出证书 | |
| 整体 | `MODEL_FALSIFIED` | 存在负环记录（abstain/relax 后仍记录） | 模型被数据证伪 | 必须报告，且下游强制降级 |
| 整体 | `MUST_ABSTAIN` | 节点被割开或上游弃权 | 该节点/该帧无证书 | 弃权 ≠ 失败，是可审计的拒答 |
| 下游 | `SEPARATED` | `F_UB − R_safe·F_LB ≤ 0` | 最坏情况仍在安全系数内 | 唯一"有效作答" |
| 下游 | `COLLISION` | `F_LB − R_safe·F_UB ≥ 0` | 任何可行 `p` 都过载 | 反向断言 |
| 下游 | `MUST_ABSTAIN` | 区间跨越阈值，或上游降级 | 不猜 | 绝大多数实验帧落在这一格 |

### 1.4 关键发现 ①：**封装（Enclosure）与投影（Projection）的顺序纪律**

这是必须写进 Methods/Remarks 的第一条工程—数学纪律（源码论证见 `gcglobal/tensors.py` 模块 docstring）：

1. 先**封装**：由 `Y_u` 得到**外向**区间 `B_k = [lo_k, hi_k]`（精确有理数，按 `δ_tot` 与
   `ulp_pad_2x2` **只向外**加宽），并声明命题 `λ_k ∈ B_k`。**这条命题是唯一允许被精确门禁
   检验的东西。**
2. 再**投影**：物理幅值非负，于是单点可行集 `Q_{u,k} = B_k ∩ [0,∞)`。截断只会**删点**，
   故 `C_{u,k} ⊆ B_k ∩ [0,∞)` 对一切可容许 `λ_k ≥ 0` 仍成立，可靠性由单调性继承，
   **不需要任何新的"特征值落在区间内"论证**。

把两步混为一谈是范畴错误，且在真实数据上** loudly 失败**：对一个受压节点
`λ_1 < 0 < hi_1`，投影后的 `[0, hi_1]` 里**一个特征值都不含**（`λ_1` 在其下方、`λ_2` 在其上方），
在投影区间上跑门禁会在**每个**这类节点上报失败，尽管原始区间完全正确。合成场
（`Y ⪰ 0`）永远碰不到这条路径，而非线性壳的增量在 **63/64 以上节点**都是 `λ_1 < 0`
（见 §2），于是这条纪律是"能不能跑真实数据"的分水岭。同理，双分支合并的
`merged_branch_gate` 必须在**原始包络** `[lo_1, hi_2]` 上求值，合并后的可行区间是它的投影。

**双分支合并的外含判据（必须写成 ∧，不能写成 ∨）**：当两支加宽区间重叠时，`Q_tot` 是一个
合并区间 `[L,R]`，它是**外向包络**，必须同时包含两个特征值：

```
P_Y(L) ≥ 0   ∧   P_Y(R) ≥ 0   ∧   L ≤ tr(Y)/2 ≤ R        （Lemma 1.1，精确有理数）
```

必要性：`P_Y` 是顶点在 `tr/2` 的凸抛物线，若两根都在 `[L,R]`，则顶点必在区间内（第三项），
且两端点在根区间外（前两项）。充分性：顶点在区间内时，`P(L) ≥ 0` 迫使 `L ≤ λ_1`
（否则 `L ≥ λ_2` 与 `L ≤ tr/2` 矛盾），对称地 `R ≥ λ_2`。**弱化成 `∨` 会放过只含一个根的
区间**——例如根 `{1,3}` 与区间 `[1.1,3.1]` 漏掉 `λ_1=1`，`∨` 判据会误判通过。
实现在顶点落到区间外时直接返回 `False`（此时两端点在同一单调支上，最多含一个根，
外含要求不可满足）。该判据与平方根夹逼判据**互相独立**（多项式符号 vs 开方夹逼），
合并节点要求两者同时通过——这就是"零泄漏"的来源。注意两者问的问题不同：
`has_eigenvalue_in_interval` 问"**存在**特征值"，`merged_branch_gate` 问"**全部**特征值"，
蕴含关系是单向的。

### 1.5 关键发现 ②：复杂度实测分解（**核心路径与 LP 必须分开计量**）

三条计时口径必须分开写，混在一起会被审稿人误读为"算法是 O(M^4)"：

* `core_ms` = **M1 + M2 + M3**（精确有理数 + 路径机制）：`SolveResult.core_ms`；
* `LP ms` = **M4**（HiGHS，每帧 5–6 次 LP：`F_LB`、`F_UB`、质心 4 次）；
* `BF(worst) ms` = **最坏情形 Bellman–Ford 路径求解**（`V·E` 量级），是诊断量，不是认证核心。

**Captured run（`docs/acceptance_run_2026-12-12.txt`，§2/5 全量在案）**：

| M | 节点数 | status | M1 ms | M2–M3 ms | **core ms** | **LP ms** | BF(worst) ms |
|---|---|---|---|---|---|---|---|
| 4 | 16 | `AMBIGUOUS_BRANCHES` | 1.14 | 0.48 | **1.72** | 8.6 | 0.0 |
| 8 | 64 | `CERTIFIED` | 4.28 | 1.31 | **5.64** | 36.3 | 0.6 |
| 12 | 144 | `CERTIFIED` | 9.99 | 2.99 | **12.95** | 146.5 | 3.2 |
| 16 | 256 | `CERTIFIED` | 17.72 | 5.52 | **23.70** | 498.3 | 10.5 |

拟合指数（同一次 capture，`repeats=2`）：**core ~ M^1.89**、frame ~ M^2.77、
**Bellman–Ford(worst) ~ M^4.04**。

> **测量不确定度必须如实交代**：wall-clock 在同一台机器、同一份代码上三次 capture 之间
> 波动明显——`core` 在 M=4 处落在 **1.55–1.72 ms**、在 M=16 处落在 **21.51–41.69 ms**，
> `LP` 在 M=16 处落在 **365–818 ms**，而**拟合指数稳定在 core 1.83–1.90、BF 3.83–4.13**。
> 论文正文应引用 `docs/acceptance_run_2026-12-12.txt` 的这一份（并注明硬件与负载），
> 附录可给出跨 capture 的区间，**不要**把某一次的绝对值当作可复现的常数。
>
> 应当这样写结论：**认证核心是亚三次（≈M^1.9），主导成本是与网格规模同阶增长的
> 稠密核 LP（M=16 时约为核心路径的 21×）**；`O(M^4)` 的曲线是"最坏情形 V·E 路径求解"，
> 绝对值极小（M=16 时 10.5 ms，远小于 498 ms 的 LP），不构成实用性瓶颈。

其他两个必写的实现事实：

* M=4 报 `AMBIGUOUS_BRANCHES` 是**正确行为**（每边只有 4 个节点，无法分辨 ruling 尺度的
  异质性，两支都存活），不是缺陷；论文若展示 M=4 必须同时说明。
* 每帧 LP 次数为 5–6（`SolveResult.diagnostics["n_lp_solves"]`）；`r_safe` 只进入判据，
  不进入 LP。

---

## 2. 独立非线性 FEM 靶场（供撰写"避免 inverse crime"的实验设置）

### 2.1 为什么要两套靶场

`inverse crime` 的定义是：数据由与求解器共享离散化/线性化假设的模型生成。本项目的对策是
**完全独立实现**：`benchmarks/shell_fem.py` 不 import `gcglobal` 的任何东西——没有线性叠加、
没有有限差分模板、没有核、没有 Codazzi 机制。求解器看到的只有"每个节点一个 2×2 张量与一个
半径"，真值是**用户施加的节点载荷**，求解器永远看不到。

| | 靶场 1：裸单层薄壳 | 靶场 2：复合柔性电子皮肤 |
|---|---|---|
| 文件 | `benchmarks/shell_fem.py`、`benchmarks/fem_generator.py` | `benchmarks/composite_skin_fem.py`、`benchmarks/composite_generator.py` |
| 物理构成 | 单层非线性 Kirchhoff 壳（背板本身即传感器） | 不可拉伸非线性背板 + 软弹性体感知层 |
| 观测面 | `ζ = −t/2`（压头**对侧**、受压时受拉的面） | 背板在 `ζ = +t/2`（与软层粘接的界面），权重 `w_plate = 0.35` |
| 存在意义 | 暴露"各向异性弯曲 + 标量化观测"的**物理边界**（几何上把非平凡认证排除掉） | 在目标构型上检验**非平凡实用认证**能否成立 |
| 关键结论 | `F_LB = 0` 在 30/30 帧成立（§4.1） | 工况 A/B `F_LB > 0` **30/30**（§3.5） |

### 2.2 力学模型与离散（写 Experimental Setup 的"一句准"版本）

* **面内**：双线性 Q1 `(u,v)` + von Kármán / 浅壳应变
  `E = sym(grad u) + ½ grad(w) ⊗ grad(w) − b₀ w`。`−b₀ w` 是曲率参考构型的
  膜—弯耦合项：有背景曲率时，面外挠度受膜作用抵抗，局部接触刚度随 `b₀` 上升
  ——这正是"应力刚化"（stress stiffening），复合皮肤要复用的物理效应。
* **弯曲**：Bogner–Fox–Schmit C1 双三次 Hermite 单元，自由度 `(w, w_x, w_y, w_xy)`，
  曲率是场的真二阶导数而非差分模板。
* **材料**：St Venant–Kirchhoff 平面应力 + 弯曲刚度 `t³/12`；`E=1`、`ν=0.30`、`t=4×10⁻³`。
* **求解**：总拉格朗日 **Newton–Raphson**，4 个载荷步，`newton_tol=1e-11`，`newton_max=30`。
* **载荷**：节点法向力，经**非各向异性泊松平滑**（`ℓ=0.12`、`θ=25°`、`aniso=0.15`）与 Neumann
  无通量边界，把试件有限尺寸的影响带入观测场。
* **观测（精确平行曲面 Green–Lagrange 应变）**：

```
E^(ζ) = E − ζ b + ½ ζ² (b·b),      b = b₀ + κ,   κ = −(w_xx, w_yy, w_xy)
```

  `½ ζ² b²` 项是偏置面的二阶几何修正，量级为前导项 `−ζ b` 的几个百分点——**数值上可见，
  不是装饰**（论文里可明确写出这一点，它是"我们真的做了二阶几何"的证据）。
* **域**：FE 网格 `M=10`，四周各留一层边界单元；接触与传感阵列只落在**内点** `M_obs = 8`
  （64 节点）。支撑边上的载荷是惰性的（`w` 自由度被约束），若核覆盖整网格就会出现全零列
  ——那是下游 LP 的自由方向、会使 `max Σp` 无界；物理上支撑边也不存在接触。
* **标量化**：报告量是**增量**峰值平行曲面应变 `q_u = max(0, λ_max(ΔE^(ζ))_u)`，
  在零点整流（接触柔度换能器不能报告负柔度）。由构造 `q(0)=0`，因此线性前向模型
  `q ≈ G₀ p` 无截距，与下游 LP 的 `p ≥ 0` 相容。

### 2.3 标定协议（同名同口径，两套靶场共用）

* **共享的离线干净标定池**：每个 regime 40 个干净帧（`n_calib=40`），**只用干净/名义帧**，
  绝不用待测帧，绝不用测试集标签。
* `G₀`：零载荷处的 `dq/dp`（在 `0.02·p_scale` 处取导数量级，`compliance_kernel`）。
* `δ_tot`：裸壳 `δ_tot = 1.5·max_clean|q_FEM − G₀p| + 3σ`，`σ = 0.003·q_target`；
  复合皮肤把"干净名义帧"换成**声明工作域**上的最大残差（`domain_gap`，12 帧 × 4 档幅值，
  含 `mod∈[0.6,1.4]`、曲率符号、ε），见 §4.2 的教训。
* `(c₂, c₃)`：由干净名义帧上 A/B 两种模板的**截断差** `max|d_A − d_B|` 反推
  （`codazzi.calibrate`）。**绝不能在待测帧上标定**——否则缺陷会撑大自身预算而自我吸收，
  模型失去可伪性。
* 真值：FEM 施加的节点载荷 `F = Σ p`、质心 `(x_c,y_c)`；不进入任何方法的输入。

### 2.4 三组工况定义（`benchmarks/fem_generator.py::REGIMES`）

| regime | 物理 | 参数（源码值） | 采样 |
|---|---|---|---|
| **A** `iso_bend` | 等距变曲率弯曲（幅值与轴同时变化），1–3 点/小面按压；对抗姿态中有一个"压点正好落在凸脊上"（局部曲率刚化抵消按压，线性核**高估**幅值） | `M=8`、`kA=12`、`θ₀=20°`、`θ` 扫 35°、`k_var=0.45`、`w/t=0.04`、`σ_press∈(0.06,0.16)`、`ε=0`、seed `20261212` | 50 随机 + 10 对抗 + 40 标定 |
| **B** `wave` | 变号波（`x` 方向 `cos`），存在曲率拐线；A/B 模板在此差别最大（`O(h²)` vs `O(h³)` 最显著处正是曲率过零处） | `M=8`、`kB=10`、`freq=1.25`、`θ₀=25°`、`w/t=0.06`、1–2 按压、`σ∈(0.06,0.14)`、`ε=0`、seed `20261213` | 同上 |
| **C** `cap_saddle` | **非等距**超弹性预拉伸：球冠/鞍面 + 面内预应变 `ε_stretch`；用于 `CERTIFIED → ABSTAIN → FALSIFIED` 相位扫描 | `M=8`、`kC=14`、`ε=0.006`、`w/t=0.30`、1–2 按压、`σ∈(0.05,0.12)`、seed `20261214` | 同上 |

训练/测试划分：`n_random` 的前 60% 为 train、其余与对抗帧为 test；标定池独立（`split="calib"`）。
所有种子逐样本记录在 CSV 的 `seed` 列，可逐帧复现。

### 2.5 靶场 2：复合柔性电子皮肤（`composite_skin_fem.py`）

**为什么需要它**：单层薄壳在点压下的局部弯曲增量 `ΔY` 接近秩一，小特征值被 `−ζb₀` 钉死、
**与载荷无关**；模块 1 的包络因此在几乎每个节点都含 `0`，`F_LB = 0`，非平凡认证在几何上
就被排除——这是试件的性质，不是求解器的缺陷（三组 regime 全部实测如此，§3.3/§4.1）。
真实触觉皮肤不是裸壳，而是**复合体**：刚性不可拉伸背板 + 软弹性体层，后者既把接触压力
**扩散**到背板，**本身又是换能器**（读自己的面内泊松膨胀）。两件事都从连续介质力学建模，
不复用 `gcglobal` 的任何东西：

* **载荷扩散核 `W`**：外表面法向力 `p` 传到背板为 `q = W p`，`W` 为宽度 ≈ 层厚的
  **双随机核**（Sinkhorn 60 次迭代 + 对称化）。双随机的含义是 `Σ(Wp) = Σp`
  ——层只重新分布法向力，**从不产生**它；只做行归一化的核会悄悄在边界造力，
  `F_true` 就不再是背板真正受到的力。
* **软层泊松膨胀**：薄软层在局部法向压力下，斑块核心近似单轴**应力**状态
  （`σ_zz = −p`，侧向自由），面内应变为各向同性双轴拉伸
  `ε_xx = ε_yy = ν_eff p / E_eff`。保留两项显式修正：
  - **各向异性**：沿固定微结构轴 `θ`（`dev_deg=30°`）的 **5–10% 偏应力**分量
    （取 `dev_frac = 0.07`）。轴由材料固定、不随载荷转动——这才是真实换能器阵列的样子；
  - **应力刚化**：局部层柔度被背板背景曲率调制
    `m(x) = 1 − κ_c (|b₀(x)|/b_ref − 1)`，`κ_c = 0.15`。符号是**减号**：粘在曲面子上的膜
    带随曲率增长的膜预应力，因此**曲率越大越硬（柔度越小）**。这一点在实现中曾被写反
    （`+κ_c` 即应力软化），与物理和本文档矛盾，已改正并重跑。
* **背板应变**：`benchmarks.shell_fem.ShellFEM` 在 `ζ = +t/2` 的平行曲面应变，权重
  `w_plate = 0.35`。
* **观测**：

```
ΔY = w_plate · ΔY_plate(q) + ΔY_skin(p)
ΔY_skin = (iso + dev·cos2θ) e_x e_x + (dev·sin2θ)(e_x e_y + e_y e_x) + (iso − dev·cos2θ) e_y e_y
iso = c_iso · m(x) · (W p)_x ,   dev = c_dev · (W₂ p)_x ≥ 0        # 两特征值 = iso ± dev
```

  **两个直接后果**：(i) 斑块核心两特征值**同为正**，于是被认证的幅值盒有**严格正的下端**
  ——这正是 `F_LB > 0` 得以成立的前提；(ii) `iso`、`dev` 都是 `p` 的**线性**函数且 `dev ≥ 0`，
  故标量化 `λ_max = iso + dev` 也线性，剩下的唯一非线性只有背板（权重 0.35）——这就是
  为什么复合皮肤的模型间隙（以及 `δ`）相对裸壳会塌下来。
* **族常数而非逐试件常数**：`c_iso`、`c_dev`、`b_ref` 在名义几何上**一次性**求出，
  写回 `CompositeSpec` 后由 `@lru_cache composite_spec(key)` 共享给全族。逐试件重算会把
  层刚度绑到该试件的板刚度上（物理错误），实测在 `mod=0.62` 帧上读数被放大 **2.4×**；
  `c_dev` 漏作族常数则让 7% 各向异性比例随试件漂移（实测 6.36e5 vs 6.59e5）。
* **复合标定台账（captured run，`composite_results_summary.csv` 同源）**：

| regime | `δ/q_max` | `λ₁/q_max` | clean gap / q_max | domain / clean | `kernel_min` | Codazzi |
|---|---|---|---|---|---|---|
| A | 0.356 | 0.869 | 7.88e−06 | 29379× | 0.046 | healthy |
| B | 0.266 | 0.869 | 9.49e−06 | 18040× | 0.076 | healthy |
| C | 1.107 | 0.981 | 5.25e−02 | 14× | **−0.465** | healthy |

`domain/clean` 这三个数字本身就是一个必须写进论文的教训：**只在干净名义帧上标定半径，
会比部署族上的实际误差小 1–4 个数量级**（敏感性根因见 §4.2）。

---

## 3. 完整定量实验结果总表（全部取自冻结 CSV，精确到有效位）

### 3.1 核心验收与规模基准（`docs/acceptance_run_2026-12-12.txt`，5/5 PASS）

**场景 1 —— 37° 斜向变曲率，`M=12`，144 节点，`Y12 ≠ 0` 处处成立，无分支选择、无参考轴**

| 量 | 值 |
|---|---|
| 主轴角 | `[36.99, 37.02]°`；`min|Y12| = 4.8036e−02` |
| `q_true` 范围 | `[0.5500, 2.0215]` |
| 谱间隙（最小） | `0.1000`（两支确实可分） |
| `C_global` | `[0.617824708, 0.618424708]`，宽 `6.00e−04`，**1 个连通分量** |
| `C_true`（根节点） | `0.618085626` |
| 认证带（最大） | `6.00e−04`（`δ_tot = 3.0e−04`，即带宽恰为 `2δ_tot`） |
| `F` 界 / 真值 | `[4.185735, 4.238387]` / `4.211551` |
| 质心 `x` 盒 / 真值 | `[0.489569, 0.496610]` / `0.493082` |
| 质心 `y` 盒 / 真值 | `[0.493180, 0.500205]` / `0.496694` |
| `J_UB` | `−0.993782`（≤ 0 ⇒ `SEPARATED`） |
| 计时 | `159.5 ms` 总 / **`14.4 ms` core** / 6 次 LP |
| Codazzi 预算 | `curl_max = 2.669e−03 ≤ plaquette budget 1.623e−02`（healthy） |
| 有理审计 | 覆盖 **144/144**，精确特征值 **144/144**，弧前提违例 **0** |

**场景 2 —— 规模扫描**：见 §1.5 表（core `1.72 / 5.64 / 12.95 / 23.70 ms`）。

**场景 3 —— 负权环降级（非等距过度拉伸注入一个角）**

| 项 | 值 |
|---|---|
| 先验（干净帧标定） | `c₂=0.6780`、`c₃=6.1018`、`gap=3.35e−03`（**从未在待测帧上标定**） |
| `policy=abstain` | `MODEL_FALSIFIED`；认证 **76/100**；2 条记录；弃权点局部化 `(5,5),(5,6),(5,7),(5,8),(6,5),(6,6)…`；verdict `MUST_ABSTAIN`（**从不** `SEPARATED`） |
| `policy=relax` | `MODEL_FALSIFIED` / `SINGLE_COMPONENT`；全部认证；**115 条边**被放宽；verdict `MUST_ABSTAIN` |
| 对照（纯各向同性幅值） | `CERTIFIED`；0 条记录；**100/100** 认证 |

读法：**模型拒绝的是"不可积性"，不是曲率本身**——纯幅值拉伸是梯度、永远可积，不会被误判。

**场景 4 —— 常数柱面（两支都空间常值 ⇒ 诚实歧义）**

| 分量 | 区间 | 宽 | 含 |
|---|---|---|---|
| 1 | `[0.1297000, 0.1303000]` | `6.00e−04` | `q_B = 0.1300` |
| 2 | `[0.4197000, 0.4203000]` | `6.00e−04` | `q_A = 0.4200` |

分离度 `0.289400`（真支间隙 `q_A − q_B = 0.2900`）；`C_interval()` 返回 `None`
（不谎称唯一）；单帧 `13.8 ms`；零弃权。

**场景 5 —— Scheme A vs B（`M=12`，同一帧、同一 `δ_tot`）**

| 指标 | A | B | A/B |
|---|---|---|---|
| 平均边预算 `w` | `1.006996e−02` | `3.904025e−03` | **2.579** |
| 最大边预算 `w` | `1.826748e−02` | `1.074817e−02` | 1.700 |
| 最大漂移残差 | `2.427035e−03` | `2.360222e−03` | 1.028 |
| 残差/预算 | 0.5817 | 0.5817 | 1.000 |
| 最小预算裕度 | `1.697504e−03` | `1.418808e−03` | 1.196 |
| `C` 区间宽 | `6.000e−04` | `6.000e−04` | **1.000** |
| 认证带（最大） | `6.000e−04` | `6.000e−04` | 1.000 |
| core ms（M1–M3） | 13.05 | 13.95 | 0.935 |
| frame ms（含 LP） | 157.22 | 162.05 | 0.970 |

读法（本文档最重要的一条 A/B 结论）：**B 的预算是 2.58× 更紧、残差却几乎相同，前提更强
（C³ vs C²）；但两方案报出的 `C` 宽度完全相同，因为该宽度被根节点自身的数据区间
`2δ_tot` 钳死，而不是被路径机制决定——图只可能加宽，永不收窄。**

### 3.2 Scheme A vs B 在真实连续体曲率拐点上的对照（900 行扫描）

数据源：`benchmarks/diagnostics/_diag_composite_ab.csv`（900 行 = 3 regime × 30 帧 ×
5 档 `r_safe` × 2 方案），生成脚本 `benchmarks/diagnostics/_diag_composite_ab.py`。

| regime | `w_mean` A | `w_mean` B | A/B | `min_margin` A | `min_margin` B | A/B | 同 verdict | 同 `n_certified` | `C_width` 一致 |
|---|---|---|---|---|---|---|---|---|---|
| A | 2.2281e−02 | 1.8040e−02 | **1.235** | 8.866e−02 | 6.616e−02 | **1.340** | 30/30 | 30/30 | 差 < 7e−12 |
| B | 2.5315e−02 | 2.0472e−02 | **1.237** | 1.006e−01 | 7.490e−02 | **1.343** | 30/30 | 30/30 | 差 < 7e−12 |
| C | 8.5612e−03 | 6.9412e−03 | **1.233** | 3.416e−02 | 2.554e−02 | **1.337** | 30/30 | 30/30 | 差 < 7e−12 |

**有效作答数扫描**（`answered` = verdict ∈ {SEPARATED, COLLISION}；括号内为其中被覆盖的帧数）：

| regime | `r_safe` | A | B |
|---|---|---|---|
| A | 1.25 / 2 / 4 / 6 | 0/30 | 0/30 |
| A | 10 | 17/30（17 覆盖，0 假安全） | 17/30（同） |
| B | 1.25 / 2 / 4 | 0/30 | 0/30 |
| B | 6 | 14/30（14 覆盖） | 14/30（同） |
| B | 10 | 29/30（29 覆盖） | 29/30（同） |
| C | 1.25 … 10 | 0/30 | 0/30 |

结论（可原样写进 Results）：**A 与 B 在每一个 `r_safe` 档位上的作答数、覆盖率、虚假安全数
完全相同；差异只在漂移预算（`w_mean` 1.23×）与裕度（1.34×）**。也就是说，在真实连续体
曲率拐点上，Scheme B 的更强前提**没有**转化为更强的有效认证能力，原因仍是根节点 `2δ_tot`
钳制。这是一个诚实的负结果，不要包装成"B 更好"。

### 3.3 裸壳标量化消融与 OE-LP 升级（`gauge_ablation` v1 vs v2）

数据源：`benchmarks/gauge_ablation.csv`（v1，90 行）与 `benchmarks/gauge_ablation_v2.csv`
（v2，90 行）；根因诊断：`benchmarks/diagnostics/_diag_gauge_miss.csv`（30 行）。

| regime | 版本 | 作答帧 | 漏真值 | 覆盖率 | 带宽 `(F_ub−F_lb)/F_true` | 力 LP 状态 |
|---|---|---|---|---|---|---|
| A | v1（点核 `G₀`） | 30/30 | **8/30 = 26.7%** | 0.733 | 1.27 | `CERTIFIED` ×30（含 1 个误报 `SEPARATED`） |
| A | **v2（OE-LP）** | 30/30 | **0/30** | **1.000** | **7.28** | `CERTIFIED` ×30 |
| B | v1 | 30/30 | 1/30 = 3.3% | 0.967 | 4.04 | `CERTIFIED` ×30 |
| B | **v2** | 30/30 | **0/30** | **1.000** | **23.84** | `CERTIFIED` ×30 |
| C | v1 | 12/30 | 2/12 | 0.833 | 0.95 | `INFEASIBLE` ×18、`CERTIFIED` ×12 |
| C | **v2** | **0/30** | 无区间可漏 | — | — | **`UNBOUNDED` ×30**（无任何力界） |

根因三问的确定答案（`_diag_gauge_miss.py`，工况 A 的 8 个漏检帧）：

| 问题 | 实测 |
|---|---|
| 上游节点区间 `[q_lb, q_ub]` 是否覆盖真读数？ | **30/30 平凡覆盖**（盒以真值为中心）——上游不是漏检来源 |
| 下游总力漏在哪一侧？ | **8/8 全部 `F_LB > F_true`**，无一例 `F_UB < F_true`（即"自信地排除了真值"） |
| 是否单一 `G₀` 未外含误差？ | **是**：同一 8 帧上 `p_true` 落在约束集外，`resid/δ` 中位 **6.71**（max 16.29），64 节点中中位 **32 个出界** |

机理：核误差与载荷成比例，而 `δ` 是**绝对**标量 ⇒ 在集中载荷处小 7–16×、在远场过大。
修复：把点模型换成**核谱包络**（`A = G−diag(ρ)|G|`、`B = G+diag(ρ)|G|`，
`ρ_k = max_p |r_k| / max(s_k, floor)`，`inflate = 1.5`），约束改为 `B p ≥ y−δ`、`A p ≤ y+δ`、
`p ≥ 0`；`A = B = G₀` 时精确退化为原盒 LP。标定域必须等于**部署族**
（`mod∈[0.6,1.4]`、曲率符号、ε、4 档幅值），域内 `r/s = 0.003–0.009`，测试集 `r/s = 0.16–1.33`。

**必须同时写出的代价与边界**：A/B 的带宽从 `1.27×` / `4.04×` 涨到 `7.28×` / `23.84×`，
弃权率 100%；工况 C 的标定半径饱和到 `α ≈ 3.000`，使 `A` **逐元全负**（`negA` 100%），
`max Σp` 失去上界 ⇒ 30/30 `UNBOUNDED`，**一个力界都没给出**（v1 在该工况是 18/30
`INFEASIBLE`）。硬上限 `inflate·ρ < 1` 是 `A` 保留正项的前提；实测 `inflate = 2` 在 A 上
30/30 `UNBOUNDED`。

### 3.4 Proposition 2 的 42 点闭环（Naive vs Prop 2）

数据源：`benchmarks/noniso_prop2_comparison.csv`（42 行）；**逐点完整矩阵见
[`docs/prop2_42point_matrix.md`](./prop2_42point_matrix.md)**（6 ε × 7 `K_max`，含 T0 标志网格、
T1/T2 逐点双臂、T3 逐 ε 汇总、T4 总计）。

| 指标 | Naive（固定 ε=0 的 δ） | **Prop 2（鲁棒预算 + 边加宽）** |
|---|---|---|
| 点数 | 42 | 42 |
| **虚假安全** | **11** | **0** |
| 覆盖 `F_true ∈ [F_LB,F_UB]` | 27/42 | **42/42** |
| 无区间（LP 无界/不可行） | 4 | 0 |
| `F_LB > 0` 点数 | 13 | **0** |
| `F_LB / F_true` 最大值 | **2832.8×** | — |
| `resid/δ` 中位 / 最大 | 0.8396 / 14.2944 | **0.0949 / 0.3933** |
| δ 放大（逐 ε） | 1×（基准） | 1.00–8.84 / 2.75–10.63 / 5.38–13.30 / 9.77–17.76 / 18.53–26.69 / 36.06–44.53 |

预算是 `δ_noniso = δ_tot + ε_stretch + |ζ|√K_max(1+2ε_stretch)`，边加宽为
`Δw_e = ε(1+2ε)‖Y‖_e h + ε(|ζ|√K_max(1+2ε))`（`codazzi.noniso_edge_budget`，只加宽）。
11 个假阳性的分布：ε=0.005 三个（1.3× / 2.6× / 6.9×）、ε=0.01 四个（最高 **2338.6×**）、
ε=0.02 四个（最高 **2832.8×**）；其中 `(ε,K)=(0.02,−20)` 还给出一个**误报 `SEPARATED`**
（`F_LB/F_true = 15.7`）。Prop 2 把这 11 个点全部转成 `MUST_ABSTAIN`。

### 3.5 复合电子皮肤：七方法同口径主表（`composite_results_summary.csv`，21 行）

测试集每 regime 30 帧；`coverage` = 覆盖帧/帧数（弃权帧计入分母，因此 GC 的 1.000
是"形式覆盖"，见 §4.1）；`false_safe` = 作答且未覆盖的比例；`ΔF/F_true` 为中位相对带宽。

| regime | method | 覆盖 | 虚假安全 | 弃权 | `ΔF/F_true` | `F_LB>0` | 作答数 | ms/frame |
|---|---|---|---|---|---|---|---|---|
| A | **GC-A** | 1.000 | NA | 1.000 | 2.732 | **30/30** | 0 | 31.49 |
| A | **GC-B** | 1.000 | NA | 1.000 | 2.732 | **30/30** | 0 | 30.79 |
| A | NLS | 0.467 | **0.533** | 0 | **0.044** | — | 30 | 3.04 |
| A | MLP-OOD | 0.800 | 0.200 | 0 | 1.608 | — | 30 | 0.19 |
| A | MLP-ID | 0.800 | 0.200 | 0 | 1.591 | — | 30 | 0.09 |
| A | MLP-CF95 | 0.800 | 0.200 | 0 | 1.583 | — | 30 | 0.07 |
| A | MLP-CF99 | 0.833 | 0.167 | 0 | 1.656 | — | 30 | 0.06 |
| B | **GC-A** | 1.000 | NA | 1.000 | **1.999** | **30/30** | 0 | 33.37 |
| B | **GC-B** | 1.000 | NA | 1.000 | **1.999** | **30/30** | 0 | 32.42 |
| B | NLS | 0.600 | 0.400 | 0 | 0.041 | — | 30 | 2.87 |
| B | MLP-OOD | 0.900 | 0.100 | 0 | 1.682 | — | 30 | 0.21 |
| B | MLP-ID | 0.833 | 0.167 | 0 | 1.579 | — | 30 | 0.10 |
| B | MLP-CF95 | 0.800 | 0.200 | 0 | 1.509 | — | 30 | 0.07 |
| B | MLP-CF99 | 0.867 | 0.133 | 0 | 1.764 | — | 30 | 0.06 |
| C | **GC-A** | 1.000 | NA | 1.000 | 6.364 | **0/30** | 0 | 28.27 |
| C | **GC-B** | 1.000 | NA | 1.000 | 6.364 | **0/30** | 0 | 28.30 |
| C | NLS | **0.133** | **0.867** | 0 | 0.177 | — | 30 | 1.83 |
| C | MLP-OOD | 0.867 | 0.133 | 0 | 1.248 | — | 30 | 0.20 |
| C | MLP-ID | 0.867 | 0.133 | 0 | 1.331 | — | 30 | 0.10 |
| C | MLP-CF95 | 0.933 | 0.067 | 0 | 1.794 | — | 30 | 0.08 |
| C | MLP-CF99 | 0.967 | 0.033 | 0 | 1.907 | — | 30 | 0.06 |

补充（`composite_raw_results.csv`，630 行 = 3 regime × 30 帧 × 7 方法）：

* GC 的 `F_ub/F_lb` 中位：**A 9.15**（max 19.5）、**B 6.05**（max 11.7）、C 无（`F_LB=0`）。
* GC 的 `n_certified` 恒为 64/64（全部节点出盒），`C_width` 中位 `6.24e−03`（A/B）、`2.21e−03`（C）。
* 裸壳（`results_summary.csv`）对照：GC 三 regime 的 `ΔF/F_true` 为 `14.29 / 9.24 / 3.61`、
  `ms/frame` `20.6 / 22.0 / 21.9`、`n_answered` 全 **0**、`F_LB>0` 全 **0**——
  这正是"复合构型才有非平凡认证"的对照证据。

**`r_safe` 放宽扫描下的有效作答数**（`r_safe` 只改判据，不改 LP；数据见 §3.2 表）：
A 在 `r_safe=10` 时答 **17/30**（17 全覆盖、0 假安全）；B 在 `r_safe=6` 时答 **14/30**、
`r_safe=10` 时答 **29/30**；C 在任何档位都是 **0/30**（因为 `F_LB ≡ 0`，判据无解）。

> 方法学提醒（写 Results 时务必写清）：`MLP-*` 的 `F_LB>0` 恒为真（其区间就是
> `F̂ ± zσ` 形式，必然为正），因此该列**只对 GC 有解释力**，不能横向比较。

---

## 4. 诚实的局限性与负结果清单（供撰写 Discussion & Limitations）

以下六条**必须逐条披露**，且建议在 Discussion 中按此顺序展开（从"最容易被误读"到"最根本"）。

### 4.1 裸壳工况下 `F_LB = 0` ⇒ "形式覆盖"不构成有效性证据

三组 regime 上 GC 的 `coverage` 都是 1.000，但 `n_answered = 0`、`F_LB ≡ 0`：
区间是 `[0, F_UB]`，**永远覆盖真值，也永远不提供信息**。这是几何事实——点压下的局部弯曲
增量接近秩一，小特征值被 `−ζb₀` 钉死且与载荷无关，于是包络在几乎所有节点含 0。
论文里若把 `coverage = 1.0` 直接当作"方法有效"，就是自我欺骗；正确写法是
"在裸壳上 GC 只能给出形式覆盖，非平凡认证在复合构型上才可能（§3.5），且在 A/B 上仍需
放宽 `r_safe` 到 10 才有 17/30 与 29/30 的作答"。

### 4.2 OE-LP 的带宽换覆盖权衡，以及 `inflate·ρ ≥ 1` 时的无界上限

漏检从 `8/30`（26.7%）降到 `0/30` 的代价是带宽 `1.27→7.28×`、`4.04→23.84×`、弃权 100%。
更硬的边界是：当标定半径饱和到 `inflate·ρ ≥ 1`，`A` 的元素全部变负，`max Σp` 失去上界，
LP 报 `UNBOUNDED`、**不给任何区间**（工况 C：30/30）。因此 OE-LP 的适用条件是
`α ≜ inflate·ρ < 1`，这是**可检验的前置条件**，不是调参技巧。另一个必须承认的事实：
包络本身只是"对误差的模型"，不是关于误差的定理——`validate_envelope` 只报告、不修复，
也不允许把负元素静默夹到 0（那会破坏外含性）。
（相关的标定教训：只在干净名义帧标定半径会让 `domain/clean` 达到 1.8e4–2.9e4 倍，
这就是 26.7% 漏检的源头。）

### 4.3 Prop 2 在非等距下"安全与有用不可兼得"

0/42 虚假安全、42/42 覆盖，但 `F_LB > 0` 也是 **0/42**、相对带宽中位 **162×**（最小 13.5×，最大 4.4e5×，后者来自 `F_true ≈ 1e-7` 的分母）、全部 `MUST_ABSTAIN`。
即：在非等距构型上，鲁棒预算买到的是"不再自信地犯错"，而不是"仍然能给出有用下界"。
写 Discussion 时应当明确：这不是预算公式没调好，而是**信息论层面的代价**——把非等距的
不可知量整体塞进 `δ`，等价于承认"该帧没有可用的力下界"。

### 4.4 均匀预应变（`Δg = const`）是 Codazzi 旋度的**绝对盲区**

均匀面内预应变使 `Δg ≡ const`，于是 `grad(Δg)` 的旋度**恒为零**：plaquette 环量恒在预算内，
Codazzi 图**永远**看不见这类非等距。`zeta`/`w_e` 机制对它完全无效，只能由 `δ_tot` 的
`+ε_stretch` 项承担。这条必须写进 Methods 的诚实警告里（源码 docstring 已明写），
否则审稿人会问"为什么旋度检测没抓到 ε 扫描里的失败"。
附带两个实现级警告：(i) `zeta` 是**物理法向偏移**，不是网格步长 `h`——用 `h` 会把耦合项
放大两个数量级；(ii) 边加宽只能加宽，任何负值都应被拒绝（`build_edge_graph` 会抛
`ValueError`）。

### 4.5 复合皮肤工况 C：`kernel_min = −0.465` 使 `F_LB > 0` 为 0/30

复合核在该工况含负元素（`kernel_min = −0.465`），破坏 `A ≥ 0` 这一有界性/单调性前提；
`δ/q_max = 1.107` 也说明模型间隙已与信号同量级（`plate_weight = 0.35` 压不住背板的
非等距非线性）。结果是 30/30 帧 `F_LB = 0`、带宽 6.36×、`C` 的 `λ₁/q_max = 0.981`。
含义很明确：**复合构型并非万能药，非等距 + 强模型失配仍然把非平凡认证挡在门外**。

### 4.6 本研究是纯计算力学与形式化认证工作，没有实体台架、没有外部实测数据

两套靶场都是**自研数值试件**（虽然力学建模到二阶几何、到膜—弯耦合、到应力刚化，
且刻意避免 inverse crime），但：
**（i）没有实体压阻/电容皮肤台架实验；（ii）没有接入任何公开实测触觉数据集。**
因此本文能声称的是"在自洽的非线性连续体模型上，证书是可靠的、且失败模式可审计"，
**不能**声称"在真实器件上达到某精度/某带宽"。这条必须写在 Limitations 的第一段。

### 4.7（附加）基线的负结果也必须如实报告

* **NLS + delta-method 在复合构型上反转为最差**：覆盖 `0.467 / 0.600 / 0.133`，
  虚假安全 `0.533 / 0.400 / 0.867`，带宽仅 `0.04×`（极度自信）。机理：复合核近列满秩，
  `G₀` 病态恶化，渐近区间完全失效。这是对经典基线的**负面证据**，不能省略。
* **MLP 名义覆盖不成立**：`MLP-CF95`（名义 95%）实测 `0.800 / 0.800 / 0.933`，
  `MLP-CF99` 为 `0.833 / 0.867 / 0.967`；裸壳上 `MLP-CF99` 在 A 只有 `0.933`。
  符合 split-conformal 在分布偏移下的已知失效，但项目内**未修复**，需照实写。

---

## 5. 论文主图（Figures 1–5）与原始 CSV 映射表

绘图脚本建议直接 `pandas.read_csv` 下列文件；所有筛选均可用 `regime` / `method` / `split`
列完成。**请勿重算任何指标**——表里已有 `coverage`、`false_safe`、`width_F` 等列。

| 图 | 主题 | 数据文件 | 关键列 | 筛选 | 呈现 |
|---|---|---|---|---|---|
| **Fig. 1** | 算法总览（示意图 + 三态状态机） | 无（手绘/draw.io）；数值注释取自 `docs/acceptance_run_2026-12-12.txt` | — | — | 四模块方块图；M1→M4 箭头；在 M3 处分叉出 `SINGLE_COMPONENT/AMBIGUOUS/INFEASIBLE`；在 M4 处分叉出 `SEPARATED/COLLISION/MUST_ABSTAIN`；旁注 `2δ_tot` 钳制与 `r_safe` |
| **Fig. 2** | 规模与成本分解 | `docs/acceptance_run_2026-12-12.txt`（§2 表）+ `benchmarks/composite_raw_results.csv` | `M`、`core`、`LP`、`BF(worst)`；复合用 `frame_ms`、`core_ms` | acceptance §2 全表；复合取 `method in {GC-A}` 的每帧均值 | 左：双对数 `core` vs `M`（斜率 1.89）与 `BF(worst)` vs `M`（斜率 4.04）；右：堆叠柱（M1 / M2–M3 / M4），突出 M=16 时 LP≈21×core |
| **Fig. 3** | 裸壳：标量化消融与 OE-LP 升级 | `benchmarks/gauge_ablation.csv` vs `benchmarks/gauge_ablation_v2.csv`；根因用 `benchmarks/diagnostics/_diag_gauge_miss.csv` | v1/v2：`F_covered`、`F_width_rel`、`force_status`、`F_true`、`F_lb`；诊断：`resid_over_delta`、`n_nodes_outside_box`、`miss_side` | 按 `regime` 分面；v1 只画 `F_covered` 非空的帧 | 上：每帧 `F_LB/F_true` 散点（v1 红=虚假安全、v2 蓝），水平线 1.0；下：带宽箱线图 v1 vs v2；右侧小图：`resid/δ` vs 出界节点数（证明漏检机理） |
| **Fig. 4** | Prop 2：42 点闭环 | `benchmarks/noniso_prop2_comparison.csv` | `eps_stretch`、`K_max`、`F_true`、`naive_F_LB`、`naive_F_UB`、`naive_false_safe`、`prop2_F_LB`、`prop2_F_UB`、`prop2_delta` | 全部 42 点 | 左：`F_LB/F_true`（naive，热力图 6×7，>1 用红，标出 2832.8× 与 2338.6×）；右：同一 6×7 网格上 prop2 的 `resid/δ`（全部 <0.4）；叠加向量：11 个 FS 点 → 全转 ABSTAIN |
| **Fig. 5** | 复合电子皮肤：七方法 × 三工况主表 | `benchmarks/composite_results_summary.csv`（+ `composite_raw_results.csv` 画逐帧散点） | 汇总：`coverage`、`false_safe`、`abstain_rate`、`width_F`；逐帧：`F_lb`、`F_ub`、`F_true`、`F_lb_positive`、`lambda1_over_delta` | `regime ∈ {A,B,C}`；方法 7 个 | 上：分组柱（覆盖 / 虚假安全）；中：`ΔF/F_true` 对数箱线（GC 的带宽劣势一目了然）；下：`F_LB` vs `F_UB` 的逐帧误差棒（log 轴）按 `F_true` 排序，标出 `F_LB=0` 的帧 |

> 附加图（可选，审稿人常要）：**Fig. A1** `A vs B` 的 900 行扫描（
> `benchmarks/diagnostics/_diag_composite_ab.csv`）：`w_mean` 与 `min_margin` 的 A/B 比值
> （1.23× / 1.34×）画成双轴柱，右侧叠加 `answered` 数随 `r_safe` 的折线（A、B 两条**重合**）。
> 这张图用一个画面说清"预算更紧 ≠ 接受率更高"。
> 也可以把 `noniso_phase_sweep.csv` 画成 `CERTIFIED/INFEASIBLE` 的相位图作为附录。

---

## 6. 代码仓库索引、复现命令与 SHA-256 校验

### 6.1 源码索引（按论文小节归类）

**求解器（`gcglobal/`，12 个模块，3700 行）**

| 文件 | 行数 | 论文中的角色 |
|---|---|---|
| `gcglobal/exact.py` | 211 | 精确有理数：外向舍入、`sqrt_bounds`、`eigen_bounds`、`characteristic_poly`、`merged_branch_gate`、`brackets_overlap`（Lemma 1.1） |
| `gcglobal/intervals.py` | 161 | 区间集合代数、`intersect_families`（M3 的求交算子） |
| `gcglobal/tensors.py` | 342 | **M1**：`eigvalsh` 前端、`Q_tot`、门禁报告、封装→投影纪律 |
| `gcglobal/codazzi.py` | 455 | **M2 前段**：分量级漂移、`w_e`（A/B 两模板）、`calibrate`、`noniso_edge_budget` |
| `gcglobal/dcs.py` | 259 | **M2 后段**：SPFA/BF 全对最短路、相对势包络、负权环记录 |
| `gcglobal/globalc.py` | 248 | **M3**：`project_to_constant`（逐族求交）、三态、`back_substitute` |
| `gcglobal/downstream.py` | 391 | **M4**：盒 LP / **OE-LP**、Charnes–Cooper 质心、三值过载判据、`validate_envelope` |
| `gcglobal/solver.py` | 503 | 编排、降级策略、状态机、计时标记（`timings_ms`）、SEPARATED→ABSTAIN 降级 |
| `gcglobal/synthetic.py` | 414 | 合成真值场景（37° 斜向、常数柱面、Codazzi-null 缺陷注入） |
| `gcglobal/verify.py` | 167 | **独立**有理审计（`Fraction` 复算，不复用求解路径） |
| `gcglobal/acceptance.py` | 456 | 5 个验收场景的实现（供 `run_acceptance.py` 调用） |
| `gcglobal/__init__.py` | 93 | 公共 API + `__version__ = "1.1.0"` |

行数均为 `wc -l` 实测（合计 3700），与 §6.3 的 SHA-256 一一对应。

**基准（`benchmarks/`）**

| 文件 | 行数 | 作用 |
|---|---|---|
| `benchmarks/shell_fem.py` | 612 | **靶场 1**：Q1 + BFS C1 非线性壳，Newton–Raphson，精确平行曲面 GL 应变 |
| `benchmarks/fem_generator.py` | 686 | regime A/B/C 定义、共享标定、采样（`generate_samples`）、相位扫描（`gcglobal_phase_sweep`） |
| `benchmarks/run_benchmarks.py` | 566 | 七方法同口径主协议（`_run_gc/_run_nls/_run_mlp/_score/summarize`） |
| `benchmarks/gauge_ablation.py` | 439 | v1 点核消融 与 `--v2` OE-LP 升级（`calibrate_envelope`、`domain_fields`） |
| `benchmarks/run_prop2_sweep.py` | 287 | Prop 2 的 42 点双臂对照（`prop2_budget`、`noniso_edge_budget` 接线） |
| `benchmarks/composite_skin_fem.py` | 314 | **靶场 2**：背板 + 软层复合观测算子（双随机核、`c_iso/c_dev`、应力刚化） |
| `benchmarks/composite_generator.py` | 366 | 复合标定（`domain_gap`、族常数 `composite_spec`）与同协议采样 |
| `benchmarks/run_composite.py` | 172 | 复合主表（写 `composite_*_results*.csv`） |
| `benchmarks/diagnostics/_diag_gauge_miss.py` | 130 | 26.7% 漏检根因诊断（写 `_diag_gauge_miss.csv`） |
| `benchmarks/diagnostics/_diag_composite_ab.py` | 140 | A/B 的 900 行 `r_safe` 扫描（写 `_diag_composite_ab.csv`） |
| `benchmarks/diagnostics/_make_prop2_matrix.py` | 200 | 只读生成 `docs/prop2_42point_matrix.md` |

**验收与测试**

| 文件 | 作用 |
|---|---|
| `run_acceptance.py`（218 行） | 5 场景一键验收，exit code 0 = 全过 |
| `tests/`（9 个文件，**89 个测试**） | `test_exact`(17)、`test_downstream`(14)、`test_composite_skin`(14)、`test_solver`(12)、`test_globalc`(8)、`test_intervals`(8)、`test_dcs`(6)、`test_acceptance`(5)、`test_benchmarks`(5) |
| `demo.py` | 最小可运行示例（不是论文产物） |

### 6.2 一键复现命令

```bash
# 0) 环境（capture 记录的版本）
#    Python 3.13.14 / numpy 2.5.4 / scipy 1.18.1（HiGHS 由 scipy.optimize.linprog 提供）
python -c "import numpy, scipy, sys; print(sys.version, numpy.__version__, scipy.__version__)"

# 1) 核心库测试（期望：89 passed）
python -m pytest tests -q

# 2) 五场景验收（期望：VERDICT: 5/5 scenarios passed，exit 0）
python run_acceptance.py            # 完整（含 M=16）
python run_acceptance.py --quick    # 跳过 M=16

# 3) 复现各表（会重写对应 CSV！论文数据已冻结，请勿在交接仓库上直接跑）
python -m benchmarks.run_benchmarks      # -> raw_results.csv / results_summary.csv
python -m benchmarks.gauge_ablation      # -> gauge_ablation.csv            (v1)
python -m benchmarks.gauge_ablation --v2 # -> gauge_ablation_v2.csv         (OE-LP)
python -m benchmarks.run_composite       # -> composite_*_results*.csv
python -m benchmarks.run_prop2_sweep     # -> noniso_prop2_comparison.csv
python benchmarks/diagnostics/_make_prop2_matrix.py  # -> docs/prop2_42point_matrix.md（只读源）

# 4) 校验冻结产物未被改动（44 个文件，期望全部 OK）
sha256sum -c docs/SHA256SUMS.txt
```

> **注意**：第 3 步会**覆盖** CSV。交接仓库中的 CSV 已冻结并登记校验和，
> 论文投稿/审稿期请只读使用；若必须重算，请先复制整仓到独立目录。

### 6.3 SHA-256 校验清单（本文件生成时刻）

**冻结 CSV 产物（10 个）**

| 文件 | 字节 | SHA-256 |
|---|---|---|
| `benchmarks/raw_results.csv` | 254657 | `2e59cb8d783942c81d27dd40d24ca20c95080838ee2f4c33a62048bacd7ec247` |
| `benchmarks/results_summary.csv` | 3224 | `3cd33223b4bf006b24171028c1f895abeb8c97a9786e681f3a3b7a9c639d3df3` |
| `benchmarks/noniso_phase_sweep.csv` | 8953 | `b7be3707d1b2666eb4120fbf79dec6cdc2b6c3c660415004b6e9a895757b1ee4` |
| `benchmarks/gauge_ablation.csv` | 15051 | `c1e4b0dfe0cd5bfa6a13609e2bfffca34c3c58d545542b039ecbb62b3924e53c` |
| `benchmarks/gauge_ablation_v2.csv` | 23850 | `8b32a8f9ba9db5ac33aaac089d9fbe1554ca77484f5b5edce612992fe3f28182` |
| `benchmarks/noniso_prop2_comparison.csv` | 21649 | `f57a127fb9132ce6ff8180809a10309df71fc002ce183a42aaa00402fb163678` |
| `benchmarks/composite_raw_results.csv` | 311306 | `b495e8a93cef305d5ce7d73a4e0218faca352a90e8360a46afbb540d7542a0b9` |
| `benchmarks/composite_results_summary.csv` | 3317 | `8d41d8f90f036641c3189fb18bb7eff56d48891b2c10d7ce35f2688c5ed22a14` |
| `benchmarks/diagnostics/_diag_gauge_miss.csv` | 6195 | `90d954ab09598ee17d3d19f93c54caa82acaf3848e09b7a2da096383debd725a` |
| `benchmarks/diagnostics/_diag_composite_ab.csv` | 176182 | `c96a4f6550d30830abcef07279d3413625de96a6dd2e1b1dd82d8c5661654df3` |

**求解器源码（`gcglobal/`，12 个）**

| 文件 | SHA-256 |
|---|---|
| `gcglobal/__init__.py` | `e147a6142556787951d8b56451d3a2451df394633f136dca03c138def6a7c8ac` |
| `gcglobal/exact.py` | `7aba2c161f9fd3a67d5f87e6498f6286a09cbb9eeddc86d8c8f85e9e1cf0ad76` |
| `gcglobal/intervals.py` | `5909e212fbc4bf7f5b385014bdc6b2ce1e8c628db5972fc2d18173d901463724` |
| `gcglobal/tensors.py` | `c5d80f5efcb3f660bbca4684fb5dc42be5bf67930dbfcc7fa013aef9f4111177` |
| `gcglobal/codazzi.py` | `06550b3e62bf3e8c2bdbb2d48c9fc8b6f748431b9171027334e332aa3c04c041` |
| `gcglobal/dcs.py` | `98583a0c7f28c1a049aef8b85237d935b3f362a7232c10d805adbcc9464af71a` |
| `gcglobal/globalc.py` | `49c6f3df8eb2ee41b37aeb048c952d2c400311861ad25e98b700bb1bf9569630` |
| `gcglobal/downstream.py` | `42586a222db4b0b0960ff956beeb449bf60932789e711d08c660c55b838b6997` |
| `gcglobal/solver.py` | `1ee3fac4af8c0540da424b6f1bc4f1c30b19cfceb7996836e5d17e2ee021b44b` |
| `gcglobal/synthetic.py` | `f34778d6b96af98affc81297f10113b093d4a1a76c489f57bd51a5e3710e7df2` |
| `gcglobal/verify.py` | `33d2c32b817f346c8db80164fa0eb6c5758563cce51296a4c2d1000594f0c182` |
| `gcglobal/acceptance.py` | `f942935ff7a6e2b75025b4b96cb791c09413e9877799e2132f266a5b28a280f4` |

**基准与验收脚本（9 个）**

| 文件 | SHA-256 |
|---|---|
| `benchmarks/shell_fem.py` | `5a80e28915b8a2c4a8a50618f7dbbbab07f49015a4e50bb891daca4733b21432` |
| `benchmarks/fem_generator.py` | `fb020a20e9400ce9cc28a5ee6a794e8e9314e88a1645d038d8512b1b4f1d43bc` |
| `benchmarks/run_benchmarks.py` | `b00cad4bd704875f8c7f9a0a15644a8bc5524e313f0e4ca744829a25905682c0` |
| `benchmarks/gauge_ablation.py` | `ecc8b4df616eb4c98efeebd7603ce7710cc00926bafea3fc3b42d6da6c0f3a8b` |
| `benchmarks/run_prop2_sweep.py` | `7de5bfc49fbeaa93d6729b3e7e175a92732a74a28da090538cef14d616f81360` |
| `benchmarks/composite_skin_fem.py` | `19d9c674babefdbb6270af706767a4151bf493a1da26ec5a695473ab069fdf89` |
| `benchmarks/composite_generator.py` | `bdd8b7e05e33f52e437f0a2164749378478524f9d9dbb5aa63367b918c6dbfdf` |
| `benchmarks/run_composite.py` | `86d661c829e95b88f75d0a5cc9fbf6b336137eedcff8897bffe1a80ba6a8716d` |
| `run_acceptance.py` | `7394be20ed98d818b7d734f5288332cd002c5d46db1c27c8a80616ff280f9763` |

**测试（9 个，合计 89 用例）**

| 文件 | SHA-256 |
|---|---|
| `tests/test_exact.py` | `19e5dcd4581638406e80f5e4d03f4e6cf689bd5621af77788f88d52be21a8771` |
| `tests/test_downstream.py` | `c9d5f59549d457c43d310dfa900e9f4feea098be31bfe36d885f94b78b2543dd` |
| `tests/test_composite_skin.py` | `20e82d347005ba0e1fb77774c81c2b4ed15860c82ff2c30c90264169d408a879` |
| `tests/test_solver.py` | `1d7afe3a96ac13e884eb789e335318598603d7d09bc212a18d438e9282e46402` |
| `tests/test_globalc.py` | `708c1e83bcac8c832e67e71b18abd99814e71edc2aaf5f4483d9a298e99e9a7d` |
| `tests/test_intervals.py` | `0f161b9e812f7fe8aac2aa7d6e7162694a4d4d3a6547a138b45a773848d52d65` |
| `tests/test_dcs.py` | `b449964bf50077ca334060f0cd1018fc384c9e32c90a23a6066e75194ae09907` |
| `tests/test_acceptance.py` | `ff1250e6521e4600b16215b1ab6377d71847ad20186d1cb4357920654d1e2f4a` |
| `tests/test_benchmarks.py` | `01c5ba9d19252d5092c8be71e19799b756afe824b8ce82941e69c710ab973c60` |

**范围说明**：`docs/SHA256SUMS.txt` 收录的 44 个文件是**不可变输入**（10 个冻结 CSV、
12 个求解器模块、9 个基准脚本、9 个测试文件、2 份验收 capture、`run_acceptance.py`、`demo.py`）。
本交接书与 `docs/prop2_42point_matrix.md` 是**交付产物**，按设计不入清单（它们会被后续修订），
其正确性应以"重新运行 `_make_prop2_matrix.py` 后与本文件逐字比对"来保证。

**复现记录（2 个）**

| 文件 | SHA-256 |
|---|---|
| `docs/acceptance_run_2026-12-12.txt` | `e71ff48f5ce59183c43b9f10ac4802acf1e69fb15790e1e6d9bec6940c9f1df4` |
| `docs/pytest_run_2026-12-12.txt` | `33eb092f6d15a39264bdf8ca16fe546dd5b935060fd8bee23cd4c78522c0813c` |

（`benchmarks/__init__.py` 为空文件，其 SHA-256 为标准空串摘要
`e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855`，无需登记。）

---

## 7. 附：符号对照与撰写检查清单

### 7.1 术语对照（中文 → 论文英文用词）

| 本文档 | 建议英文 |
|---|---|
| 核谱夹逼外包络 LP | kernel-spectrum enclosure LP (OE-LP) / outer-envelope LP |
| 分量级 Codazzi 漂移 | component-level Codazzi drift |
| 相对势包络 | relative-potential envelope |
| 证伪 / 弃权 | falsified / abstain |
| 虚假安全 | false-safe (answered interval missing the truth) |
| 形式覆盖 | vacuous / formal coverage |
| 应力刚化 | stress stiffening |
| 载荷扩散（双随机）核 | doubly stochastic load-spreading kernel |
| 漂移预算 | drift budget (`w_e`) |
| 过载判据（三值） | three-valued overload verdict (`SEPARATED` / `COLLISION` / `MUST_ABSTAIN`) |
| 逆犯罪 | inverse crime |

### 7.2 投稿前自查（逐条打勾）

1. Method 节是否明确：`C` 是**唯一**未知量，分支选择是**结果**而非输入？
2. 是否写出了"封装先于投影"的纪律，并给出 `λ_1<0` 的反例动机？
3. 合并双分支是否写成 `∧`（`P(L)≥0 ∧ P(R)≥0 ∧ L≤tr/2≤R`），而非 `∨`？
4. 复杂度是否拆成 `core / LP / BF(worst)` 三条曲线，并注明 wall-clock 波动区间？
5. 是否写明 M=4 的 `AMBIGUOUS_BRANCHES` 是正确行为？
6. 两套靶场是否都强调"不 import `gcglobal`"与"共享离线干净标定池、无测试标签"？
7. `δ_tot` 是否写出"在声明工作域上标定"，并给出 `domain/clean` 量级（1.8e4–2.9e4×）？
8. §4 六条局限是否**一条不漏**地出现在 Discussion？
9. 基线负结果（NLS 反转、MLP 名义覆盖失效）是否照实报告？
10. 是否声明"无实体台架、无外部实测数据集"？
11. 每张主图是否只引用 §5 的 CSV 列，未重算指标？
12. 附录是否引用 `docs/prop2_42point_matrix.md` 的 T0–T4？
13. 是否附上 §6.3 校验和与两次复现记录，供审稿期追溯？

---

*本交接书基于仓库现状只读整理；如论文写作中发现任何数字与本文件不符，请以冻结 CSV 为准，
并回填本文件。*

---

## 8. V2.0 增补（形式化证书闭合、Joint LP 诊断、安全判据重构）

> 本节为 V2.0 升级后的增补，**所有旧冻结 CSV 逐字节不变**；新增数据见
> `benchmarks/joint_lp_diagnostic.csv`、`benchmarks/joint_lp_diagnostic_summary.csv`、
> `benchmarks/safety_threshold_curve.csv`，代码见 `gcglobal/downstream.py`（有理对偶证书）、
> `gcglobal/jointlp.py`（联合外包络 LP）。测试数 89 → **103 passed**。

### 8.1 端到端有理对偶证书

- `rational_dual_bound(A_ub, b_ub, c, sense, y, lb, ub, A_eq, b_eq, y_eq)` 把 HiGHS 的
  `-marginals` 精确转成 `Fraction`：负分量截断（`n_clipped`），在精确有理数域检验
  `c_eff + λ·Aᵀy ≥ 0` 并取可行 λ 区间内最接近 1 的缩放（`scaling`）；对零代价变量的舍入负 reduced
  cost 使用逐变量上界恒等式 `min_{lb≤z≤ub} gᵀz = Σ_j min(g_j lb_j, g_j ub_j)`（`fallback_ub=True`）。
  返回的 `DualCertificate.bound` 是精确 `Fraction` 弱对偶界，对外暴露的 `f_lb/f_ub` 为 `nextafter`
  外向取整（`bound_out`），`gap`/`rel_gap` 为浮点 LP 最优值与严格证书的差。
- 力 LP 的两个界与 Charnes–Cooper 质心 LP 的四个界**全部**带证书；`DownstreamResult.rational_ok`
  只在 6 个证书全部 `ok` 时为 True。
- 实测 duality gap（复合皮肤 60 帧）：分层力 LP `rel_gap` 中位 7.9e-5（max 3.6e-3）；联合 LP
  中位 7.2e-3（max 3.4e-2，来自 64 个零代价 q 变量的上界修正项）；质心 4 个证书 ≤1e-15。
- 单元测试 `tests/test_downstream.py`：6 个随机可行 OE-LP 实例上逐例精确验证
  `F_LB^cert ≤ F_true ≤ F_UB^cert`（`Fraction` 比较，非浮点容差）；两个手算小 LP 上证书等于闭式最优值
  （1 与 3）；`fallback_ub`、`n_clipped`、质心 4 证书均有用例。

### 8.2 Joint LP 带宽诊断（复合皮肤 A/B，30 test 帧，M=8）

`benchmarks/joint_lp_diagnostic.py` 在同一标定、同一 30 帧上比较四方案（`F_UB/F_LB` 中位，
括号内为认证帧覆盖率）：

| regime | Layered OE-LP | Joint LP | +1 Anchor | Bilayer Differential |
|---|---|---|---|---|
| A | 9.14 (30/30) | 9.28 (30/30) | 7.53 (24/30=80 %) | 6.68 (30/30) |
| B | 6.03 (30/30) | 6.07 (30/30) | 5.16 (25/30=83 %) | 4.85 (30/30) |

要点（可直接写入 Discussion）：
1. **Joint LP 与 Layered 的 LP 最优值在 1e-13 内逐帧相同**；联合 LP 的图差分约束完全非激活
   （`w_e ≈ 4.04 δ_tot`，包络宽度中位 0.31–0.35 ≈ `28×2δ_tot`），模块 3 的 `C` 区间
   `[0, ~6.8e-3]` 不收紧任何节点括号（`q_backsub ≡ q_sets`）。因此 6–9 倍带宽**不是分层盒式包络
   丢失相关性**，而是单层静态观测在 `δ_tot/q_max = 0.356 (A) / 0.266 (B)` 下的信息论极限。
   Joint LP 的认证比略高（9.28 vs 9.14）纯粹来自其零代价 q 块的有理证书间隙（`rel_gap` 中位 0.7 %）。
2. **+1 Anchor**：按字面在无载角点施加 `q(u_ref)=0` 在 **60/60 帧全部 INFEASIBLE**
   （标定核严格正：`min G0 = 0.046`，任意 `p>0` 都会在角点产生正幅值，与其它节点的正下界冲突）。
   改用同角点的实测幅值做单点精确锚（误差 < 0.83 δ_tot，B 中位 < 0.19 δ_tot）在 49/60 帧可行
   （11 帧角点读数被整流为 0 而不可行）、认证帧覆盖 100 %，比值中位由 9.14→7.53 (A)、6.03→5.16 (B)。
   常数柱面（C 空间）消歧效果：在根节点锚 `C=0` 使 C 区间宽度由 6.2e-3 降到 1.6e-13，
   但节点括号平均只收缩 **1.6 %**（53/60 帧可行，其余 7 帧 C 集不含 0）——即常数模态不是瓶颈。
3. **Bilayer Differential**：取 `ζ_± = ±t/2` 两面的对称均值以消去线性曲率项 `−ζ b`，均值通道
   自标定核与半径 `δ_b`（`δ_b/δ = 1.0025 (A) / 1.071 (B)`）。主模型间隙仍是软层曲率调制
   （对 ζ 偶对称）、不能被对称化消除，故带宽仅小幅改善（9.14→6.68 (A)、6.03→4.85 (B)）；
   该方案需要两只传感层，属于信息预算更高的上界参考。
4. 单帧认证耗时（不含数据生成；中位，A/B 合并）：Layered ~98 ms（其中模块 4 约 90 ms）、
   Joint ~106 ms（LP 13 ms + 证书 89 ms）、Anchor ~100 ms、Bilayer ~31 ms（仅幅值 + OE-LP，
   无图/无精确门）。每帧 6 个有理证书的耗时约 80–90 ms（占总时长主要部分）。

### 8.3 物理安全阈值（`certify_safety_threshold`）

- 原 `F_UB/F_LB ≤ r_safe`（`SEPARATED/COLLISION/MUST_ABSTAIN`）改称**分离带判据**；物理判定为
  `F_UB ≤ F_safe → CERTIFIED_SAFE`、`F_LB > F_safe → CERTIFIED_UNSAFE`、其余 `ABSTAIN`。
- 状态重命名：单连通带噪分支标签 `UNIQUE` → `SINGLE_COMPONENT`（代码、检查键、测试全量同步；
  全仓无 `UNIQUE` 残留）。
- 扫描结果（`benchmarks/safety_threshold_curve.csv`，A/B 各 30 test 帧，
  `F_safe/F_true ∈ {0.5,0.8,1.0,1.5,2.0,3.0,5.0,10.0}`）：
  - `F_safe/F_true ≤ 1.5`：接受率 0（`≤0.8` 时检出率 0–0.067，`1.0/1.5` 时全弃权）；
  - `≥ 2.0`：接受率随阈值上升（A: 0.067/0.467/0.900/1.000；B: 0.133/0.800/0.967/1.000），
    `ABSTAIN` 相应下降；
  - **凡有接受时真实虚假安全率均严格为 0.000**；0 接受时按要求记 `N/A`（不记 0）；
  - 所有 60 帧的认证带均覆盖 `F_true`（`n_covered = 30/30`）。

> 写作提示：三值物理安全判定与 `r_safe` 分离带必须分开陈述；不要把"窄带"当作"安全"。

## 9. 独立 3D 实体超弹性双层 FEM 验证（阶段 3 收官）

> 本节为面向 CMAME/JMPS 的**独立物理验证**：彻底弃用浅壳假设，改用自建 27 节点 Q2 六面体
> 三维实体有限元（`benchmarks/fem3d/solid_fem_q2.py`，总拉格朗日可压缩 Neo-Hookean，
> 稀疏牛顿 + 回溯线搜索），与 `gcglobal` 内部方程完全隔离。环境无 dolfinx/skfem/calculix，
> 故采用纯 scipy 稀疏实现。所有旧冻结 CSV 逐字节不变；新增数据见 `benchmarks/fem3d/*.csv`。
> 测试数 103 → **110 passed**。

### 9.1 模型与观测协议

- **双层实体**：底层高模量近不可拉伸弹性背板（`t_b=0.04`, `E_b=100`, `ν_b=0.30`, 2 层 Q2），
  表层低模量 Neo-Hookean 软层（`t_s=0.10`, `E_s=1`, `ν_s=0.35`, 3 层 Q2），真实三维泊松效应
  与厚度剪切。底面固定 + 大挠度背景弯曲位移边界，顶面 8×8 高斯压头法向压强载荷。
- **观测**：从表层 Gauss 点直接提取 3D Green–Lagrange 应变张量面内 2×2 分量
  `Y=(E11,E12,E22)`，在固定 8×8 传感器网格上读出（加载增量，扣除预弯参考态）。
- **三工况**：A 变曲率弯曲、B 波浪变号曲面、C 柱面/非等距拉伸；每工况 **100 测试帧**
  （80 随机 + 20 对抗，对抗含极端姿态、过载、双/三压头）+ **40 离线标定帧**，严格隔离。
  标定得到 `G0`（NNLS 拟合的可加核）、`δ_tot`、`c2/c3`、双层差分通道 `Gb/δ_b`。
- **标定半径**：`δ_tot = 1.5·max|q_FEM − G0·p| + 3σ`，`σ=0.3%·q_target`，在 12 个
  **近名义曲率帧**（`b mod∈[0.95,1.05]`）上标定；三工况 `δ/q_max = 0.66 / 0.35 / 0.60`。

### 9.2 网格收敛与反力守恒（`mesh_convergence.csv`，15 行 = 3 工况 × 5 网格）

同一物理帧在 nx=8/12/16/20/24 五套嵌套 Q2 网格上求解，相对参考网格 nx=24 的误差：

| 工况 | finer(20) 主应变峰值误差 | finer(20) 全场 L2 应变 | 支座反力 `R_z` 相对误差 | 反力守恒 `\|R+F\|/\|F\|` |
|---|---|---|---|---|
| A | 0.52 % | 1.37 % | 5.2e-15 | 1.1e-12 |
| B | 0.74 % | 1.62 % | 4.5e-15 | 3.0e-13 |
| C | 0.55 % | 1.36 % | 6.3e-15 | 5.6e-13 |

- **收敛判据**：观测主应变峰值（所有反演方法实际读取的标量）误差全 < 1 %，支座反力相对
  误差 < 1e-12，反力守恒 < 1e-12。收敛阶约 2（Q2 理论阶）。
- **诚实局限**：全场张量 L2 误差在 B 工况为 1.62 %，主导来源是 8×8 传感器最外圈角点的
  边界层（角点约 3–5 %，内点 ≤1 %）；这是真实离散效应，不掩盖。粗网格（8/12/16）的
  峰值误差 1.6–5.4 %，`converged_lt_1pct` 列如实标 False，仅渐近带（20/24）标 True。

### 9.3 七方法公平几何消融（`fem3d_ablation_summary.csv`，21 行 = 3 工况 × 7 方法）

同一测试帧、同一标定、同一真值；`F_safe = F_nominal`（标称载荷），覆盖率 95 % CI 为 Wilson：

| 工况 | 方法 | 覆盖率 [95%CI] | F_UB/F_LB 中位 | 虚假安全率 | 接受率 | 中位耗时 |
|---|---|---|---|---|---|---|
| A | No-Geom Robust LP | 1.00 [0.96,1.00] | 12.4 | 0 | 0 | 20.6 ms |
| A | Gauss-Only | 1.00 [0.96,1.00] | 26.3 | 0 | 0 | 25.9 ms |
| A | GC-Global | 1.00 [0.96,1.00] | 26.3 | 0 | 0 | 68.0 ms |
| A | GC-Global + Anchor | 1.00 [0.96,1.00] | 24.2 | 0 | 0 | 172 ms |
| A | Bilayer Differential | 1.00 [0.96,1.00] | 12.7 | 0 | 0 | 20.4 ms |
| A | NLS | 0.69 [0.59,0.77] | 1.31 | 0.033 | 0.30 | 3.0 ms |
| A | MLP-Conformal | 0.75 [0.66,0.82] | 7.23 | 0 | 0 | 0.19 ms |
| B | No-Geom Robust LP | 0.99 [0.94,1.00] | 5.18 | 0 | 0 | 20.4 ms |
| B | Gauss-Only | 1.00 [0.96,1.00] | 47.1 | 0 | 0 | 24.9 ms |
| B | GC-Global | 1.00 [0.96,1.00] | 47.1 | 0 | 0 | 65.0 ms |
| B | GC-Global + Anchor | 0.86 [0.78,0.92] | 27.4 | **0.182** | 0.33 | 155 ms |
| B | Bilayer Differential | 0.99 [0.94,1.00] | 5.24 | 0 | 0 | 20.1 ms |
| B | NLS | 0.83 [0.74,0.89] | 1.49 | 0.068 | 0.59 | 2.5 ms |
| B | MLP-Conformal | 0.87 [0.79,0.92] | 13.9 | 1.0 (n=1) | 0.01 | 0.17 ms |
| C | No-Geom Robust LP | 1.00 [0.96,1.00] | 14.3 | 0 | 0 | 20.4 ms |
| C | Gauss-Only | 1.00 [0.96,1.00] | 90.2 | 0 | 0 | 25.3 ms |
| C | GC-Global | 1.00 [0.96,1.00] | 90.2 | 0 | 0 | 64.2 ms |
| C | GC-Global + Anchor | 1.00 [0.96,1.00] | 54.6 | 0 | 0 | 161 ms |
| C | Bilayer Differential | 1.00 [0.96,1.00] | 14.4 | 0 | 0 | 20.2 ms |
| C | NLS | 0.40 [0.31,0.50] | 1.21 | 0.194 | 0.36 | 3.1 ms |
| C | MLP-Conformal | 0.88 [0.80,0.93] | 7.71 | 0 | 0 | 0.18 ms |

### 9.4 诚实结论与口径审计（写 Discussion 时务必保留）

1. **`GC-Global` 与 `Gauss-Only` 数值逐帧相同，不是缺陷**。三工况全部 `CERTIFIED`、
   `SINGLE_COMPONENT`、64/64 节点认证、0 松弛边、0 弃权：预弯实体在名义切线处的
   Codazzi 图约束非激活（`C` 区间不收紧任何节点括号），故模块 1 谱集经 OE-LP 即为
   全管线结果。这与 §8.2 复合皮肤基准的"图约束非激活"结论一致——**带宽是单层静态观测的
   信息论极限，不是分层盒式包络丢弃相关性**。
2. **`No-Geom` 比 `GC-Global` 窄的根因是口径差异，不是几何强度**。`δ_tot` 是在标量主应变
   峰值层面标定的；`No-Geom` 把它施加到标量 `q`（`q±δ`，截断 0），而 `Gauss-Only/GC-Global`
   把同一数值施加到张量分量 `Y11/Y12/Y22` 再经 2×2 谱传播（`TensorField.q_sets`），后者在
   更多节点把下界推到 0（例如 A 工况 64/64 vs 54/64），使 `F_LB` 趋零、比值放大，而
   `F_UB` 两者完全一致。因此两组 `F_UB/F_LB` **不可直接横向比较**；公平指标是覆盖率与
   虚假安全率（两者均 100 % / 0）。此项已在 `benchmarks/fem3d/ablation.py` 模块 docstring
   明确标注。
3. **`δ_tot` 未覆盖全部大曲率干扰**。标定在近名义曲率（`b mod 0.95–1.05`）上完成；测试域
   含 `mod 0.6–1.4` 与对抗过载。实测 `模型残差/δ`：A 中位 0.44/max 0.78（全在 δ 内），
   B 中位 0.53/max **3.98**、16 % 帧超 δ，C 中位 0.54/max 1.31、3 % 帧超 δ。这是六方法
   **共享的标定局限**（B 工况 No-Geom 覆盖率 0.99 即由此而来），不是某一方法的实现错误。
   若要消除，需在标定池加入大曲率极值帧并重标 `δ`——留作后续工作。
4. **B 工况远场锚点误设**：`GC-Global + Anchor` 取观测幅值最小的角点作"无载锚"并钉在其
   实测值。在波浪变号曲面上，角点本身承受非零曲率应变，锚值不再可信：覆盖率由 1.00 降到
   0.86、虚假安全率 **0.182**（接受 33 帧中 6 帧真值超过 `F_safe` 却被判安全）。对照 §8.2
   复合皮肤基准（锚点降低带宽且零虚假安全），说明**远场锚点方法对曲面符号变化不鲁棒**，
   是负结果，须如实写入 Limitations。
5. **NLS 区间最窄但不安全**：`F_UB/F_LB` 中位 1.21–1.49，但覆盖率仅 0.40–0.83 且三工况
   均出现虚假安全（0.033–0.194）；`MLP-Conformal` 覆盖 0.75–0.88、B 工况唯一接受帧即
   虚假安全。区间法（前 5 种）以"全弃权换零虚假安全"——在 `F_safe=F_nominal` 时接受率全 0，
   这是保守性而非失效。

### 9.5 物理安全阈值扫描（`fem3d_safety_curve.csv`）

`F_safe/F_true ∈ {0.5,0.8,1.0,1.5,2.0,3.0,5.0,10.0}`，每 regime×方法 8 点：

| 阈值 | 区间法（前 5 种） | NLS / MLP-Conformal |
|---|---|---|
| 1.0 | 全部 ABSTAIN（接受 0，虚假安全 N/A） | 接受 0.12–0.49，虚假安全 0 |
| 2.0 | 接受 0.26–0.84，虚假安全 0 | 接受 0.67–1.00，虚假安全 0 |
| 5.0 | 接受 0.94–1.00，虚假安全 0 | 接受 1.00，虚假安全 0 |

> 写作提示：3D 实体基准再次确认 §8.3 的三值物理安全判定语义——`F_safe/F_true≤1` 时
> 认证方法选择弃权而非冒险接受；"窄带"（NLS）不等于"安全"；跨方法比较区间宽度前必须先
> 统一 `δ` 的施加口径（标量峰值 vs 张量盒）。

### 9.6 复现命令与产物

```bash
python -m benchmarks.fem3d.problem --regimes A,B,C --nx 12 --workers 6   # 生成缓存样本
FEM3D_WORKERS=6 python -m benchmarks.fem3d.mesh_convergence             # mesh_convergence.csv
python -m benchmarks.fem3d.ablation                                     # ablation/safety CSV
python -m pytest tests -q                                               # 110 passed
```

产物：`benchmarks/fem3d/mesh_convergence.csv`、`fem3d_ablation_raw.csv`、
`fem3d_ablation_summary.csv`、`fem3d_safety_curve.csv`；缓存 `benchmarks/fem3d/cache/regime_*.pkl`
（未纳入 git，可现场重算）。`docs/SHA256SUMS.txt` 已纳入全部 fem3d CSV。
