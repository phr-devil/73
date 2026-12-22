# 项目 73 理论定稿交接书（V2.0）：未知大变形复合可展薄壳上的内蕴几何感知极限、Gauss–Codazzi 认证反演与最小额外信息层级

**文档状态**：V2.0 最终定稿（已按独立深度同行评审意见完成 4 项核心物理/数学重构，并通过 `fractions.Fraction` 零误差验真）  
**目标期刊定位**：计算力学与固体力学顶刊（*CMAME* / *JMPS*）  
**交接说明**：本文档仅保留重构后的最终严谨口径，所有物理假设、定理、命题、引理、完整证明步骤、误差预算及精确有理数反例均已完整展开，合作者可直接据此撰写论文正文与 Supplementary Information（SI）。

---

## 1. 论文核心故事线、物理构型与科学贡献定位（供撰写 Abstract & Introduction）

### 1.1 连续介质力学自洽的物理构型：双层复合可展薄壳（Bilayer Composite Developable Thin Shell）
为消除“单层均质不可拉伸薄壳既要满足中面等距 $g \equiv I$ 又要产生表面接触膨胀 $qI$”的力学自相矛盾，本研究将物理对象严格锁定为**双层复合可展薄壳**：
* **结构背板层**：高模量不可拉伸可展薄板（如聚酰亚胺 PI / 编织纤维背板），在大挠度弯曲下满足中面等距条件 $g_{\alpha\beta} \equiv \delta_{\alpha\beta}$ 与零高斯曲率约束 $\det(b_{\alpha\beta}) \equiv 0$；
* **感知表层**：附着于背板偏置位置 $\zeta$ 处的低模量软弹性体感知表层，布置有三轴平面应变花阵列。外部非负法向接触压强 $\mathbf{p} \ge \mathbf{0}$ 在低模量表层中诱发局部等效各向同性泊松膨胀 $q_i[\mathbf{p}]I$ 与**随载荷变化的结构化各向异性余项** $R_i[\mathbf{p}]$，满足：
  $$\|R_i[\mathbf{p}]\|_2 \le \rho_{i,0} + \sum_{k=1}^{M^2} \rho_{ik} p_k$$
在此复合壳构型下，背板中面等距假设 $g \equiv I$ 与表层局部接触膨胀 $qI$ 在连续介质力学上完全自洽（本文不再笼统宣称该模型适用于任意单层均质薄壳）。

### 1.2 四项核心科学发现
1. **几何诱导的可辨识性转变（Geometry-Induced Identifiability Transition）**：
   从 1D 不可拉伸梁的连续规范自由度（No-Go），跃迁至 2D 薄层可展壳的单点有限谱分支压缩（至多两个离散分支），再通过跨节点 Codazzi–Mainardi 相容方程降维为单一全局积分常数 $C$ 的认证问题。
2. **曲率空间异质性驱动全局唯一性**：
   几何最简单的均匀常曲率圆柱面存在不可消除的全局二值碰撞；反而是形态更复杂的非均匀弯曲（非零主曲率在空间上非常数）通过全局谱分支交集彻底排除了虚假分支。
3. **非等距拉伸的信息退化边界（上下界严格分离）**：
   当背板允许面内拉伸（$\|\Delta g\|_2 \le 2\varepsilon_{\text{stretch}}$）与非零高斯曲率（$|K| \le K_{\max}$）时，严格分离了非等距集合外含定理（Proposition 2A）、条件点估计定理（Proposition 2B）与 3D 拉伸球冠碰撞 minimax 下界（Proposition 2C），定量证明不可拉伸可展背板在单层触觉感知上的信息论优势，并明确均匀预应变（$\Delta g = \text{const}$）处于 Codazzi 旋度盲区。
4. **“最小额外信息”层级消歧设计律（Theorem 4）**：
   正面建立从盲区到无条件可认证的三级信息架构：
   $$\text{单层静态} \;\longrightarrow\; \text{单层 + 1 个已知无载参考锚点} \;\longrightarrow\; \text{双层对称差分}$$
   精确刻画每一级架构消除的几何盲区及其风险界演化。

---

## 2. 统一数学符号与物理量纲表

| 符号 | 精确定义 | 物理量纲 | 适用域与备注 |
| :--- | :--- | :---: | :--- |
| $s \in [0, L]$ | 1D 不可拉伸弹性梁弧长坐标 | $\text{m}$ | 1D 模型（Theorem 1） |
| $u = (u^1, u^2) \in \Omega$ | 2D 复合壳中面物质（拉格朗日）坐标，亦记 $(x, y)$ | $\text{m}$ | 单连通光滑区域 $\Omega \subset \mathbb{R}^2$ |
| $g_{\alpha\beta}(u),\, b_{\alpha\beta}(u)$ | 背板中面第一基本形式（度量）与第二基本形式（曲率） | 无量纲, $\text{m}^{-1}$ | 对称 $2\times 2$ 张量；等距背板 $g \equiv I, \det(b) \equiv 0$ |
| $K(u)$ | 高斯曲率，$K = \det(b)/\det(g)$ | $\text{m}^{-2}$ | 等距态 $K \equiv 0$；非等距态 $|K| \le K_{\max}$ |
| $\zeta,\, \pm h$ | 感知层距背板中面的法向偏置厚度（双层对称取 $\pm h$） | $\text{m}$ | 薄层适用条件 $|\zeta|\kappa_{\max} \ll 1$ |
| $\kappa_{\max}$ | 背景弯曲主曲率谱范数上界，$\|b\|_2 \le \kappa_{\max}$ | $\text{m}^{-1}$ | 决定平行曲面二阶项与拉伸—曲率交叉项 |
| $\mathbf{p} \in \mathbb{R}_{\ge 0}^{M^2}$ | 外部非负法向接触载荷向量 | $\text{N}$ | 总力 $F = \mathbf{1}^T\mathbf{p}$；材料坐标合力中心 $s_c$ |
| $q_i[\mathbf{p}],\, R_i[\mathbf{p}]$ | 表层等效各向同性膨胀响应与结构化各向异性余项 | 无量纲 | $\|R_i[\mathbf{p}]\|_2 \le \rho_{i,0} + \sum_k \rho_{ik} p_k$ |
| $Y_{i,j} \in \mathbb{S}^2$ | 离散节点 $(i,j)$ 处的三轴应变花观测张量 | 无量纲 | 三个独立分量 $(Y_{11}, Y_{22}, Y_{12})$ |
| $\delta$ | 传感器硬件测量噪声谱范数上界，$\|E\|_2 \le \delta$ | 无量纲 | 硬件本底噪声盒 |
| $\delta_{\text{model}},\, \delta_{\text{tot}}$ | 确定性模型失配上界与等距总等效误差半径 | 无量纲 | $\delta_{\text{model}} := \frac{1}{2}\zeta^2\kappa_{\max}^2 + \delta_{\text{aniso}},\; \delta_{\text{tot}} := \delta + \delta_{\text{model}}$ |
| $\varepsilon_{\text{stretch}}$ | 允许的面内薄膜拉伸应变上界，$\|\Delta g\|_2 \le 2\varepsilon_{\text{stretch}}$ | 无量纲 | 等距背板 $\varepsilon_{\text{stretch}} = 0$ |
| $\delta_{\text{noniso}}$ | 非等距拉伸与非零高斯曲率下的等效谱扰动半径 | 无量纲 | $\delta_{\text{tot}} + \varepsilon_{\text{stretch}} + |\zeta|\varepsilon_{\text{stretch}}\kappa_{\max} + |\zeta|\sqrt{K_{\max}}(1+2\varepsilon_{\text{stretch}})$ |
| $C_2,\, C_3,\, \Gamma_{\max}$ | 曲率二/三阶空间导数界与非等距 Christoffel 符号上界 | $\text{m}^{-3},\text{m}^{-4},\text{m}^{-1}$ | 决定离散—连续外含边权 $w_e^{(1)}, w_e^{(2)}, \Delta w_e^{\text{noniso}}$ |
| $\mathcal{C}$ | 合法等距曲率观测锥，$\{M \in \mathbb{S}^2 : \det(M) = 0\}$ | 无量纲 | 对称秩 $\le 1$ 矩阵集合 |
| $\mathcal{Q}_{\text{tot}}(Y)$ | 单点观测 $Y$ 对应的接触响应**外含集** | 无量纲 | $\bigcup_{k=1}^2 [\lambda_k(Y)-\delta_{\text{tot}}, \lambda_k(Y)+\delta_{\text{tot}}] \cap [0,\infty)$ |
| `SINGLE_COMPONENT` | 带噪全局相容集坍缩为单一连通区间的输出状态 | 状态标签 | 严格区分“单连通候选区间”与“点唯一识别” |
| $u_{\text{ref}}$ | 已知无载参考锚点坐标（满足 $q(u_{\text{ref}}) = 0$） | $\text{m}$ | Theorem 4 层级二核心要素 |
| $A, B \in \mathbb{R}_{\ge 0}^{M^2 \times M^2}$ | 下游无先验参数双矩阵外包络核矩阵 | $\text{N}^{-1}$ | OE-LP 主公式：$B\mathbf{p} \ge \mathbf{q}_{\text{LB}}, A\mathbf{p} \le \mathbf{q}_{\text{UB}}, \mathbf{p} \ge \mathbf{0}$ |

---

## 3. 核心定理、命题、引理与完整证明台账

### 3.1 Theorem 1：1D 不可拉伸梁单层传感规范等价 No-Go 定理与双层解耦

#### 前提假设
1. 不可拉伸 1D 弹性梁（$s \in [0, L]$），未知曲率场 $\kappa \in \mathcal{K}_{\text{adm}} := \{ \kappa \in C^2([0,L]) : \|\kappa\|_\infty \le \kappa_{\max},\; \|\kappa''\|_\infty \le C_\kappa \}$；非负载荷 $p \in \mathcal{P}_{\text{adm}} := \{ p \in L^1([0,L]) : p(s) \ge 0,\; F[p] \in [F_{\min}, F_{\max}] \}$，材料坐标合力作用中心 $s_c[p] := \frac{1}{F[p]}\int_0^L s\,p(s)\,ds$。
2. **模态 A（单层）**：$y_i^{(A)}(p,\kappa) = \beta \kappa(s_i) + (\mathcal{G}_0 p)(s_i) + e_i$（$\beta = -\zeta_0 \ne 0,\; \|e\|_\infty \le \delta$），核满足 $\sup_\tau \|\partial_s^2 G_0(\cdot, \tau)\|_\infty = M_2 < \infty$。
3. **模态 B（双层对称差分）**：在 $\zeta_\pm = \pm h/2$ 处测得 $y_{i,\pm}$，共模和 $y_i^\Sigma = \frac{1}{2}(y_{i,+} + y_{i,-}) = (\bar{\mathcal{G}}p)(s_i) + e_i^\Sigma$，覆盖界 $0 < c_{\min} \le \sum_{i=1}^N \bar{G}(s_i, \tau) \le c_{\max} < \infty$，核空间 Lipschitz 常数 $L_G := \max_i \sup_\tau |\partial_\tau \bar{G}(s_i, \tau)|$。

#### 定理陈述
1. **单层 No-Go**：若 $C_\kappa \ge \frac{M_2(F_{\max} - F_{\min})}{|\beta|}$ 且 $\kappa_{\max}$ 充分大，则即使在零噪声（$\delta = 0$）与连续采样（$\Delta s \to 0$）下，对任意 $p, \tilde{p} \in \mathcal{P}_{\text{adm}}$，存在唯一运动学可实现曲率偏移 $\Delta\kappa(s) = -\frac{1}{\beta}(\mathcal{G}_0(\tilde{p} - p))(s)$ 使 $y^{(A)}(\tilde{p}, \kappa + \Delta\kappa) \equiv y^{(A)}(p, \kappa)$，从而：
   $$\inf_{\hat{F}} \sup_{(p,\kappa)} |\hat{F}(y^{(A)}) - F[p]| \ge \frac{F_{\max} - F_{\min}}{2}, \qquad \inf_{\hat{s}_c} \sup_{(p,\kappa)} |\hat{s}_c(y^{(A)}) - s_c[p]| \ge \frac{L}{2}$$
2. **几何相容可行类 vs. 力学平衡可达类**：上述构造严格属于**几何相容（运动学可实现）可行类**（由 Frenet–Serret 定理保证）；在**力学平衡可达类**中，该虚拟构型对应于存在未知外部边界力矩或未知基底支承反力的静力平衡态。
3. **双层差分共模解耦与相对误差界（高信噪比/内点域条件）**：在模态 B 下，$\partial_\kappa y^\Sigma \equiv 0$。当真实总力 $F$ 处于先验区间 $[F_{\min}, F_{\max}]$ 的内部高信噪比域（满足最坏情况估计不触及截断边界，即 $\left(1 - \frac{c_{\max}-c_{\min}}{c_{\max}+c_{\min}}\right)F - \frac{2N\delta}{c_{\max}+c_{\min}} \ge F_{\min}$ 且 $\left(1 + \frac{c_{\max}-c_{\min}}{c_{\max}+c_{\min}}\right)F + \frac{2N\delta}{c_{\max}+c_{\min}} \le F_{\max}$）时，总法向力 $F$ 的精确 minimax 相对误差风险与质心 $s_c$ 的绝对误差下界为：
   $$\mathcal{R}_{\text{rel}}^*(F) = \frac{c_{\max} - c_{\min}}{c_{\max} + c_{\min}} + \frac{2N\delta}{(c_{\max} + c_{\min})F}, \qquad \inf_{\hat{s}_c}\sup_{F[p]=F} |\hat{s}_c(y^\Sigma) - s_c[p]| \ge \min\left(\frac{\Delta s}{2},\, \frac{\delta}{F \cdot L_G}\right)$$

#### 完整证明
1. 令 $\tilde{\kappa}(s) = \kappa(s) - \frac{1}{\beta}\int_0^L G_0(s,\tau)(\tilde{p}(\tau) - p(\tau))\,d\tau$，代入即得 $\beta\tilde{\kappa}(s) + (\mathcal{G}_0\tilde{p})(s) \equiv \beta\kappa(s) + (\mathcal{G}_0 p)(s)$。取分别集中于 $s = \epsilon \to 0^+$（$F_1 = F_{\min}, \kappa_1 \equiv 0$）与 $s = L - \epsilon \to L^-$（$F_2 = F_{\max}, \kappa_2 \in \mathcal{K}_{\text{adm}}$）的两状态，由 Le Cam 两点法即得总力与质心的平凡下界。
2. 对模态 B，在未触及先验截断边界 $[F_{\min}, F_{\max}]$ 的内点高信噪比域内，线性估计器 $\hat{F}^* = \frac{2}{c_{\min}+c_{\max}}\sum_i y_i^\Sigma$ 的最坏情况相对误差为 $\frac{c_{\max}-c_{\min}}{c_{\max}+c_{\min}} + \frac{2N\delta}{(c_{\max}+c_{\min})F}$，且由集中在 $\tau_{\max}, \tau_{\min}$ 的狄拉克载荷与反向噪声 $\pm\delta$ 精确达到。对质心下界，取 $p_1 = F\delta_{\text{Dirac}}(\tau - s_k)$ 与 $p_2 = (1-\lambda)F\delta_{\text{Dirac}}(\tau - s_k) + \lambda F\delta_{\text{Dirac}}(\tau - s_{k+1})$（$\lambda = \min(1, \frac{2\delta}{F L_G \Delta s})$），满足 $\|\bar{\mathbf{A}}(p_2 - p_1)\|_\infty \le 2\delta$，由 Le Cam 两点法得下界 $\frac{\lambda\Delta s}{2} = \min(\frac{\Delta s}{2}, \frac{\delta}{F L_G})$。 $\blacksquare$

---

### 3.2 Theorem 2' & Proposition 1：2D 薄层等距单点有限谱分支外含定理与曲率差集结构

#### 前提假设
双层复合可展薄壳（背板 $g \equiv I, \det(b) \equiv 0$，主曲率有界 $\|b\|_2 \le \kappa_{\max}$，薄层条件 $|\zeta|\kappa_{\max} \ll 1$）。单点观测方程：
$$Y = q I - \zeta b + E_{\text{model}} + E, \qquad q \ge 0,\quad \|E_{\text{model}} + E\|_2 \le \delta_{\text{tot}}$$
其中 $\delta_{\text{model}} := \frac{1}{2}\zeta^2\kappa_{\max}^2 + \delta_{\text{aniso}}$，$\delta_{\text{tot}} := \delta + \delta_{\text{model}}$，对称矩阵 $Y$ 的实特征值为 $\lambda_1(Y) \le \lambda_2(Y)$。

#### Theorem 2'（2D 单点有限谱分支外含定理）
1. **无曲率幅值上限时的精确可行集**：当曲率无幅值上限（$\kappa_{\max} = \infty$）时，集合
   $$\mathcal{Q}_{\text{tot}}(Y) := \Big( [\lambda_1(Y) - \delta_{\text{tot}},\, \lambda_1(Y) + \delta_{\text{tot}}] \cup [\lambda_2(Y) - \delta_{\text{tot}},\, \lambda_2(Y) + \delta_{\text{tot}}] \Big) \cap [0, \infty)$$
   为单点观测 $Y$ 的精确接触响应可行集；特别地，$\delta_{\text{tot}} = 0$ 时退化为至多两个离散分支 $\{\lambda_1(Y), \lambda_2(Y)\} \cap [0, \infty)$。
2. **存在曲率上限 $\|b\|_2 \le \kappa_{\max}$ 时的严格外含性**：当施加物理曲率上限 $\|b\|_2 \le \kappa_{\max}$ 时，真实可行集 $\mathcal{Q}_{\text{exact}}(Y; \kappa_{\max})$ 严格满足 $\mathcal{Q}_{\text{exact}}(Y; \kappa_{\max}) \subseteq \mathcal{Q}_{\text{tot}}(Y)$，即 $\mathcal{Q}_{\text{tot}}(Y)$ 为**严格安全外含集**（而非精确可行集，因部分候选分支对应的反演曲率可能超出 $\kappa_{\max}$）。

#### 完整证明
固定 $q \ge 0$，记 $A(q) := Y - qI \in \mathbb{S}^2$，其特征值为 $\lambda_1(Y)-q$ 与 $\lambda_2(Y)-q$。由 Eckart–Young–Mirsky 定理，$A(q)$ 到对称秩 $\le 1$ 集合 $\mathcal{R}_1 = \{M \in \mathbb{S}^2 : \det(M) = 0\}$ 的谱范数距离精确等于 $\min(|\lambda_1(Y)-q|, |\lambda_2(Y)-q|)$。故无幅值上限时，$q$ 存在合法 $b \in \mathcal{R}_1$ 使 $\|A(q) + \zeta b\|_2 \le \delta_{\text{tot}}$ 当且仅当 $q \in \mathcal{Q}_{\text{tot}}(Y)$。当附加限制 $\|b\|_2 \le \kappa_{\max}$ 时，允许的曲率集合缩小为 $\mathcal{R}_1 \cap \{\|b\|_2 \le \kappa_{\max}\} \subseteq \mathcal{R}_1$，故可行集必满足 $\mathcal{Q}_{\text{exact}}(Y; \kappa_{\max}) \subseteq \mathcal{Q}_{\text{tot}}(Y)$。 $\blacksquare$

#### Proposition 1（曲率差集 $\mathcal{C} - \mathcal{C}$ 交集结构与常数柱面二值碰撞）
记 $\mathcal{C} := \{M \in \mathbb{S}^2 : \det(M) = 0\}$。零误差碰撞 $M_B - M_A = \Delta q \cdot I$（$M_A, M_B \in \mathcal{C},\; \Delta q \ne 0$）成立的充要条件是存在单位正交基 $\{\mathbf{v}_1, \mathbf{v}_2\}$ 使得 $M_A = -\Delta q\,\mathbf{v}_1\mathbf{v}_1^T,\; M_B = +\Delta q\,\mathbf{v}_2\mathbf{v}_2^T$（正交主方向、等大反号主曲率）。在全局连通域 $\Omega$ 上，取常数柱面状态 A（$b_A \equiv \operatorname{diag}(-a, 0)/\zeta,\; q_A \equiv 0$）与状态 B（$b_B \equiv \operatorname{diag}(0, a)/\zeta,\; q_B \equiv a$），对任意 $a > 0$（包括小曲率 $a \ll 1$）均严格满足 Gauss–Codazzi 方程且产生完全相同的观测 $Y_A = Y_B = \operatorname{diag}(a, 0)$。

---

### 3.3 Theorem 3 & Corollary 1：Codazzi 全局谱分支消歧定理

#### 前提假设
单连通区域 $\Omega \subset \mathbb{R}^2$ 上的光滑等距复合可展壳（$g \equiv I$），满足平坦度量下的 Codazzi–Mainardi 方程 $\partial_y b_{11} = \partial_x b_{12},\; \partial_y b_{12} = \partial_x b_{22}$。本定理刻画的是**几何相容可行类**中的全局消歧条件（力学平衡可达类为其子集，故所有消歧结论对力学平衡类同样成立）。

#### Theorem 3（Codazzi 全局谱分支消歧定理）
1. **接触响应梯度恒等式与单参数降维**：零误差观测 $Y = qI - \zeta b$ 满足：
   $$\partial_y q = \partial_y Y_{11} - \partial_x Y_{12}, \qquad \partial_x q = \partial_x Y_{22} - \partial_y Y_{12}$$
   任选基点 $u_0 \in \Omega$，线积分定义相对载荷场 $q_0(u)$（$q_0(u_0) = 0$），则 $q(u) = q_0(u) + C$（$C := q(u_0)$）。
2. **全局唯一可辨识充要条件**：记去趋势张量 $\tilde{Y}(u) := Y(u) - q_0(u)I$，记背景非零主曲率为 $\kappa(u) := \operatorname{tr}(b_{\text{true}}(u))$。全局相容集 $\mathcal{S}_C := \bigcap_{u \in \Omega} \{ C \in \mathbb{R} : \det(\tilde{Y}(u) - CI) = 0,\; q_0(u) + C \ge 0 \}$ 坍缩为单点 $\{C_{\text{true}}\}$ 的**充要条件**是以下至少满足其一：
   * **背景曲率空间异质性**：$\kappa(u)$ 在 $\Omega$ 上不恒为非零常数（$\exists u_1, u_2 \in \Omega$ 使 $\kappa(u_1) \ne \kappa(u_2)$，或 $\kappa \equiv 0$）；
   * **非负性/无载边界排除**：若 $\kappa(u) \equiv \kappa_0 \ne 0$ 处处恒定，则存在某点 $u_b \in \Omega$ 使虚假分支违背 $q_0(u_b) + (C_{\text{true}} - \zeta\kappa_0) < 0$，或已知无载边界点 $q(u_b) = 0$。

#### 完整证明
由 Codazzi 方程，$\partial_y Y_{11} - \partial_x Y_{12} = \partial_y q - \zeta(\partial_y b_{11} - \partial_x b_{12}) = \partial_y q$，同理 $\partial_x Y_{22} - \partial_y Y_{12} = \partial_x q$。单连通域上线积分路径无关，故 $q(u) = q_0(u) + C$。在每一点 $u$，$\tilde{Y}(u) = C_{\text{true}}I - \zeta b_{\text{true}}(u)$ 的两个特征值精确为 $\{C_{\text{true}},\, C_{\text{true}} - \zeta\kappa(u)\}$。若存在 $C' \ne C_{\text{true}}$ 属于所有点的谱集合交集，则必有 $\kappa(u) \equiv (C_{\text{true}} - C')/\zeta \ne 0$ 处处恒定。反之，任意两点曲率不等即导致交集精确坍缩为 $\{C_{\text{true}}\}$。 $\blacksquare$

#### Corollary 1（带噪全局稳定性与 `SINGLE_COMPONENT` 状态）
在有界总误差 $\delta_{\text{tot}}$ 下，设带噪相对载荷估计误差 $|\hat{q}_0(u) - q_0(u)| \le \epsilon_{\text{int}}(u)$（$\epsilon_{\text{int}}(u_0) = 0$），记 $\delta_{\text{eff}}(u) := \delta_{\text{tot}} + \epsilon_{\text{int}}(u)$。只要存在 $u_1, u_2 \in \Omega$ 满足严格分离条件：
$$|\zeta(\kappa(u_1) - \kappa(u_2))| > 2\big(\delta_{\text{eff}}(u_1) + \delta_{\text{eff}}(u_2)\big)$$
则带噪全局相容集 $\mathcal{S}_C(\delta_{\text{tot}})$ 坍缩为包含 $C_{\text{true}}$ 的单一连通区间（算法输出状态严格标记为 **`SINGLE_COMPONENT`**，以区分“单连通候选区间”与“点唯一识别”），且与基点 $u_0$ 区间求交后满足 $\sup_{C \in \mathcal{S}_C} |C - C_{\text{true}}| \le 2\delta_{\text{tot}}$。

---

### 3.4 Proposition 2A / 2B / 2C：非等距拉伸信息退化界（严格拆分与重证）

允许复合壳背板发生有界非等距变形：面内拉伸 $\|\Delta g\|_2 := \|g - I\|_2 \le 2\varepsilon_{\text{stretch}}$，非零高斯曲率 $|K| = |\det(b)/\det(g)| \le K_{\max}$，主曲率有界 $\|b\|_2 \le \kappa_{\max}$。在拉伸后的局部正交标架下，由度量—曲率耦合产生的线性化拉伸—曲率交叉项幅值受限于 $|\zeta|\varepsilon_{\text{stretch}}\kappa_{\max}$。定义非等距总谱扰动半径：
$$\delta_{\text{noniso}} := \delta_{\text{tot}} + \varepsilon_{\text{stretch}} + |\zeta|\varepsilon_{\text{stretch}}\kappa_{\max} + |\zeta|\sqrt{K_{\max}}\,(1 + 2\varepsilon_{\text{stretch}})$$

#### Proposition 2A（非等距单点集合外含定理）
对任意满足上述非等距界的合法物理状态 $(q, g, b)$，单点观测张量 $Y$ 的特征值 $\lambda_1(Y) \le \lambda_2(Y)$ 必然满足**单点集合包含关系**：
$$\min_{j \in \{1, 2\}} |\lambda_j(Y) - q| \le \delta_{\text{noniso}} \iff q \in \Big( [\lambda_1(Y) - \delta_{\text{noniso}},\, \lambda_1(Y) + \delta_{\text{noniso}}] \cup [\lambda_2(Y) - \delta_{\text{noniso}},\, \lambda_2(Y) + \delta_{\text{noniso}}] \Big) \cap [0, \infty)$$

**证明**：因 $\|g - I\|_2 \le 2\varepsilon_{\text{stretch}}$，有 $\det(g) \le (1 + 2\varepsilon_{\text{stretch}})^2$，由 Gauss 方程 $|\det(b)| = |K|\det(g) \le K_{\max}(1 + 2\varepsilon_{\text{stretch}})^2$。记 $b$ 的特征值为 $\kappa_1, \kappa_2$，则 $b$ 到对称秩 $1$ 集合的谱距离 $\min(|\kappa_1|, |\kappa_2|) \le \sqrt{|\det(b)|} \le \sqrt{K_{\max}}(1 + 2\varepsilon_{\text{stretch}})$。记 $b_{\text{rank1}}$ 为 $b$ 的最佳对称秩 $1$ 逼近，将观测写为 $Y = qI - \zeta b_{\text{rank1}} + E_{\text{eff}}$，其中总有效扰动满足：
$$\|E_{\text{eff}}\|_2 \le \|E_{\text{model}} + E\|_2 + \left\|\frac{1}{2}\Delta g\right\|_2 + |\zeta|\varepsilon_{\text{stretch}}\kappa_{\max} + |\zeta|\|b - b_{\text{rank1}}\|_2 \le \delta_{\text{noniso}}$$
由 Weyl 扰动定理（或 Eckart–Young–Mirsky 定理）直接得 $\min_{j\in\{1,2\}} |\lambda_j(Y) - q| \le \delta_{\text{noniso}}$。 $\blacksquare$

*(注：当 $\varepsilon_{\text{stretch}} = K_{\max} = \delta_{\text{tot}} = 0$ 时，Proposition 2A 给出 $\min_{j\in\{1,2\}}|\lambda_j(Y)-q| = 0$，即 $q \in \{\lambda_1(Y), \lambda_2(Y)\}$，与小曲率常数柱面反例 $Y = \operatorname{diag}(a,0)$ 完全自洽，无任何冲突。)*

#### Proposition 2B（条件点估计定理）
仅当系统满足可验证的**全局唯一分支消歧条件**（例如满足 Theorem 3 / Corollary 1 的曲率空间异质分离条件 $|\zeta(\kappa(u_1) - \kappa(u_2))| > 2(\delta_{\text{noniso}} + \epsilon_{\text{int}}(u_1) + \delta_{\text{noniso}} + \epsilon_{\text{int}}(u_2))$，或满足 Theorem 4 中的无载参考锚定条件）使得全局相容集坍缩为包含 $C_{\text{true}}$ 的单一连通区间（`SINGLE_COMPONENT`）时，取区间中点作为点估计 $\hat{q}(u)$，方可保证点估计误差上界：
$$|\hat{q}(u_0) - q(u_0)| \le \delta_{\text{noniso}}, \qquad |\hat{q}(u) - q(u)| \le \delta_{\text{noniso}} + \epsilon_{\text{int}}(u)$$
若不满足全局消歧条件（如常曲率柱面），则不存在满足该上界的点估计器，求解器必须保留双分支并集或触发安全弃权。

#### Proposition 2C（非等距 Minimax 风险下界）
在允许非等距变形（$\|\Delta g\|_2 \le 2\varepsilon_{\text{stretch}},\; |K| \le K_{\max}$）、无已知无载锚点、且真实接触响应满足非负覆盖域 $q \ge \Delta q_{\text{coll}}$ 的参数空间内，其中考虑精确非线性平行曲面度量 $g_\zeta = g - 2\zeta b + \zeta^2 b g^{-1} b$ 后的碰撞偏移量为：
$$\Delta q_{\text{coll}} := \varepsilon_{\text{stretch}} + |\zeta|\sqrt{K_{\max}}\,(1 + 2\varepsilon_{\text{stretch}}) + \frac{1}{2}\zeta^2 K_{\max}\,(1 + 2\varepsilon_{\text{stretch}})$$
则任意单层反演算法 $\hat{q}$ 在局部邻域上的 minimax 风险严格满足下界：
$$\inf_{\hat{q}} \sup_{(q, g, b, E)} |\hat{q}(Y) - q| \ge \delta + \frac{1}{2}\Delta q_{\text{coll}}$$

**证明**：显式构造一对严格满足全局 Gauss–Codazzi 方程的 3D 真实曲面状态：
* **状态 1（平直无拉伸 + 施压 $q_1 = q$）**：$\mathbf{r}_1(u^1, u^2) = (u^1, u^2, 0)$，$g_1 = I,\; b_1 = 0,\; K_1 = 0$，精确几何应变为 $0$，无噪观测 $Y_1 = qI$。
* **状态 2（均匀拉伸 3D 球冠 + 减载 $q_2 = q - \Delta q_{\text{coll}} \ge 0$）**：取 $\mathbb{R}^3$ 中半径 $R_s = 1/\sqrt{K_{\max}}$ 的真实球面（自动满足全局 Gauss–Codazzi 方程），施加均匀等比例参数拉伸 $\lambda = \sqrt{1 + 2\varepsilon_{\text{stretch}}}$。在球冠顶点（法坐标系原点）处精确有：
  $$g_2(0) = (1 + 2\varepsilon_{\text{stretch}})I, \qquad b_2(0) = -\operatorname{sign}(\zeta)\sqrt{K_{\max}}(1 + 2\varepsilon_{\text{stretch}})I$$
  计算精确非线性平行曲面二阶项：
  $$\frac{1}{2}\zeta^2 b_2(0) g_2(0)^{-1} b_2(0) = \frac{1}{2}\zeta^2 K_{\max}(1 + 2\varepsilon_{\text{stretch}})^2 (1 + 2\varepsilon_{\text{stretch}})^{-1} I = \frac{1}{2}\zeta^2 K_{\max}(1 + 2\varepsilon_{\text{stretch}})I$$
  可见二阶项仍为精确标量乘积，可直接吸收进 $\Delta q_{\text{coll}}$！因此总几何应变 $\frac{1}{2}(g_{\zeta,2}(0) - I) = \Delta q_{\text{coll}} I$，从而 $Y_2(0) = q_2 I + \Delta q_{\text{coll}} I = qI = Y_1(0)$ 产生精确零噪声碰撞。叠加反向极值噪声 $\pm\delta I$ 后，由 Le Cam 两点法即得下界 $\delta + \frac{1}{2}\Delta q_{\text{coll}}$。 $\blacksquare$

*(注：由于 Proposition 2A 的上界包含 $\delta_{\text{model}}$ 与交叉项，而 Proposition 2C 为局部点碰撞下界，两者分别刻画充分安全包络与必要信息下限，不作“仅差常数因子 $1/2$”的过强断言。)*

---

### 3.5 Theorem 4：“最小额外信息”层级消歧定理（新论文核心升华）

为正面解决单层静态方案在常曲率柱面与均匀预应变下的固有盲区，建立三级递增信息架构的严格消歧律：
$$\text{层级一：单层静态} \;\longrightarrow\; \text{层级二：单层 + 1 个已知无载参考锚点} \;\longrightarrow\; \text{层级三：双层对称差分}$$

#### 定理陈述
1. **层级二（单层 + 1 个已知无载参考锚点 $u_{\text{ref}} \in \Omega$，已知 $q(u_{\text{ref}}) = 0$）**：
   * **常曲率柱面盲区彻底消除**：在等距复合可展壳（$g \equiv I$）上，即使背景为全局常曲率柱面（$\kappa(u) \equiv \kappa_0 \ne 0$），单个已知无载锚点 $u_{\text{ref}}$ 通过 Codazzi 梯度积分直接唯一锁定全局积分常数：
     $$C = q(u_0) = -q_0(u_{\text{ref}}) \implies q(u) = q_0(u) - q_0(u_{\text{ref}})$$
     彻底消除 Proposition 1 中的常曲率柱面二值碰撞；在带噪网格上，全节点误差直接由相对势能包络 $[L_{\text{ref}}(u), U_{\text{ref}}(u)]$ 锚定，无需任何曲率异质性条件。
   * **均匀预应变下的作用边界**：若背板存在空间均匀的未知面内预应变 $\Delta g(u) \equiv 2\varepsilon_0 I$（$\nabla g \equiv 0$），则 Codazzi 梯度恒等式对 $\Delta g$ 的导数为零，故 $q_0(u)$ 不受影响；但在锚点 $u_{\text{ref}}$ 处，由于已知 $q(u_{\text{ref}}) = 0$，观测值 $Y(u_{\text{ref}}) = \varepsilon_0 I - \zeta b(u_{\text{ref}})$ 的两个特征值为 $\{\varepsilon_0, \varepsilon_0 - \zeta\kappa(u_{\text{ref}})\}$——在单点无法区分 $\varepsilon_0$ 与 $\varepsilon_0 - \zeta\kappa$，但只要参考点曲率已知为零或存在另一无载点曲率不同，即可同步标定并扣除均匀预应变 $\varepsilon_0$；否则均匀预应变仍需由 $\varepsilon_{\text{stretch}}$ 预算吸收。

2. **层级三（双层对称差分，感知层对称布置于 $\zeta_+ = +h$ 与 $\zeta_- = -h$）**：
   设上下两层观测分别为：
   $$\begin{aligned}
   Y_+ &= q I - h b + \frac{1}{2}h^2 b^2 + \frac{1}{2}\Delta g + E_{\text{aniso},+} + E_+ \\
   Y_- &= q I + h b + \frac{1}{2}h^2 b^2 + \frac{1}{2}\Delta g + E_{\text{aniso},-} + E_-
   \end{aligned}$$
   定义**共模平均** $Y_\Sigma := \frac{1}{2}(Y_+ + Y_-)$ 与**差模差分** $Y_\Delta := \frac{1}{2}(Y_- - Y_+)$：
   $$Y_\Sigma = q I + \frac{1}{2}h^2 b^2 + \frac{1}{2}\Delta g + \bar{E}, \qquad Y_\Delta = h b + \Delta E$$
   * **无条件消除线性弯曲与常曲率柱面盲区**：线性弯曲项 $\mp h b$ 在 $Y_\Sigma$ 中代数恒等相消，无需任何曲率空间异质性、无需 Codazzi 积分、也无需无载参考锚点。
   * **二阶厚度项可显式补偿**：由 $Y_\Delta$ 直接获得局部曲率估计 $\hat{b} = \frac{1}{h}Y_\Delta$，构造二阶补偿共模观测 $Y_\Sigma^{\text{comp}} := Y_\Sigma - \frac{1}{2}Y_\Delta^2$，其残余几何误差由 $O(h^2 \kappa_{\max}^2)$ 进一步压缩至 $O(h\kappa_{\max}\delta + \delta^2)$。
   * **严格风险界对比**：在等距态（$\Delta g = 0$）下，双层对称差分单点即可直接给出点估计 $\hat{q}_{\text{dual}} = \frac{1}{2}\operatorname{tr}(Y_\Sigma^{\text{comp}})$，其最坏情况误差上界为 $\delta + \delta_{\text{aniso}} + O(h\kappa_{\max}\delta)$，**完全消除了单层方案中的 $O(M^2)$ 路径积分误差累积 $\epsilon_{\text{int}}(u)$ 与常曲率柱面二值盲区**；在非等距态（$\Delta g \ne 0$）下，双层差分消除了 $K_{\max}$ 引起的主弯曲耦合项 $|\zeta|\sqrt{K_{\max}}$，仅保留薄膜面内拉伸项 $\varepsilon_{\text{stretch}}$。 $\blacksquare$

---

### 3.6 Lemma 1.1 & Lemma 1.2：浮点前端 + `Fraction` 后端零泄漏接口引理

#### Lemma 1.1（有理数特征值外向包络零泄漏门禁）
设观测矩阵 $Y \in \mathbb{Q}^{2\times 2}$ 的特征多项式为 $P_Y(\lambda) := \lambda^2 - T\lambda + D$（$T = \operatorname{tr}(Y), D = \det(Y)$）。前端浮点特征值 $\hat{\lambda}_1 \le \hat{\lambda}_2$ 外扩机器精度垫 $\epsilon_{\text{mach}} > 0$ 并有理数外向舍入为 $[\underline{L}_k, \overline{R}_k] \subset \mathbb{Q}$。定义精确有理单根判据：
$$\text{has\_eigenvalue\_in\_interval}(Y, L, R) \iff \big(P_Y(L) = 0\big) \lor \big(P_Y(R) = 0\big) \lor \big(P_Y(L)P_Y(R) < 0\big) \lor \Big(P_Y(L) > 0 \land P_Y(R) > 0 \land L < \frac{T}{2} < R\Big)$$
* **分离情形（$\overline{R}_1 < \underline{L}_2$）**：$\lambda_k(Y) \in [\underline{L}_k, \overline{R}_k]$（$k=1,2$）的充要门禁为 $\text{has\_eigenvalue\_in\_interval}(Y, \underline{L}_1, \overline{R}_1) \land \text{has\_eigenvalue\_in\_interval}(Y, \underline{L}_2, \overline{R}_2)$；
* **合并情形（$\overline{R}_1 \ge \underline{L}_2$，合并为 $[\underline{L}_1, \overline{R}_2]$）**：两根均被严格包含的充要门禁为 $P_Y(\underline{L}_1) \ge 0 \land P_Y(\overline{R}_2) \ge 0 \land \underline{L}_1 \le \frac{T}{2} \le \overline{R}_2$。

**Remark（强制执行顺序约束）**：上述精确有理数门禁**必须仅在向非负半轴 $[0, \infty)$ 投影之前的原始外扩包络上执行**。一旦门禁验证通过，向 $[0, \infty)$ 的截断投影依赖集合交集的单调性自动保真（若 $S \subseteq \overline{S}$，则 $S \cap [0,\infty) \subseteq \overline{S} \cap [0,\infty)$），**严禁在截断投影之后重跑特征值门禁**（因负特征值在截断后已不在区间内，重跑会导致虚假拒真）。

#### Lemma 1.2（Bellman–Ford 向上取整外含性）
在有向图 $G = (\mathcal{V}, \mathcal{E}_{\text{dir}}, \overline{c})$ 中对每条边施加有理数向上取整 $\overline{c}_{u\to v} \ge d_e^{\text{true}} + w_e^{\text{true}}$。无负权环下求得正反向最短路 $\overline{U}(u) = \operatorname{dist}_{\overline{c}}(u_0 \to u)$ 与 $\overline{L}(u) = -\operatorname{dist}_{\overline{c}}(u \to u_0)$，沿最短路径累加即证 $\overline{L}(u) \le q(u) - q(u_0) \le \overline{U}(u)$ 严格成立。 $\blacksquare$

---

### 3.7 离散—连续外含定理（Taylor 截断界 $\epsilon_{\text{disc}}$ 与 Christoffel 附加项）

对步长为 $h$ 的水平边 $e = ((x,y) \to (x+h,y))$（垂直边对称）：
1. **方案 A（$C^2$ 一阶前向差分，$\|D^2 b\|_\infty \le C_2$）**：
   $$d_e^{(1)} = \big(Y_{22}(x+h,y) - Y_{22}(x,y)\big) - \big(Y_{12}(x,y+h) - Y_{12}(x,y)\big), \qquad \epsilon_{\text{disc}}^{(1)} = C_2 h^2, \qquad w_e^{(1)} = 4\delta_{\text{tot}} + |\zeta| C_2 h^2$$
2. **方案 B（$C^3$ 二阶中心差分 + 梯形积分弱形式，$\|D^3 b\|_\infty \le C_3$）**：
   $$d_e^{(2)} = \big(Y_{22}(x+h,y) - Y_{22}(x,y)\big) - \frac{1}{4}\Big[\big(Y_{12}(x,y+h) - Y_{12}(x,y-h)\big) + \big(Y_{12}(x+h,y+h) - Y_{12}(x+h,y-h)\big)\Big]$$
   精确余项为梯形法则 $\frac{1}{12}C_3 h^3$ 与中心差分 $\frac{1}{6}C_3 h^3$ 之和，即 $\epsilon_{\text{disc}}^{(2)} = \frac{1}{4}C_3 h^3$，总边权 $w_e^{(2)} = 3\delta_{\text{tot}} + \frac{1}{4}|\zeta| C_3 h^3$。
3. **微小非等距拉伸下的 Christoffel 附加外含项**：
   当 $\|\Delta g\|_2 \le 2\varepsilon_{\text{stretch}} < 1$ 且 $\|\nabla g\|_\infty \le C_g$ 时，由 $|\Gamma^\gamma_{\alpha\beta}| \le \frac{3\sqrt{2}\,C_g}{2(1-2\varepsilon_{\text{stretch}})}$, 边权严格附加外含项：
   $$\Delta w_e^{\text{noniso}} = c_{\text{scheme}}\,\varepsilon_{\text{stretch}} + \frac{6\sqrt{2}\,|\zeta|\,\kappa_{\max}\,C_g}{1 - 2\varepsilon_{\text{stretch}}}\,h, \qquad c_{\text{scheme}} \in \{3, 4\}$$

---

### 3.8 下游核谱夹逼定理（无先验参数 OE-LP 与材料坐标质心认证）

#### 核谱夹逼条件与无先验参数主公式
在节点 $u_i$ 处，非局部弹性接触张量算子满足力学可验证的谱夹逼条件 $\alpha_i[\mathbf{p}]I \preceq \mathcal{G}_i[\mathbf{p}] \preceq \beta_i[\mathbf{p}]I$，其中 $\alpha_i[\mathbf{p}] = (A\mathbf{p})_i,\; \beta_i[\mathbf{p}] = (B\mathbf{p})_i$，且 $0 \le A \le B$（逐分量非负）。给定上游认证区间 $[\mathbf{q}_{\text{LB}}, \mathbf{q}_{\text{UB}}]$，正式主公式统一为**无先验参数的双矩阵外包络 LP（OE-LP）可行域**：
$$\mathcal{P}_{\text{cert}} := \left\{ \mathbf{p} \in \mathbb{R}^{M^2} : B\mathbf{p} \ge \mathbf{q}_{\text{LB}},\;\; A\mathbf{p} \le \mathbf{q}_{\text{UB}},\;\; \mathbf{p} \ge \mathbf{0} \right\}$$

1. **总法向力认证与最大力 LP 有界必要条件**：
   $$F_{\text{LB}} = \min_{\mathbf{p} \in \mathcal{P}_{\text{cert}}} \mathbf{1}^T \mathbf{p}, \qquad F_{\text{UB}} = \max_{\mathbf{p} \in \mathcal{P}_{\text{cert}}} \mathbf{1}^T \mathbf{p}$$
   **有界性必要条件**：最大力 LP（$\max \mathbf{1}^T \mathbf{p}$）存在有限上界 $F_{\text{UB}} < \infty$ 的必要条件（对非负矩阵 $A$ 亦为充分条件）是**矩阵 $A$ 不包含任何全非正列**（即对任意载荷节点 $k \in \{1, \dots, M^2\}$，存在至少一个观测节点 $i$ 使得 $A_{ik} > 0$；物理上意味着任何位置的按压都必须至少在一个传感器上产生严格正的下界响应，无完全盲区节点）。
2. **材料坐标下的合力作用中心（质心 $s_c$）Charnes–Cooper 认证**：
   明确 $s_c = (x_c, y_c)$ 为**材料（拉格朗日）坐标下的合力作用中心**（非 3D 欧氏空间接触坐标）。当 $F_{\text{LB}} > 0$ 时，令 $t = (\mathbf{1}^T\mathbf{p})^{-1} > 0,\; \mathbf{z} = t\mathbf{p} \ge \mathbf{0}$，得标准 LP：
   $$x_{c,\text{LB}} / x_{c,\text{UB}} = \min / \max_{\mathbf{z} \ge \mathbf{0},\, t > 0} \mathbf{x}^T \mathbf{z} \quad \text{s.t.} \quad \mathbf{1}^T\mathbf{z} = 1,\;\; B\mathbf{z} \ge t\,\mathbf{q}_{\text{LB}},\;\; A\mathbf{z} \le t\,\mathbf{q}_{\text{UB}}$$
3. **主动弃权条件（`CENTROID_ABSTAIN`）**：当 $F_{\text{LB}} = 0$、或低载荷进入信噪比盲区、或对称多点接触导致认证区间宽度超过任务容差 $2\tau_s$ 时，强制触发 `CENTROID_ABSTAIN`。

---

## 4. 解析反例与零依赖 `Fraction` 验真数值清单

1. **1D 4 通道单层规范碰撞反例（Theorem 1）**：
   $N=4, \beta=1, (A_0)_{ij} = \frac{1}{1+|i-j|}$。状态 1：$\mathbf{p}=(0,12,0,0)^T, \boldsymbol{\kappa}=\mathbf{0} \implies F=12, s_c=2$；状态 2：$\tilde{\mathbf{p}}=(0,0,0,3)^T, \tilde{\boldsymbol{\kappa}}=(\frac{21}{4}, 11, \frac{9}{2}, 1)^T \implies F=3, s_c=4$。两者无噪观测严格相等：$\mathbf{y}^{(A)} = (6, 12, 6, 4)^T$。
2. **2D 常数柱面双分支全局碰撞反例（Proposition 1）**：
   对任意 $a > 0$，状态 A：$b_A \equiv \operatorname{diag}(-a, 0)/\zeta, q_A \equiv 0$；状态 B：$b_B \equiv \operatorname{diag}(0, a)/\zeta, q_B \equiv a$。处处满足 $\det(b)=0$ 与 Codazzi 方程，且 $Y_A = Y_B = \operatorname{diag}(a, 0)$。
3. **$3 \times 3$ 网格非均匀弯曲全局消歧反例（Theorem 3）**：
   $(x,y) \in \{0,1,2\}^2, \zeta = \frac{1}{2}, b_{11}(x,y) = x+1, b_{12}=b_{22}=0$，$q_{\text{true}}(x,y) = 3 + 2x + y$（$C_{\text{true}} = 3$）。基点 $(0,0)$ 双分支为 $\{\frac{5}{2}, 3\}$，全网格交集唯一锁定 $C_{\text{true}} = 3$。
4. **有理特征值区间分类法 5 类完备边界用例（Lemma 1.1）**：
   $M = \begin{pmatrix} 3 & 2 \\ 2 & 3 \end{pmatrix}$（特征值 $1, 5$）：$[0,6] \to \text{True}$；$[2,4] \to \text{False}$；$[0,2] \to \text{True}$；$[5,7] \to \text{True}$；$[-2,0] \to \text{False}$。

---

## 5. 论文写作“红线”与术语规范（CMAME / JMPS 审稿防御）

1. **物理构型红线**：全文必须锁定为**双层复合可展薄壳**（不可拉伸可展背板 + 软弹性体感知表层），严禁笼统宣称模型适用于任意单层均质薄壳。
2. **术语红线**：禁用“拓扑相变”“拓扑自发破缺”，统一使用“几何诱导的可辨识性转变（Geometry-Induced Identifiability Transition）”；带噪单连通输出统一使用 **`SINGLE_COMPONENT`**，严禁写为 `UNIQUE`；质心 $s_c$ 必须注明为**材料坐标下的合力作用中心**。
3. **命题边界红线**：严禁将 Proposition 2A 的集合外含界混写为无条件点估计上界；严禁声称 Proposition 2A 与 2C“仅差常数因子 $1/2$”；严禁宣称“曲率放大 1000 倍依然严格不变”，必须显式注明薄层条件 $|\zeta|\kappa_{\max} \ll 1$ 与二阶项误差预算。
4. **均匀预应变与门禁执行红线**：明确声明均匀面内预应变（$\Delta g = \text{const}$）的 Codazzi 旋度恒为零；明确声明 Lemma 1.1 精确有理门禁必须在向 $[0,\infty)$ 投影之前执行。

---

## 6. 论文正文与附录章节映射建议（CMAME / JMPS 结构）

* **Section 2 (Continuum Model & 1D No-Go)**：双层复合可展薄壳模型（重构 1）+ Theorem 1（1D No-Go 与双层高信噪比界）。
* **Section 3 (2D Intrinsic Identifiability & Disambiguation)**：Theorem 2'（外含性）+ Proposition 1（常数柱面反例）+ Theorem 3 & Corollary 1（Codazzi 全局消歧与 `SINGLE_COMPONENT`）。
* **Section 4 (Non-Isometric Degradation & Minimal Information Hierarchy)**：Proposition 2A/2B/2C（严格拆分）+ **Theorem 4**（单层静态 $\to$ 单层+1锚点 $\to$ 双层对称差分层级律）。
* **Section 5 (Certified Set-Inversion Algorithm `GC-Global`)**：离散—连续外含定理（方案 A/B + Christoffel 项）+ Lemma 1.1 & 1.2（零泄漏接口与 Remark）+ 无先验参数 OE-LP 与 Charnes–Cooper 材料坐标质心认证。
* **Section 6 (Numerical Benchmarks & Continuum FEM Verification)**：对应斜向 $37^\circ$ 非均匀弯曲测试、$M \in \{4,8,12,16\}$ 复杂度验证、负权环降级测试与非线性薄壳 FEM 交叉审计。