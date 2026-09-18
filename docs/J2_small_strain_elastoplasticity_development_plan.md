# 小变形 J2 弹塑性程序开发技术文档

> 适用项目：当前 RKPM / 无网格非线性求解程序  
> 第一阶段目标：3D 小变形 J2 弹塑性 + 非线性各向同性饱和硬化 + 隐式 Newton-Raphson  
> 参考材料：`constitute_15_shell_vonmises_ductile_saturation.F90`  
> 本阶段明确不包含：Updated Lagrangian、大转动客观应力率、几何刚度、`F = Fe Fp` 有限应变塑性、损伤、Taichi 并行化。

---

## 1. 开发目标

在现有线弹性 RKPM 程序基础上增加一套可独立验证、可被全局 Newton 求解器调用的 3D J2 弹塑性材料模型。

第一阶段的目标模型为

\[
\boxed{
\text{small-strain J2 plasticity}
+
\text{nonlinear isotropic saturation hardening}
}
\]

材料积分采用

\[
\boxed{
\text{elastic predictor}
+
\text{radial return mapping}
+
\text{local Newton iteration}
}
\]

全局平衡采用现有隐式 Newton-Raphson：

\[
\mathbf K_T\,\Delta\mathbf u
=
\mathbf f_{\rm ext}-\mathbf f_{\rm int}.
\]

本阶段的核心成果不是 punch 大变形算例，而是建立以后大变形弹塑性能够复用的三项基础设施：

1. `material.integrate(...)` 材料积分接口；
2. `state_n / state_trial / commit` 材料历史变量管理；
3. 基于材料一致切线的弹塑性装配流程。

---

## 2. 设计原则

### 2.1 材料模型与 RKPM 解耦

J2 材料模块只处理

\[
(\Delta\boldsymbol\varepsilon,\;\mathcal S_n)
\longrightarrow
(\boldsymbol\sigma_{n+1},\;\mathbb C_{\rm alg},\;\mathcal S_{n+1}^{\rm trial}).
\]

材料模块不允许访问：

- RKPM 形函数；
- 支持域；
- 节点编号；
- 稀疏矩阵；
- 边界条件；
- Pardiso；
- 全局 Newton 迭代器。

### 2.2 装配层只负责“运动学 → 材料 → 平衡”

积分点装配逻辑保持为

\[
\Delta\boldsymbol\varepsilon_q
=\mathbf B_q\Delta\mathbf u,
\]

\[
(\boldsymbol\sigma_q,\mathbf C_q,\mathcal S_q^{trial})
=
\text{material.integrate}(\Delta\boldsymbol\varepsilon_q,\mathcal S_{q,n}),
\]

\[
\mathbf f_{\rm int}
=\sum_q \mathbf B_q^T\boldsymbol\sigma_q w_q,
\]

\[
\mathbf K_T
=\sum_q \mathbf B_q^T\mathbf C_q\mathbf B_q w_q.
\]

### 2.3 全局 Newton 不允许直接修改已提交材料状态

每个荷载步必须区分：

- `state_n`：上一个收敛荷载步的 committed state；
- `state_trial`：当前 Newton 迭代根据 trial displacement 得到的临时状态。

只有全局 Newton 收敛后才允许执行

```python
state = state_trial
```

Newton 未收敛时不得累计等效塑性应变。

### 2.4 第一版优先正确性和公式可读性

第一版 CPU 实现优先满足：

- 数学公式与代码顺序一致；
- 能单独做材料点测试；
- 能有限差分验证一致切线；
- 能稳定接入现有 Newton。

第一阶段不同时引入 Taichi、GPU 或复杂向量化。

---

## 3. 与参考 Fortran 材料的对应关系

参考 Fortran 中当前真正启用的是 J2/von Mises 塑性和非线性各向同性硬化。损伤调用已被注释，因此本阶段不实现损伤。

参数映射为：

| Fortran | Python 建议名称 | 含义 |
|---|---|---|
| `props(1)` | `poisson_ratio` | 泊松比 \(\nu\) |
| `props(2)` | `young_modulus` | 杨氏模量 \(E\) |
| `props(4)` | `initial_yield_stress` | 初始屈服应力 \(\sigma_{y0}\) |
| `props(5)` | `linear_hardening` | 长程线性硬化模量 \(H_{lin}\) |
| `props(6)` | `saturation_stress` | 饱和应力参数 \(\sigma_{sat}\) |
| `props(7)` | `saturation_rate` | 饱和速率 \(b\) |
| `eps_old` | `eq_plastic_strain_n` | 已提交累积等效塑性应变 |
| `stress_old` | `stress_n` | 已提交应力 |
| `strain_inc` | `strain_increment` | 当前荷载步试应变增量 |
| `cmat` | `tangent` | 算法一致切线 |

以下 Fortran 参数在当前有效 J2 算法中不是必要输入，不建议照搬到 Python 材料接口：

- `density`；
- `dlt`；
- `lmat`；
- `damage_n / damage_n1`；
- `n_state_variable`；
- shell 专用变量。

Python 版应实现“相同材料规律”，而不是逐行翻译旧接口。

---

## 4. 统一张量与 Voigt 约定

在开始实现前必须固定整个项目的 Voigt 约定，否则 J2 等效应力、剪切应变、弹性矩阵和一致切线会互相不一致。

本技术文档建议使用：

### 4.1 应力向量

\[
\boldsymbol\sigma_v
=
[\sigma_{11},\sigma_{22},\sigma_{33},\sigma_{12},\sigma_{23},\sigma_{13}]^T.
\]

### 4.2 应变向量采用工程剪应变

\[
\boldsymbol\varepsilon_v
=
[\varepsilon_{11},\varepsilon_{22},\varepsilon_{33},
\gamma_{12},\gamma_{23},\gamma_{13}]^T,
\]

其中

\[
\gamma_{ij}=2\varepsilon_{ij}.
\]

此时功共轭关系为

\[
\boldsymbol\sigma:\boldsymbol\varepsilon
=
\boldsymbol\sigma_v^T\boldsymbol\varepsilon_v.
\]

### 4.3 弹性矩阵

\[
G=\frac{E}{2(1+\nu)},
\qquad
K=\frac{E}{3(1-2\nu)}.
\]

工程剪应变 Voigt 形式下，弹性矩阵的剪切对角项为 \(G\)，不是 \(2G\)。

### 4.4 推荐实现方式

J2 的偏应力、范数、流动方向等内部计算优先使用 `3x3` 对称张量，再在材料接口边界处进行 Voigt 转换。

这样可显著降低剪切权重错误的风险。

需要提供最小转换函数：

```python
stress_voigt_to_tensor(...)
stress_tensor_to_voigt(...)
strain_voigt_to_tensor(...)
strain_tensor_to_voigt(...)
```

其中 `strain_voigt_to_tensor()` 必须把工程剪应变除以 2。

---

## 5. 材料本构模型

### 5.1 小应变分解

\[
\boldsymbol\varepsilon
=
\boldsymbol\varepsilon^e
+
\boldsymbol\varepsilon^p.
\]

弹性关系为

\[
\boldsymbol\sigma
=
\mathbb C^e:\boldsymbol\varepsilon^e.
\]

### 5.2 J2 屈服函数

定义平均应力和偏应力：

\[
p=\frac13\operatorname{tr}(\boldsymbol\sigma),
\]

\[
\mathbf s
=
\boldsymbol\sigma-p\mathbf I.
\]

von Mises 等效应力：

\[
q
=
\sqrt{\frac32\mathbf s:\mathbf s}.
\]

屈服函数：

\[
\boxed{
f(\boldsymbol\sigma,\bar\varepsilon^p)
=
q-\sigma_y(\bar\varepsilon^p)
}
\]

满足

\[
f\le 0.
\]

---

## 6. 非线性各向同性饱和硬化

参考 Fortran 的硬化规律整理为

\[
\boxed{
\sigma_y(\bar\varepsilon^p)
=
\sigma_{sat}
+
H_{lin}\bar\varepsilon^p
+
(\sigma_{y0}-\sigma_{sat})
\exp(-b\bar\varepsilon^p)
}
\]

当

\[
\bar\varepsilon^p=0
\]

时：

\[
\sigma_y(0)=\sigma_{y0}.
\]

硬化模量为

\[
\boxed{
H(\bar\varepsilon^p)
=
\frac{d\sigma_y}{d\bar\varepsilon^p}
=
H_{lin}
+b(\sigma_{sat}-\sigma_{y0})
\exp(-b\bar\varepsilon^p)
}
\]

代码必须将这两个公式独立实现：

```python
def yield_stress(self, eq_plastic_strain):
    ...


def hardening_modulus(self, eq_plastic_strain):
    ...
```

禁止在 return mapping 主函数中重复展开指数硬化公式。

---

## 7. 材料历史变量

### 7.1 第一版最小状态

按照参考 Fortran 的增量应力更新方式，本阶段求解所需的最小历史变量为

\[
\boxed{
\boldsymbol\sigma_n,
\qquad
\bar\varepsilon_n^p
}
\]

推荐数组存储：

```python
stress.shape == (n_integration_points, 6)
eq_plastic_strain.shape == (n_integration_points,)
```

### 7.2 推荐状态容器

```python
@dataclass
class J2State:
    stress: np.ndarray
    equivalent_plastic_strain: np.ndarray
```

如果未来需要塑性应变张量后处理，可增加

```python
plastic_strain: np.ndarray
```

但它不是第一版材料积分的必要历史变量。

### 7.3 不要为每个积分点创建 Python 材料对象

材料参数只创建一个 `J2SaturationPlasticity` 对象；积分点历史变量采用连续 NumPy 数组存储。

---

## 8. 局部材料积分算法

### 8.1 输入

单个积分点材料更新输入：

\[
\Delta\boldsymbol\varepsilon,
\qquad
\boldsymbol\sigma_n,
\qquad
\bar\varepsilon_n^p.
\]

### 8.2 弹性预测

\[
\boxed{
\boldsymbol\sigma^{tr}
=
\boldsymbol\sigma_n
+
\mathbb C^e:\Delta\boldsymbol\varepsilon
}
\]

分解：

\[
p^{tr}
=\frac13\operatorname{tr}(\boldsymbol\sigma^{tr}),
\]

\[
\mathbf s^{tr}
=
\boldsymbol\sigma^{tr}-p^{tr}\mathbf I.
\]

等效试应力：

\[
q^{tr}
=
\sqrt{\frac32\mathbf s^{tr}:\mathbf s^{tr}}.
\]

试屈服函数：

\[
f^{tr}
=
q^{tr}-\sigma_y(\bar\varepsilon_n^p).
\]

### 8.3 弹性分支

若

\[
f^{tr}\le f_{tol},
\]

则

\[
\boldsymbol\sigma_{n+1}
=
\boldsymbol\sigma^{tr},
\]

\[
\bar\varepsilon_{n+1}^p
=
\bar\varepsilon_n^p,
\]

\[
\boxed{
\mathbb C_{alg}=\mathbb C^e
}.
\]

### 8.4 塑性分支

定义塑性乘子增量

\[
\Delta\gamma\ge0.
\]

对于 radial return，有

\[
\boxed{
q_{n+1}
=
q^{tr}-3G\Delta\gamma
}
\]

并且

\[
\boxed{
\bar\varepsilon_{n+1}^p
=
\bar\varepsilon_n^p+\Delta\gamma
}.
\]

一致性条件为

\[
q_{n+1}
=
\sigma_y(\bar\varepsilon_{n+1}^p).
\]

因此只需求解一个标量非线性方程：

\[
\boxed{
g(\Delta\gamma)
=
q^{tr}
-3G\Delta\gamma
-\sigma_y(\bar\varepsilon_n^p+\Delta\gamma)
=0
}.
\]

---

## 9. 局部 Newton 求解塑性乘子

残差：

\[
r_\gamma
=
g(\Delta\gamma).
\]

导数：

\[
\frac{dg}{d\Delta\gamma}
=
-[3G+H(\bar\varepsilon_n^p+\Delta\gamma)].
\]

Newton 更新：

\[
\boxed{
\Delta\gamma^{(k+1)}
=
\Delta\gamma^{(k)}
+
\frac{g(\Delta\gamma^{(k)})}
{3G+H(\bar\varepsilon_n^p+\Delta\gamma^{(k)})}
}
\]

推荐初值：

\[
\Delta\gamma^{(0)}
=
\max\left(
0,
\frac{f^{tr}}
{3G+H(\bar\varepsilon_n^p)}
\right).
\]

这比固定从 0 开始通常更快，同时仍保持算法简单。

### 9.1 局部收敛判据

建议使用应力量纲的相对/绝对组合，例如：

```python
scale = max(q_trial, yield_stress_n, 1.0)
converged = abs(gamma_residual) <= local_tolerance * scale
```

建议第一版：

```python
local_tolerance = 1.0e-10
local_max_iterations = 25
```

具体值可根据项目内部单位调整。

### 9.2 局部失败处理

若达到最大迭代次数仍未满足收敛条件，应明确抛出材料积分失败，而不能静默返回未收敛状态。

参考 Fortran 中第 20 次迭代附近的退出逻辑不建议直接照搬；Python 版应写成明确的：

```python
for local_iteration in range(max_iterations):
    ...
    if converged:
        break
else:
    raise MaterialIntegrationError(...)
```

---

## 10. Radial return 应力更新

定义试偏应力方向：

\[
\mathbf N
=
\frac{\mathbf s^{tr}}
{\|\mathbf s^{tr}\|}.
\]

或者使用屈服函数梯度

\[
\mathbf n
=
\frac{\partial q}{\partial\boldsymbol\sigma}
=
\frac32\frac{\mathbf s^{tr}}{q^{tr}}.
\]

二者方向相同，但归一化不同，代码中必须明确区分名称，禁止混用。

推荐使用 `yield_normal` 表示

\[
\mathbf n
=
\frac32\frac{\mathbf s^{tr}}{q^{tr}}.
\]

偏应力更新：

\[
\boxed{
\mathbf s_{n+1}
=
\left(
1-\frac{3G\Delta\gamma}{q^{tr}}
\right)
\mathbf s^{tr}
}
\]

体积应力在 J2 塑性返回过程中不变：

\[
p_{n+1}=p^{tr}.
\]

最终：

\[
\boxed{
\boldsymbol\sigma_{n+1}
=p^{tr}\mathbf I+\mathbf s_{n+1}
}
\]

### 10.1 应力符号约定

参考 Fortran 使用

```fortran
stress = -sph_pre + dev_stress_pre
```

这依赖原 `sphr_proj()` 的定义，不能直接推断为当前 Python 项目的应力符号约定。

本阶段应先确认现有 Python 程序是“拉应力为正”还是“压应力为正”。若使用通常的固体力学拉正约定，则推荐直接使用

\[
\boldsymbol\sigma=p\mathbf I+\mathbf s.
\]

必须通过现有线弹性单轴拉伸回归测试确认。

---

## 11. 一致算法切线

### 11.1 为什么必须实现

全局 Newton 需要

\[
\mathbf K_T
=
\int_\Omega
\mathbf B^T\mathbf C_{alg}\mathbf B\,d\Omega.
\]

塑性阶段若仍使用纯弹性矩阵 \(\mathbf C^e\)，虽然某些问题仍可能收敛，但会显著损失 Newton 收敛性能，并可能导致较大荷载步下失败。

### 11.2 张量形式

定义

\[
\beta
=
1-\frac{3G\Delta\gamma}{q^{tr}},
\]

\[
H_{n+1}
=
H(\bar\varepsilon_{n+1}^p),
\]

\[
\mathbf n
=
\frac32\frac{\mathbf s^{tr}}{q^{tr}}.
\]

对于任意小应变扰动 \(\delta\boldsymbol\varepsilon\)，算法切线作用可写为

\[
\boxed{
\begin{aligned}
\delta\boldsymbol\sigma
={}&
K\,\operatorname{tr}(\delta\boldsymbol\varepsilon)\mathbf I
+2G\beta\,\operatorname{dev}(\delta\boldsymbol\varepsilon)\\
&-4G^2
\left[
\frac{1}{3G+H_{n+1}}
-
\frac{\Delta\gamma}{q^{tr}}
\right]
\mathbf n
\left(\mathbf n:\delta\boldsymbol\varepsilon\right).
\end{aligned}
}
\]

### 11.3 第一版推荐的 6×6 构造方式

为了避免 Voigt 工程剪切映射错误，不建议第一版手写一个难以审查的 6×6 闭式矩阵。

推荐：对 6 个工程应变基向量逐列施加上述张量算子。

例如第 4 列对应 \(\gamma_{12}=1\)，其真实应变张量基应为

\[
\delta\varepsilon_{12}
=
\delta\varepsilon_{21}
=\frac12.
\]

流程：

```python
for a in range(6):
    dstrain_tensor = engineering_strain_basis(a)
    dstress_tensor = apply_consistent_tangent(dstrain_tensor)
    tangent[:, a] = stress_tensor_to_voigt(dstress_tensor)
```

这样得到的 `6x6 tangent` 与现有 `B` 矩阵的工程剪切约定自然一致。

性能验证完成后，再考虑展开为显式矩阵或 Taichi kernel。

---

## 12. 推荐材料类接口

建议新增：

```text
src/material/
├── __init__.py
├── state.py              # 可选
└── j2_saturation.py
```

材料类：

```python
class J2SaturationPlasticity:
    def __init__(
        self,
        young_modulus,
        poisson_ratio,
        initial_yield_stress,
        linear_hardening,
        saturation_stress,
        saturation_rate,
        *,
        yield_tolerance=...,
        local_tolerance=...,
        local_max_iterations=25,
    ):
        ...

    def yield_stress(self, eq_plastic_strain):
        ...

    def hardening_modulus(self, eq_plastic_strain):
        ...

    def integrate(
        self,
        strain_increment,
        stress_n,
        eq_plastic_strain_n,
    ):
        ...
```

建议 `integrate()` 返回：

```python
stress
consistent_tangent
eq_plastic_strain_trial
```

调试阶段可以额外返回：

```python
is_plastic
local_iterations
```

但不要把调试信息设计成求解器必须依赖的状态。

---

## 13. `integrate()` 推荐伪代码

```python
def integrate(
    self,
    strain_increment,
    stress_n,
    eq_plastic_strain_n,
):
    # 1. Elastic predictor
    stress_trial = stress_n + self.elastic_matrix @ strain_increment

    stress_trial_tensor = stress_voigt_to_tensor(stress_trial)
    pressure_trial = trace(stress_trial_tensor) / 3.0
    s_trial = deviatoric(stress_trial_tensor)
    q_trial = von_mises(s_trial)

    # 2. Trial yield condition
    yield_stress_n = self.yield_stress(eq_plastic_strain_n)
    f_trial = q_trial - yield_stress_n

    # 3. Elastic step
    if f_trial <= self.yield_tolerance * max(yield_stress_n, 1.0):
        return (
            stress_trial,
            self.elastic_matrix,
            eq_plastic_strain_n,
        )

    # 4. Plastic multiplier: local Newton
    delta_gamma = self.solve_plastic_multiplier(
        q_trial,
        eq_plastic_strain_n,
    )

    # 5. History variable
    eq_plastic_strain_trial = (
        eq_plastic_strain_n + delta_gamma
    )

    # 6. Radial return
    beta = 1.0 - 3.0 * self.shear_modulus * delta_gamma / q_trial
    s = beta * s_trial
    stress_tensor = pressure_trial * identity + s
    stress = stress_tensor_to_voigt(stress_tensor)

    # 7. Consistent tangent
    tangent = self.consistent_tangent(
        s_trial=s_trial,
        q_trial=q_trial,
        delta_gamma=delta_gamma,
        eq_plastic_strain=eq_plastic_strain_trial,
    )

    return stress, tangent, eq_plastic_strain_trial
```

主函数应保持“弹性预测 → 屈服判断 → 局部 Newton → radial return → consistent tangent”的力学顺序。

---

## 14. 全局 Newton 与材料状态管理

这是接入现有程序时最重要的部分之一。

### 14.1 荷载步开始

令上一个收敛状态为

\[
\mathbf u_n,
\qquad
\mathcal S_n.
\]

当前荷载步求解 \(\mathbf u_{n+1}\)。

### 14.2 每次全局 Newton 都从 committed state 重新积分

第 \(k\) 次全局 Newton 的 trial displacement 为

\[
\mathbf u_{n+1}^{(k)}.
\]

材料积分使用的应变增量必须对应**从上一个收敛荷载步到当前 trial state 的总步增量**：

\[
\boxed{
\Delta\mathbf u_{step}^{(k)}
=
\mathbf u_{n+1}^{(k)}-\mathbf u_n
}
\]

因此

\[
\boxed{
\Delta\boldsymbol\varepsilon_q^{(k)}
=
\mathbf B_q
\left(
\mathbf u_{n+1}^{(k)}-\mathbf u_n
\right)
}
\]

然后始终从

\[
\mathcal S_n
\]

重新调用材料积分。

特别注意：不要把“本次 Newton correction” `du_correction` 直接当成从 `state_n` 出发的完整材料应变增量。

### 14.3 推荐流程

```python
for step in load_steps:
    u_n = u.copy()
    state_n = state.copy()

    u_trial = u_n.copy()

    for iteration in range(max_iterations):
        du_step = u_trial - u_n

        K, fint, state_trial = assemble_system(
            displacement_increment=du_step,
            state_n=state_n,
            material=material,
        )

        residual = fext - fint

        if converged(residual):
            u = u_trial
            state = state_trial
            break

        du_correction = solve(K, residual)
        u_trial += du_correction
```

这套逻辑保证全局 Newton 内不会重复累计塑性历史。

---

## 15. 装配程序改造

### 15.1 现有线弹性形式

现有程序可能等价于：

```python
strain = B @ displacement
stress = D @ strain

fint += B.T @ stress * weight
K += B.T @ D @ B * weight
```

### 15.2 弹塑性形式

应改为：

```python
strain_increment = B @ displacement_increment

stress_q, tangent_q, eqp_q = material.integrate(
    strain_increment,
    state_n.stress[q],
    state_n.equivalent_plastic_strain[q],
)

state_trial.stress[q] = stress_q
state_trial.equivalent_plastic_strain[q] = eqp_q

fint += B.T @ stress_q * weight
K += B.T @ tangent_q @ B * weight
```

本阶段是小变形问题，因此：

- 不增加几何刚度；
- 不更新节点坐标；
- `B` 由初始几何构造；
- 不需要 deformation gradient。

---

## 16. `src` 修改范围

### 16.1 必须新增

```text
src/material/j2_saturation.py
```

必要时新增：

```text
src/material/state.py
```

### 16.2 必须修改：现有刚度/内力装配模块

目标：让装配层不再假设材料矩阵永远是常量 `D_elastic`，而是从每个积分点的 `material.integrate()` 获得

\[
\boldsymbol\sigma_q,
\qquad
\mathbf C_{alg,q}.
\]

### 16.3 必须修改：非线性 Newton / load-step 管理模块

增加：

- `state_n`；
- `state_trial`；
- 收敛后的 commit；
- 失败后的自然 rollback。

### 16.4 原则上不修改

以下模块不应因为加入小变形 J2 而修改：

- RKPM 基函数；
- 核函数；
- 支持域搜索；
- mesh reader；
- 背景积分规则；
- 稀疏 COO/CSR 数据结构；
- Pardiso / SciPy 线性求解器；
- Dirichlet / Neumann 边界条件基础逻辑。

若这些模块中目前混入了 `stress = D @ strain` 等本构逻辑，应把该部分移到材料/装配边界，而不是让 J2 继续侵入底层基础设施。

---

## 17. 是否同时增加 `LinearElastic` 统一接口

这不是 J2 第一版的硬性前置条件，但推荐在 J2 接入稳定后整理为：

```python
LinearElastic.integrate(...)
J2SaturationPlasticity.integrate(...)
```

装配层统一调用：

```python
stress, tangent, state_trial = material.integrate(...)
```

这样以后材料切换不需要在 assembly 中写：

```python
if material_type == "elastic":
    ...
elif material_type == "j2":
    ...
```

如果当前代码重构成本较高，可先保留线弹性旧路径，待 J2 验证完成后再统一，不要为了接口美观一次性扩大改动范围。

---

## 18. 错误处理原则

第一版只保留数值算法真正需要的错误检查，避免过度防御性代码。

材料层至少检查：

1. \(E>0\)；
2. \(-1<\nu<0.5\)，并避免过度接近不可压缩极限导致病态；
3. `initial_yield_stress > 0`；
4. 局部 Newton 是否收敛；
5. `delta_gamma >= 0` 在数值容差内成立；
6. 返回的 stress/tangent 不含 NaN/Inf（可在 debug 模式检查）。

不建议在每个积分点中大量打印 warning。材料积分失败应携带积分点索引，由上层统一报告。

---

## 19. 单材料点测试

在接入 RKPM 之前必须先完成材料点测试。

建议新增类似：

```text
tests/material/test_j2_saturation.py
```

或项目现有测试目录中的等价位置。

### 19.1 硬化函数测试

验证：

\[
\sigma_y(0)=\sigma_{y0}.
\]

用有限差分检查

\[
H(\bar\varepsilon^p)
\approx
\frac{\sigma_y(\bar\varepsilon^p+h)-\sigma_y(\bar\varepsilon^p-h)}{2h}.
\]

### 19.2 纯弹性加载

选择低于屈服的应变增量，验证：

\[
\boldsymbol\sigma_{n+1}
=
\boldsymbol\sigma_n+\mathbf C^e\Delta\boldsymbol\varepsilon,
\]

且

\[
\bar\varepsilon_{n+1}^p
=
\bar\varepsilon_n^p.
\]

### 19.3 塑性一致性条件

塑性更新后验证：

\[
\boxed{
|q_{n+1}-\sigma_y(\bar\varepsilon_{n+1}^p)|
\ll \sigma_y
}
\]

### 19.4 静水加载

施加纯体积应变，验证：

\[
\mathbf s=0,
\qquad
q=0,
\]

因此 J2 不发生塑性。

### 19.5 纯剪切

验证初始屈服时：

\[
\boxed{
\tau_y
=
\frac{\sigma_{y0}}{\sqrt3}
}
\]

### 19.6 加载—卸载—再加载

验证：

- 第一次加载超过屈服；
- 卸载斜率恢复为弹性模量；
- `eq_plastic_strain` 卸载阶段保持不变；
- 再加载时屈服面由硬化后的屈服应力决定。

---

## 20. 一致切线有限差分验证

这是本阶段的强制测试，而不是可选测试。

固定 committed state \(\mathcal S_n\)，给定某个已经处于塑性返回状态的试应变增量 \(\Delta\boldsymbol\varepsilon\)。

解析切线：

\[
\mathbf C_{alg}.
\]

对第 \(j\) 个工程应变方向：

\[
\mathbf C_{FD}^{(:,j)}
\approx
\frac{
\boldsymbol\sigma(\Delta\boldsymbol\varepsilon+h\mathbf e_j)
-
\boldsymbol\sigma(\Delta\boldsymbol\varepsilon-h\mathbf e_j)
}{2h}.
\]

重要：两次扰动计算都必须从同一个 committed state \(\mathcal S_n\) 出发。

建议验收：

\[
\frac{\|\mathbf C_{alg}-\mathbf C_{FD}\|}
{\max(\|\mathbf C_{FD}\|,1)}
\]

在远离弹塑性切换点时达到约 \(10^{-5}\sim10^{-7}\) 的量级，具体取决于差分步长和双精度数值误差。

不要在恰好满足 \(f^{tr}\approx0\) 的切换点做有限差分切线验收，因为该点分支不可光滑。

---

## 21. 全局结构验证

材料点完全通过后，才接入 RKPM。

### 21.1 弹性极限回归

将屈服应力设得足够高，使整个模型保持弹性。

新的 `material + assembly + state` 路径必须复现现有线弹性结果，包括：

- displacement；
- reaction；
- stress；
- residual；
- stiffness symmetry（若原问题本身对称）。

这一步用于确认“接入材料接口”没有破坏现有程序。

### 21.2 单轴结构测试

建立简单 3D 拉伸问题，使其经历：

```text
elastic → yield → hardening
```

检查全局荷载—位移曲线与材料点响应趋势一致。

### 21.3 Newton 收敛测试

保存每次迭代残差：

```text
iteration, residual_norm
```

在一致切线正确且远离非光滑切换点时，应观察到明显优于固定弹性切线的收敛速度，并在接近解时表现出 Newton 的快速收敛特征。

### 21.4 荷载步敏感性

至少比较：

```text
20 steps
40 steps
80 steps
```

若问题采用率无关塑性且迭代充分收敛，最终响应应随步长细化趋于一致。

---

## 22. 后处理变量

第一版建议至少可以输出：

- Cauchy/small-strain stress；
- von Mises stress \(q\)；
- equivalent plastic strain \(\bar\varepsilon^p\)；
- plastic flag。

其中：

```python
plastic_flag = equivalent_plastic_strain > tolerance
```

后处理不是材料积分逻辑的一部分，不应让 `j2_saturation.py` 直接写 VTK。

---

## 23. 第一阶段不做的事情

为了避免范围失控，本阶段明确禁止顺带实现：

1. Updated Lagrangian；
2. Jaumann / Green-Naghdi 等客观应力率；
3. 几何刚度；
4. `F = Fe Fp`；
5. Drucker-Prager / Mohr-Coulomb；
6. 各向运动硬化；
7. ductile damage；
8. 自适应荷载步；
9. Taichi J2 kernel；
10. 材料工厂、插件注册器等复杂抽象。

这些内容只有在小变形 J2 的材料积分、状态管理、一致切线和全局 Newton 全部验证后再进入下一阶段。

---

## 24. 推荐实现阶段

### Phase 0：约定与弹性回归

任务：

- 明确应力正负号；
- 明确工程剪应变 Voigt 顺序；
- 保存当前线弹性 benchmark 结果作为 regression baseline。

完成标准：旧算例基准可重复。

### Phase 1：纯材料模块

实现：

- 弹性常数；
- Voigt/tensor 转换；
- `yield_stress()`；
- `hardening_modulus()`；
- von Mises；
- elastic predictor；
- local Newton；
- radial return。

完成标准：材料点测试全部通过。

### Phase 2：一致切线

实现解析 `consistent_tangent()`。

完成标准：6 个方向有限差分验证通过。

### Phase 3：材料状态基础设施

实现：

```text
state_n
state_trial
commit
rollback-by-not-committing
```

完成标准：Newton 多次调用不会重复累计塑性应变。

### Phase 4：接入 CPU assembly

将硬编码的

```python
stress = D @ strain
```

替换为材料接口。

完成标准：高屈服应力情况下完全复现原线弹性结果。

### Phase 5：全局弹塑性 Newton

完成：

- 弹塑性单轴结构测试；
- residual history；
- 不同荷载步数量对比。

完成标准：得到稳定、可重复的弹塑性平衡路径。

### Phase 6：后处理

增加：

```text
von_mises_stress
equivalent_plastic_strain
plastic_flag
```

完成标准：可以从结果文件观察塑性区。

---

## 25. 推荐代码依赖关系

最终希望形成：

```text
                 nonlinear solver
                       │
                       │ state_n / commit
                       ▼
                    assembly
                  /          \
                 /            \
                ▼              ▼
             RKPM B          material
                               │
                               ▼
                    J2SaturationPlasticity
                               │
                     ┌─────────┴─────────┐
                     ▼                   ▼
                  stress          eq_plastic_strain
```

必须避免：

```text
J2 material → RKPM
J2 material → Pardiso
J2 material → VTK
linear solver → material state
```

---

## 26. 推荐最小文件改动清单

在不知道当前 `src` 最终文件名的情况下，应按职责映射到现有模块，而不是为了这份文档强制重命名整个项目。

最小改动应接近：

```text
src/
├── material/
│   ├── __init__.py                 # 新增
│   └── j2_saturation.py            # 新增
│
├── <current_assembly_module>.py    # 修改
│
└── <current_newton_module>.py      # 修改
```

可选：

```text
src/material/state.py               # 若状态管理值得独立
<current_postprocess_module>.py      # 增加塑性变量输出
```

不应仅为加入 J2 而全面重构 `src` 目录。

---

## 27. 验收标准（Definition of Done）

只有同时满足以下条件，才能认为“小变形弹塑性阶段”完成：

### 材料级

- [x] 硬化曲线与参考 Fortran 公式一致（`yield_stress` / `hardening_modulus`
      独立实现，`tests/material/test_j2_saturation.py::TestHardeningLaw`）；
- [x] 硬化导数有限差分测试通过（`test_hardening_modulus_matches_central_difference`，
      含 `eqp = 0` 的单侧二阶差分）；
- [x] 纯弹性材料点测试通过（`TestElasticBranch`）；
- [x] J2 静水加载不屈服（`test_hydrostatic_increment_never_yields`）；
- [x] 纯剪切初始屈服满足 \(\tau_y=\sigma_y/\sqrt3\)
      （`test_pure_shear_yields_at_sigma_y_over_sqrt_three`）；
- [x] 塑性更新后屈服残差满足局部容差
      （`test_plastic_consistency_condition`，相对残差 < 1e-7，局部容差 1e-12）；
- [x] 加载—卸载—再加载历史行为正确（`TestLoadingHistory`，含精确
      \(\sigma_{22}=0\) 单轴状态的二分求解）；
- [x] consistent tangent 通过 6 方向有限差分测试
      （`TestConsistentTangentFiniteDifference`，相对误差 < 1e-6）。

### 求解器级

- [x] Newton 内部不会重复 commit 塑性状态
      （`tests/test_j2_structural.py::TestCommittedStateIntegrity`；
      每次迭代始终由 `state_n` 与总步增量 \(u^{(k)}-u_n\) 重新积分）；
- [x] 高屈服应力时复现现有线弹性 benchmark
      （`TestElasticLimitRegression`：6×6 切线逐项等于
      `LinearElasticRKPMAssembler` 的刚度矩阵，线性解逐节点一致）；
- [x] 弹塑性结构算例能够收敛（`TestPlasticStructuralResponse`、
      `TestNewtonConvergence`，等效应变约 0.8 % 的塑性路径稳定收敛）；
- [x] residual history 合理（`test_residual_history_is_recorded_for_every_load_step`；
      残差由 1.0 量级经 1e-1→1e-2→1e-3→1e-4→1e-6 降到 1e-12）；
- [x] 荷载步细化结果趋于稳定（`TestLoadStepSensitivity`：5/10/20 步对比）；
- [x] 非收敛荷载步不会污染 committed material state
      （`test_failed_load_step_does_not_commit`、
      `test_iteration_limit_failure_reports_a_consistent_prefix`）。

### 软件结构级

- [x] J2 模块不依赖 RKPM（`src/materials/j2_saturation.py` 只导入
      `core.tensor` 与 `numpy`）；
- [x] J2 模块不依赖 Pardiso（同上；线性求解器只在 `solvers` 层出现）；
- [x] assembly 不包含具体硬化公式（`src/assemble/small_strain_plasticity.py`
      只做 \(\Delta\varepsilon=B\Delta u\)、\(B^T\sigma\)、\(B^TCB\)）；
- [x] solver 不包含 return mapping 公式（`src/solvers/small_strain_plasticity.py`
      只做荷载步、约束、线搜索与 commit）；
- [x] 积分点状态采用数组存储，不创建海量 Python 材料对象
      （`J2State.stress == (n_points, 6)`、
      `J2State.equivalent_plastic_strain == (n_points,)`）。

---

## 27.1 实现状态（2026-09-16）

本节记录按本文档落地后的实际代码位置、验证方式，以及相对原设计的少量偏差。

### 文件清单

| 文件 | 职责 |
| --- | --- |
| `src/materials/j2_saturation.py` | `J2SaturationPlasticity`、`J2State`、`J2PointResponse`、`MaterialIntegrationError`、`von_mises_stress`、`plastic_flag` |
| `src/assemble/small_strain_plasticity.py` | `SmallStrainPlasticityRKPMAssembler`、`SmallStrainAssemblyResult`、`assemble_small_strain_plasticity` |
| `src/solvers/small_strain_plasticity.py` | `SmallStrainNewtonSolver`、`SmallStrainNewtonOptions`、`SmallStrainNewtonResult`、`SmallStrainNewtonConvergenceError`、`resolve_load_factors` |
| `tests/material/test_j2_saturation.py` | 材料点验收（硬化、弹性、塑性一致性、静水、纯剪切、加载历史、一致切线有限差分、批处理、状态容器） |
| `tests/test_j2_structural.py` | 结构级验收（弹性极限回归、逐荷载步材料交接、切线有限差分、Newton 残差史、荷载步敏感性、状态完整性） |

`src/materials/__init__.py`、`src/assemble/__init__.py`、`src/solvers/__init__.py`
和 `src/postprocessing/fields.py` 已加入对应导出。

### 与原设计的偏差

1. **接口签名**：第 12 节的 `integrate(strain_increment, stress_n,
   eq_plastic_strain_n)` 被实现为**按积分点成批**的形式
   （`(n_points, 6)` 输入、`(n_points, 6, 6)` 切线输出），以保持“积分点状态用
   连续数组存储”的要求；单点测试使用 `integrate_point()`，
   诊断量使用 `integrate_with_diagnostics()`。
2. **目录名**：文档建议 `src/material/`，仓库既有约定为 `src/materials/`，
   因此新模块放在 `src/materials/j2_saturation.py`，未新建平行目录。
3. **平面应变**：`B` 矩阵的二维形式采用 `[11, 22, 12]`。装配层保留三维
   `6×6` 切线的主子块（Voigt 行 `(0, 1, 3)`），因此二维平面应变可直接使用
   同一材料类。
4. **收敛尺度**：位移控制荷载步的 dead load 为零，残差尺度取
   `max(1, ||f_ext||, ||f_int||)`（在每步第 0 次迭代固定），否则相对残差会被
   1 N 的参考量级污染。
5. **中心节点积分的 patch test**：`create_structured_box` + 中心胞节点积分
   在边界处因节点权重截断只满足到 O(h) 的均匀应变 patch test。因此结构级测试
   只验证与离散误差无关的**精确关系**（运动学算子、逐点材料交接、切线/内力
   一致性、残差容差、荷载步收敛、状态完整性），唯一与解析解对比的是弹性极限
   回归（此时切线为常量矩阵，离散系统被精确求解）。

### 单元测试规模

- `tests/material/test_j2_saturation.py`：25 项；
- `tests/test_j2_structural.py`：47 项。

两个模块共 72 项全部通过（2026-09-16）。仓库其余测试以
`PYTHONPATH=src venv/bin/python <test file>` 逐个执行验证，未出现与本次改动
相关的新增失败；`test_punch.py`、`test_twist_updated_lagrangian.py` 和
`test_cook_membrane_updated_lagrangian.py` 的失败源于既有 benchmark 侧
接口变化（`partition_error`、`penalty_constraints`、quadrature 校验），与
J2 模块无关。

运行方式（仓库根目录）：

```bash
venv/bin/python tests/material/test_j2_saturation.py
venv/bin/python tests/test_j2_structural.py
```

---

## 28. 为下一阶段大变形弹塑性预留的接口

本阶段虽然只做小变形，但接口应为下一阶段保留升级空间。

现在：

```python
material.integrate(
    strain_increment,
    state_n,
)
```

以后大变形可以升级为：

```python
material.integrate(
    kinematics,
    state_n,
)
```

其中 `kinematics` 可包含：

```text
F_n
F_np1
delta_F
D
W
```

因此求解器层应该只传递“材料所需运动学数据”，不应在 solver 中写死 J2 细节。

同理，`state_n / state_trial` 的概念必须保留，因为以后有限应变 J2 的状态可以从

\[
(\boldsymbol\sigma,\bar\varepsilon^p)
\]

升级为

\[
(\mathbf F^p,\bar\varepsilon^p)
\]

而不需要推倒全局 Newton 框架。

---

## 29. 最终开发路线结论

当前最合理的开发顺序是：

\[
\boxed{
\text{材料点 J2}
\rightarrow
\text{局部 Newton}
\rightarrow
\text{radial return}
\rightarrow
\text{consistent tangent}
\rightarrow
\text{state commit}
\rightarrow
\text{RKPM assembly}
\rightarrow
\text{global Newton}
}
\]

而不是直接从现有大变形 punch 算例开始修改。

小变形阶段完成后，程序应该已经具备三个可直接复用于大变形弹塑性的核心能力：

\[
\boxed{
\text{constitutive integration}
+
\text{history state management}
+
\text{algorithmic tangent assembly}
}
\]

下一阶段再在这个稳定基础上增加 Updated Lagrangian、大旋转客观性以及最终的有限应变 J2，而不重新设计材料—装配—求解器之间的接口。
