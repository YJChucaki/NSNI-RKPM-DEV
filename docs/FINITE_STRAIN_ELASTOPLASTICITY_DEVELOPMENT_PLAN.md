# 大变形弹塑性开发计划与接口规范

> 版本：1.1；编写日期：2026-09-18；状态更新：2026-09-20。
> 状态：Gauss V1/V2、空间装配和直接节点积分 NIRKPM 已实现；V3b-NS 的
> `ns-subcell-v1` 核心实现已接入并有专项回归；V4 的 Numba CPU 材料点、参考
> 弱式收缩和完整 Newton 等价路径已完成。Taichi 当前完成 CPU 材料点验证，CUDA
> 与全局稀疏装配性能仍待验收；F-bar 尚未实现。
> 使用对象：执行实现、测试、集成和审查任务的 agent。
> 目标：在现有 `src` 分层框架中实现可验证的有限应变 J2 弹塑性，并逐步接入空间装配、节点积分稳定化和性能后端。

当前实现位于 `src/materials/finite_strain_*`、`src/assemble/finite_strain_plasticity.py`、`src/solvers/finite_strain_plasticity.py` 和 `src/data_io/finite_strain_checkpoint.py`；空间适配器位于 `src/assemble/finite_strain_spatial.py`。`FiniteStrainNIRKPMAssembler` 复用同一材料更新和参考弱式，显式要求 `NodalIntegrationData`。材料点、参考/空间装配、Newton 状态回退、checkpoint、真实 RKPM 节点几何切线测试和最小 benchmark 已接通。

## 1. 执行结论与范围

现有代码分别具备有限变形超弹性与小应变 J2 弹塑性能力，但尚未连接成有限应变弹塑性求解链。开发采用新增有限应变分支、复用公共数据和求解基础设施的方式推进。

本计划冻结以下设计选择，执行 agent 不应自行换用不同应力度量、本构模型或状态定义：

1. 使用乘法分解 `F = Fe Fp`、各向同性对数弹性、关联 J2 流动和各向同性硬化。
2. 用参考构形塑性度量的逆 `Cp_inv = inv(Fp.T @ Fp)` 与等效塑性应变 `eqp` 保存历史。
3. 材料正式切线统一为 `dP_dF[i,A,j,B] = ∂P[i,A]/∂F[j,B]`，导数固定上一步已提交状态。
4. 先实现参考构形 `P–F` 装配，再实现与之等价的空间 Cauchy 装配；两者共用同一个材料更新。
5. 首个可交付版本使用背景网格 Gauss 积分、Python/NumPy、准静态隐式 Newton。
6. 先完成三维，再接二维平面应变。平面应力、轴对称、接触、损伤、软化、动力学和随动硬化属于后续范围。
7. F-bar、NSRKPM/NSRKPMDEV 稳定化和编译后端必须分别通过扩展验收，不能随 NIRKPM 自动宣称支持。

这里的对数弹性适用于弹性应变相对较小、总变形和塑性变形可较大的金属模型。它与现有 Neo-Hookean 弹性模型不同；不会在任意大弹性拉伸下与现有超弹性结果完全重合。本文不宣称该弹性势对任意变形都保持椭圆性。

### 1.1 交付等级

| 等级 | 可以宣称的能力 | 必须完成的任务 |
|---|---|---|
| V1 | 三维与二维平面应变、Gauss 积分、有限应变各向同性 J2、加载/卸载、失败回退及续算 | T0–T6 |
| V2 | 同一本构下参考与空间弱式一致，支持经过验证的状态相关外载 | T7 |
| V3b-NI | 直接节点积分 NIRKPM 有限应变弹塑性 | T8 的 NIRKPM 子任务 |
| V3a | 指定离散方案下的 F-bar 有限应变弹塑性 | T8 的 F-bar 子任务 |
| V3b-NS | NSRKPM/NSRKPMDEV 节点稳定化有限应变弹塑性 | `ns-subcell-v1` 核心已实现；工程级网格与性能验收待补 |
| V4 | 与 Python 基准一致的指定编译后端 | Numba CPU 已完成；Taichi CPU 材料点已验证，CUDA/全局性能待验收 |

V1 是有限应变弹塑性最小交付物；NIRKPM 使用同一离散弱式的直接节点积分。
当前 V3b-NS 已完成可审计的胞内独立历史核心，但更大工程网格、塑性区演化和
性能数据仍属于后续验收。不得用 NIRKPM 或 Gauss 结果替代稳定化能力的验收。

## 2. 当前仓库依据与复用边界

以下路径是制定计划时检查过的实际源码；开工时应重新检查工作区变更。

| 当前模块 | 已有能力 | 本计划的使用方式 |
|---|---|---|
| [`core/model.py`](../src/core/model.py) | `ComputationalModel`，节点保存参考坐标 | 直接复用，不在 Newton 中改写 `nodes` |
| [`approximation/meshfree/geometry.py`](../src/approximation/meshfree/geometry.py) | `RkpmApproximationData`，支撑域、形函数值和导数 | 在参考积分点计算并固定，保留点序 |
| [`integration/quadrature.py`](../src/integration/quadrature.py) | `QuadratureData`、积分点与近似匹配检查 | 直接复用；状态长度跟随积分点数 |
| [`preprocessing/gauss_integration.py`](../src/preprocessing/gauss_integration.py) | 背景网格 Gauss 数据 | 用于 V1；四面体规则目前限 1/2 阶，不能假设任意阶数可用 |
| [`materials/j2_saturation.py`](../src/materials/j2_saturation.py) | 小应变饱和硬化、局部返回映射和算法切线 | 参考标量硬化公式及验证方法；不继承或冒充有限应变材料 |
| [`materials/j2_linear.py`](../src/materials/j2_linear.py) | 小应变理想塑性和线性硬化 | 参考特例；不据其文档推断所有装配器都接受该类型 |
| [`assemble/small_strain_plasticity.py`](../src/assemble/small_strain_plasticity.py) | `B Δu`、`Bᵀ C_alg B`、试算状态 | 参考状态传递；不能作为有限应变公式直接使用 |
| [`solvers/small_strain_plasticity.py`](../src/solvers/small_strain_plasticity.py) | 从固定 `state_n` 试算，收敛后提交 | 参考状态生命周期；重写必要的异常和续算语义 |
| [`formulations/updated_lagrangian/kinematics.py`](../src/formulations/updated_lagrangian/kinematics.py) | 总 `F` 与当前梯度 | 参考数学约定；新基准不依赖 Hessian |
| [`assemble/updated_lagrangian.py`](../src/assemble/updated_lagrangian.py) | Neo-Hookean 空间残量、切线、Taylor 稳定化、F-bar | T8 的对照实现，不原样接入现有 J2 |
| `assemble/finite_strain_spatial.py` | 有限应变 J2 的空间 Cauchy 残量和切线 | T7 已实现；与参考 `P-F` 装配逐步对照 |
| [`solvers/constraints.py`](../src/solvers/constraints.py) | `NonlinearConstraintHandler` | 直接复用约束残量、切线、自由度缩减和更新 |
| [`solvers/linear.py`](../src/solvers/linear.py) | `AlgebraicSystem`、`LinearSystemSolver` | 默认复用通用稀疏直接求解，不假设切线正定 |

现有架构边界以 [`PROGRAM_ARCHITECTURE.md`](PROGRAM_ARCHITECTURE.md) 和 [`SOURCE_LAYOUT.md`](SOURCE_LAYOUT.md) 为准。保持已有 TL/UL 超弹性分支隔离，新分支不通过修改旧材料的返回值来插入塑性。

当前 `.codegraph/` 的查询未能定位重构后的部分 `src` 文件，仍返回旧 `common/` 路径。执行 agent 应先按仓库要求尝试 CodeGraph；若索引没有当前文件，使用磁盘源码核实，不根据旧索引断言功能缺失，也不未经要求重建索引。

## 3. 统一数学和数组约定

### 3.1 构形与自由度

- `X`：初始参考坐标；`x = X + u_h(X)`：当前坐标。
- `d[I,i]`：RKPM 位移系数，形状 `(num_nodes, dim)`；全局自由度 `dim*I+i`。
- `u_h(X) = Σ_I φ_I(X) d_I`。一般 RKPM 非插值，`d_I` 不等于节点物理位移。
- `G[I,A] = ∂φ_I/∂X_A`：参考梯度；`g = G @ inv(F)`：当前梯度。
- `F[i,A] = δ[i,A] + Σ_I d[I,i] G[I,A]`；`J = det(F) > 0`。
- Gauss 权重 `w0` 始终代表 `dV0`；当前权重为 `J*w0`。不得重复乘 `J`。
- `i,j` 为当前空间指标，`A,B` 为参考指标，全部按 0-based NumPy 顺序实现。
- `float64` 是基准精度；所有物理参数必须使用统一单位，基准算例固定为 mm–N–MPa。

二维平面应变由 `F[:2,:2]` 嵌入三维，`F[2,2]=1`，其余跨面分量为零；材料始终做完整三维更新。`σ33`、塑性厚度方向响应必须保留，不能仅对二维偏应力做返回映射。

### 3.2 应力和切线

| 名称 | 定义 | 数组形状（批量前缀省略） |
|---|---|---|
| `kirchhoff` | `τ` | `(3,3)` |
| `cauchy` | `σ = τ/J` | `(3,3)` |
| `first_piola` | `P = τ @ F^(-T)` | `(3,3)` |
| `dP_dF` | `A[i,A,j,B]`，固定 `state_n` 对完整离散更新求导 | `(3,3,3,3)` |
| `elastic_energy_density` | 每单位参考体积的弹性储能 | 标量 |

`P` 通常不对称，`dP_dF` 不得压成 6×6。若内部临时转为 9×9，规定行索引 `3*i+A`、列索引 `3*j+B`，使用 C-order reshape。

核心材料和装配使用完整张量；只有现有后处理适配器使用 Voigt `[11,22,33,12,23,13]`。应变工程剪切约定只在明确的转换边界使用，不能施加到 `F` 或 `P`。

### 3.3 参考与空间弱式

V1 正式装配定义为：

```text
f_int[I,i] = Σ_q w0[q] P[q,i,A] G[q,I,A]
K[I,i,J,j] = Σ_q w0[q] G[q,I,A] dP_dF[q,i,A,j,B] G[q,J,B]
R = f_int - f_ext
```

这里完整的 `dP_dF` 已包含应力变换产生的几何项，不得再叠加现有 UL/TL 的 `K_geo`。应通过独立空间形式验证它包含的几何效应，不能因为没有单独命名的 `K_geo` 就认为缺失。

T7 的空间残量为 `Σ_q w0 J σ[i,j] g[I,j]`。它与以上公式逐积分点等价；两者必须使用同一个 `F`、同一个历史状态和同一组参考积分数据。

## 4. 冻结的 V1 本构模型

### 4.1 状态和弹性势

```text
F = Fe Fp
Cp = Fp.T @ Fp
Cp_inv = inv(Cp)
be = F @ Cp_inv @ F.T
ee = 0.5 * log(be)
ψe = G * dev(ee):dev(ee) + 0.5*K*tr(ee)^2
τ = 2*G*dev(ee) + K*tr(ee)*I
```

`Cp_inv` 为对称正定、行列式为 1 的三维张量。初始状态为 `Cp_inv=I, eqp=0`。

该状态表示适用于本计划的各向同性弹性与各向同性硬化，不需要恢复唯一的 `Fp` 或塑性旋转。后续各向异性、晶体塑性、随动硬化不能直接宣称此状态已足够，必须重新定义其内部变量与客观变换。

### 4.2 硬化规律和屈服应力度量

```text
σy(α) = σy0 + Hlin*α + Q*(1 - exp(-b*α))
H(α)  = Hlin + Q*b*exp(-b*α)
qτ     = sqrt(1.5 * dev(τ):dev(τ))
f      = qτ - σy(α)
```

参数约束：`E>0`，`-1<ν<0.5`，`σy0>0`，`Hlin,Q,b>=0`，且均有限。`G=E/[2(1+ν)]`，`K=E/[3(1-2ν)]`。

对照现有饱和硬化参数时 `Q = saturation_stress - initial_yield_stress`；本阶段要求 `Q>=0`，不接受隐含软化。`Q=0` 为线性硬化，`Q=Hlin=0` 为理想塑性，`b=0` 时饱和项恒为零。

**屈服函数采用 Kirchhoff 等效应力 `qτ`。** 后处理通常输出 Cauchy 等效应力 `qσ=qτ/J`，两者必须分别命名。把同一套参数与商业软件比较前，必须核对其屈服应力度量及弹性势；不能要求任意大体积变形下 `qσ=σy`。

### 4.3 单个积分点的离散更新

输入为当前试算总变形梯度 `F_trial` 与上一个收敛步的 `Cp_inv_n, α_n`。

1. 校验输入形状、有限性、`J>J_min`、状态正定性和塑性体积约束。
2. 弹性预测：

   ```text
   be_trial = F_trial @ Cp_inv_n @ F_trial.T
   ee_trial = 0.5 * log(be_trial)
   s_trial = 2*G*dev(ee_trial)
   q_trial = sqrt(1.5*s_trial:s_trial)
   p_tau = K*tr(ee_trial)
   f_trial = q_trial - σy(α_n)
   ```

3. 若 `f_trial <= yield_tolerance*max(σy(α_n),σy0)`：保持 `Cp_inv_n, α_n` 不变；返回弹性应力和该分支切线。
4. 否则求唯一非负根：

   ```text
   r(Δγ) = q_trial - 3*G*Δγ - σy(α_n+Δγ) = 0
   r'(Δγ) = -3*G - H(α_n+Δγ)
   ```

   `Q=0` 可直接计算 `Δγ=f_trial/(3G+Hlin)`；一般情况使用有界 Newton，区间为 `[0, f_trial/(3G)]`，越界时二分。局部残差条件为 `|r| <= local_tolerance*max(q_trial,σy0)`。局部不收敛必须报告，不能返回最后一次未收敛状态。

5. 返回与内部变量更新：

   ```text
   n = 1.5*s_trial/q_trial
   α_trial = α_n + Δγ
   ee_new = ee_trial - Δγ*n
   be_new = exp(2*ee_new)
   Cp_inv_trial = inv(F_trial) @ be_new @ inv(F_trial).T
   τ = p_tau*I + (1 - 3*G*Δγ/q_trial)*s_trial
   σ = τ/J
   P = τ @ inv(F_trial).T
   ```

6. 检查屈服一致性、`α_trial>=α_n`、`Cp_inv_trial` 对称正定及 `det(Cp_inv_trial)≈1`，返回独立的试算状态。

矩阵 `log/exp` 采用对称张量特征分解。可做舍入级对称化，但不得用大幅截断特征值或强制行列式归一掩盖积分失败。若引入归一化，必须在文档中记录扰动量并将它纳入切线一致性验证；V1 默认不做此修复。

### 4.4 一致切线的实现约定

正式实现对上述**完整离散返回映射**求导，固定 `Cp_inv_n, α_n`，包含 `Δγ` 的隐式导数。禁止对已提交后的 `state_trial` 再求“弹性导数”充当塑性切线。

对任意 `δF`：

```text
δbe_trial = δF @ Cp_inv_n @ F.T + F @ Cp_inv_n @ δF.T
δee_trial = 0.5 * Dlog(be_trial)[δbe_trial]
δP = δτ @ F^(-T) - τ @ F^(-T) @ δF.T @ F^(-T)
```

矩阵对数的 Fréchet 导数在 `be_trial = V diag(λa) V.T` 的特征系中计算：

```text
Dlog(be)[H] = V @ (L ⊙ (V.T @ H @ V)) @ V.T
Laa = 1/λa
Lab = (log(λa)-log(λb))/(λa-λb), a != b
```

相近或重复特征值使用连续极限及稳定的 divided-difference 计算，不能直接除以接近零的特征值差，也不能依赖特征向量在扰动下保持连续。

弹性分支 `δτ=K tr(δee_trial)I+2G dev(δee_trial)`。塑性分支令 `β=1-3GΔγ/q_trial`，使用：

```text
δτ = K*tr(δee_trial)*I + 2*G*β*dev(δee_trial)
     - 4*G^2 * [1/(3*G+H(α_trial)) - Δγ/q_trial]
       * n * (n:δee_trial)
```

逐个施加九个 `δF[j,B]=1` 基方向，得到 `dP_dF[:,:,j,B]`。这里 `∂τ/∂ee_trial` 只是链式求导中间量，不可直接作为空间应变率切线。

中心差分 `P(F±h δF, state_n)` 只用于独立验证，或明确标记的开发诊断模式；V1 正式 Newton 必须接入经过验证的解析方向导数。屈服切换点不要求普通中心差分二阶收敛，应改用同分支单边检查并记录分支。

## 5. 新增文件与模块依赖

```text
src/
  materials/
    finite_strain_contracts.py           # 新状态、响应、协议和局部异常
    finite_strain_j2.py                  # Hencky + 乘法 J2 更新与切线
    _symmetric_tensor_functions.py      # 对称张量 log/exp 和 Dlog（内部辅助）
  formulations/finite_strain/
    __init__.py
    kinematics.py                       # 总 F、平面应变嵌入与场重构
  assemble/
    finite_strain_plasticity.py          # V1 参考 P–F 装配
    finite_strain_spatial.py             # T7 空间装配，不修改旧超弹性类语义
  solvers/
    finite_strain_plasticity.py          # 路径参数、Newton、回退与提交
  postprocessing/
    finite_strain_plasticity.py          # 只读应力/塑性量和物理位移恢复
  data_io/
    finite_strain_checkpoint.py          # checkpoint 与元数据校验
tests/
  material/test_finite_strain_j2.py       # 材料与状态合同
  test_finite_strain_assembly.py
  test_finite_strain_solver.py
  test_finite_strain_checkpoint.py
  test_finite_strain_assembly.py          # V1 reference + T7 spatial equivalence
benchmark/finite_strain_plasticity/
  main/                                 # 参数与执行入口
  plot/                                 # 只读结果绘图
  result/                               # 不覆盖历史结果
  reference/                            # 解析数据/外部参考及其来源
  README.md
docs/
  FINITE_STRAIN_ELASTOPLASTICITY_DERIVATION.md  # T1 推导与约定复核
  FINITE_STRAIN_ELASTOPLASTICITY_VALIDATION.md # T6 实测验收报告
```

依赖方向：`core/approximation/integration → assemble → solvers`；`materials` 只依赖 NumPy、内部数学辅助及必要的通用张量工具。材料不得导入模型、积分规则、RKPM、装配、边界条件或求解器。

新模块使用当前项目的顶层包导入，例如 `from materials.finite_strain_j2 import FiniteStrainJ2Hencky`，不引入 `from src...`。各包 `__init__.py` 的公开导出由集成任务统一修改。V1 不新建一套网格类、线性求解器或通用插件系统。

## 6. 必须实现的接口合同

以下签名为开发合同示意。执行 agent 应将未注明可选的成员全部落地，不得将 stub 或 `NotImplementedError` 计为任务完成。

### 6.1 材料状态

```python
@dataclass(frozen=True)
class FiniteStrainJ2State:
    plastic_metric_inverse: np.ndarray  # (Q,3,3), Cp_inv
    equivalent_plastic_strain: np.ndarray  # (Q,), α

    @property
    def point_count(self) -> int: ...

    @classmethod
    def virgin(cls, point_count: int) -> "FiniteStrainJ2State": ...

    def copy(self) -> "FiniteStrainJ2State": ...

    def take(self, point_ids: np.ndarray) -> "FiniteStrainJ2State": ...

    def with_points(self, point_ids: np.ndarray,
                    replacement: "FiniteStrainJ2State"
                    ) -> "FiniteStrainJ2State": ...
```

合同：

- `Q` 是全部积分点数，不是节点数，也不是有效积分点数。
- 所有构造、复制、切片和替换均独立拥有数组；不得保留输入的可写 view。
- `frozen=True` 不能保护 NumPy 数组；构造后设置数组只读，状态更新只能创建新对象。
- `with_points` 返回完整新状态；非活动积分点保持原值，禁止原位写入历史。
- 不在此状态存应力或总 `F`；它们是运动学/响应量。checkpoint 另外保存重启所需的数据。
- 不允许从小应变 `J2State(stress,eqp)` 自动猜测 `Cp_inv`。初始残余应力导入需单独初始化设计。

### 6.2 材料输入、输出与协议

```python
@dataclass(frozen=True)
class FiniteStrainObservedFields:
    elastic_left_cauchy_green: np.ndarray    # (Q,3,3), be
    elastic_log_strain: np.ndarray           # (Q,3,3), ee
    first_piola: np.ndarray                  # (Q,3,3)
    kirchhoff: np.ndarray                    # (Q,3,3)
    cauchy: np.ndarray                       # (Q,3,3)
    jacobian: np.ndarray                     # (Q,)
    elastic_energy_density: np.ndarray       # (Q,)
    equivalent_kirchhoff_stress: np.ndarray   # (Q,), qτ
    equivalent_cauchy_stress: np.ndarray      # (Q,), qσ

@dataclass(frozen=True)
class FiniteStrainMaterialResponse:
    first_piola: np.ndarray                # (Q,3,3)
    kirchhoff: np.ndarray                  # (Q,3,3)
    cauchy: np.ndarray                     # (Q,3,3)
    dP_dF: np.ndarray | None               # (Q,3,3,3,3)
    state_trial: FiniteStrainJ2State
    jacobian: np.ndarray                   # (Q,)
    elastic_energy_density: np.ndarray     # (Q,), per reference volume
    plastic_increment: np.ndarray         # (Q,), Δγ
    yielded_this_update: np.ndarray        # (Q,), bool
    local_iterations: np.ndarray           # (Q,), int

class FiniteStrainJ2Material(Protocol):
    def initial_state(self, point_count: int) -> FiniteStrainJ2State: ...

    def integrate(self, deformation_gradients: np.ndarray,
                  state_n: FiniteStrainJ2State, *, need_tangent: bool = True
                  ) -> FiniteStrainMaterialResponse: ...

    def observe(self, deformation_gradients: np.ndarray,
                state: FiniteStrainJ2State) -> "FiniteStrainObservedFields": ...

class FiniteStrainJ2Hencky:
    def __init__(self, *, young_modulus: float, poisson_ratio: float,
                 initial_yield_stress: float, linear_hardening: float = 0.0,
                 saturation_increment: float = 0.0,
                 saturation_rate: float = 0.0,
                 yield_tolerance: float = 1e-10,
                 local_tolerance: float = 1e-12,
                 local_max_iterations: int = 30,
                 minimum_jacobian: float = 1e-12): ...
```

`integrate` 的 `Q` 可为传入的活动点批量长度，必须与 `state_n.point_count` 一致；单点测试通过 `Q=1` 调用同一个公共接口。内部可以有单点核，但不另外暴露语义不一致的单点状态类型。

`need_tangent=False` 仍做完整返回映射，返回与 `True` 相同的应力、试算状态和诊断，仅 `dP_dF=None`。严禁因为不需要切线而绕过塑性更新。

`observe` 只由 `F` 和给定 `Cp_inv,eqp` 重构 `be,ee,τ,σ,P,J,ψe,qτ,qσ`，不再执行返回映射，不改变历史。其 `FiniteStrainObservedFields` 对应上述字段，数组均以 `(Q,...)` 为前缀。重启一致性检查和后处理用它；不能将其“冻结塑性变量”导数冒充 `integrate` 的算法切线。

V1 协议只承诺这一族有限应变 J2 状态，不提前设计可容纳所有材料的异构容器。不得通过继承 `J2SaturationPlasticity` 绕过旧装配器的 `isinstance` 检查。

### 6.3 运动学与装配接口

```python
def deformation_gradients(coefficients: np.ndarray, supports,
                          reference_gradients, *, dimension: int
                          ) -> np.ndarray:
    """返回所有给定积分点的 (Q,3,3) 总 F，不需要 Hessian。"""

@dataclass(frozen=True)
class FiniteStrainAssemblyResult:
    internal_force: np.ndarray               # (ndof,)
    tangent: csr_matrix | None               # (ndof,ndof)
    state_trial: FiniteStrainJ2State          # 完整 Q 点状态
    active_point_ids: np.ndarray             # (Qa,)
    deformation_gradients: np.ndarray        # (Qa,3,3)
    material_response: FiniteStrainMaterialResponse  # 活动点，按 ids 对齐
    minimum_jacobian: float
    elastic_energy: float                    # Σ_active w0*ψe

class FiniteStrainPlasticityRKPMAssembler:
    def __init__(self, model: ComputationalModel,
                 approximation: RkpmApproximationData,
                 material: FiniteStrainJ2Material): ...

    # 属性：num_nodes, dimension, num_dofs, integration_point_count,
    #       quadrature, active_point_ids
    def initial_state(self) -> FiniteStrainJ2State: ...

    def assemble(self, coefficients: np.ndarray,
                 state_n: FiniteStrainJ2State, *, need_tangent: bool = True
                 ) -> FiniteStrainAssemblyResult: ...
```

装配合同：

1. `coefficients` 是总位移系数，不是 Newton 修正量，也不是荷载步位移增量。
2. 构造时调用 `resolve_quadrature` 与 `validate_quadrature_evaluation`；`gradients` 必须是参考构形导数。
3. V1 构造器明确拒绝节点积分；不默默把未稳定化的节点积分当作正式支持。后续扩展再提供显式积分/稳定化配置。
4. 只对活动积分点调用 `material.integrate(F_active, state_n.take(active))`，再用 `with_points` 形成完整 `state_trial`。
5. 装配器仅生成内部力与内部切线，外载和约束由 solver 组合，避免现有路径中模型体力与外部载荷重复相加。
6. `model.loads` 不在此处自动施加；算例通过已有体力积分等工具构造完整 `external_load`。应用初始化时必须校验所有声明载荷均已映射。
7. V1 返回的稀疏矩阵和响应数组拥有独立存储，后续装配不能覆盖上次结果。若性能版改为缓存复用，必须另行公开生命周期规则并维护 snapshot 语义。
8. 二维装配仅选 `i,A,j,B∈{0,1}`，状态与材料响应仍为三维。不得取错误的 6×6 主块替代四阶 `dP_dF`。

### 6.4 外载、路径参数和边界条件

```python
@dataclass(frozen=True)
class FiniteStrainExternalLoad:
    force: np.ndarray                         # (ndof,), 全部外载
    tangent: csr_matrix | None                 # ∂f_ext/∂d

ExternalLoad = Callable[
    [np.ndarray, float, bool], FiniteStrainExternalLoad
]  # (coefficients, path_parameter, need_tangent)
```

使用严格递增的伪时间/路径参数 `s` 表示过程，而不把 `s` 等同于载荷幅值。规定 `s∈[0,1]`，加载、卸载、反向加载均通过 `a(s)` 或位移回调实现。自适应切步在 `s` 上插值，保持原路径的转折点。

- V1 提供 dead-load 工厂：`f_ext=a(s)*f_ref`，其导数为显式零稀疏矩阵。`need_tangent=True` 时返回 `None` 视为合同错误。
- T7 才开放 follower load；必须提供对当前位移系数的导数，Newton 和线搜索在同一试算状态重新计算。
- 约束使用 `NonlinearConstraintHandler`。直接数组值解释为绝对值；需要随路径变化时传回调，solver 不再暗中乘 `s`。
- RKPM 物理 Dirichlet 条件应采用现有基于形函数的罚约束等合适方式。直接锁定位移系数只用于有明确证明的系数约束或仿射复现测试。
- 内力、外力、罚力的符号固定为 `R=f_int-f_ext+R_penalty`；切线为 `K=K_int-K_ext+K_penalty`。
- 罚参数由算例设定并做敏感性分析，不能成为调平错误切线的自由参数。

### 6.5 求解器与 checkpoint

```python
@dataclass(frozen=True)
class FiniteStrainCommittedStep:
    path_parameter: float
    coefficients: np.ndarray                 # (num_nodes,dim)
    state: FiniteStrainJ2State                # 全部积分点
    active_point_ids: np.ndarray
    deformation_gradients: np.ndarray        # (Qa,3,3), 总 F
    cauchy: np.ndarray                        # (Qa,3,3), 提交时输出
    plastic_increment: np.ndarray            # (Qa,), 本接受步 Δγ
    physical_residual: np.ndarray             # f_int-f_ext，未加罚项
    constraint_residual: np.ndarray           # R_penalty，含零情况

class FiniteStrainNewtonSolver:
    def __init__(self, assembler, *, constraints: NonlinearConstraintHandler,
                 external_load: ExternalLoad,
                 options: "FiniteStrainNewtonOptions",
                 linear_solver=None, iteration_callback=None,
                 accepted_step_callback=None): ...

    def solve(self, path_points: np.ndarray, *,
              initial_step: FiniteStrainCommittedStep | None = None
              ) -> "FiniteStrainNewtonResult": ...
```

`path_points` 是必须访问的严格递增目标点，不包括初始点；内部可插入切分点，不能跨过路径转折。`initial_step=None` 表示 `s=0,d=0,Cp_inv=I,eqp=0`，要求零载与约束相容，否则报初始化错误。预加载、非零位移初态必须显式提供经过验证的 `initial_step`。

`FiniteStrainNewtonResult` 至少包含最终 `committed_step`、包含初始步及全部接受步的 `accepted_steps`、全部 `iterations` 和 `rejected_attempts`。性能阶段可增加关闭完整历史的选项，V1 优先保证可审计性。

提交步中的所有数组同样独立拥有且只读；初始步 `plastic_increment=0`，后续按该步已接受的材料响应保存。回调签名冻结为 `iteration_callback(record: FiniteStrainNewtonIteration) -> None` 和 `accepted_step_callback(step: FiniteStrainCommittedStep) -> None`，只接收快照。迭代记录至少含 `attempt_id, accepted_step_index, path_parameter, iteration, residual_norm, relative_residual, increment_norm, line_search_length, minimum_jacobian, plastic_point_count, maximum_local_iterations`；失败尝试记录含 `base_path_parameter, attempted_path_parameter, cutback_count, reason`。运行中可以产生重复目标路径值的失败尝试，不能用路径值作为唯一主键。

`FiniteStrainNewtonOptions` 必须显式传入，建议基准值如下；应验证有限性和有效范围：

| 配置 | 建议初值 | 语义 |
|---|---:|---|
| `maximum_iterations` | 30 | 每个尝试步的 Newton 上限 |
| `residual_relative_tolerance` | `1e-8` | 相对残差容差 |
| `residual_absolute_tolerance` | `1e-10` | 力单位下绝对容差 |
| `force_scale` | 算例指定，例如 1 N | 禁止直接无单位地使用常数 1 |
| `line_search_reduction` | 0.5 | Armijo 回溯比例 |
| `armijo_coefficient` | `1e-4` | 基于自由残差范数的下降条件 |
| `minimum_line_search_length` | `1e-6` | 线搜索下限 |
| `cutback_factor` | 0.5 | 失败步在 `s` 上缩小 |
| `minimum_path_increment` | `1e-6` | 自适应路径步长下限 |
| `maximum_cutbacks` | 12 | 一个请求区间内允许的连续切步次数 |

V1 只做失败切步，不做自动放大步长；成功后再尝试达到原目标点。求解器提供无歧义的状态接口后，才考虑复用/提取旧 Newton 的公共代码。

## 7. Newton、线搜索和失败处理规则

每个尝试步必须从上一个已提交快照开始：

```text
base = last_committed_step
target_s = next_requested_or_cutback_point
d_trial = copy(base.coefficients)
apply_absolute_prescribed_values(d_trial, target_s)

repeat Newton:
    internal = assemble(d_trial, base.state)
    external = external_load(d_trial, target_s, need_tangent)
    R = internal.force - external.force + penalty_residual
    if converged:
        commit d_trial + internal.state_trial together
        emit accepted_step_callback once
        leave attempt
    K = internal.tangent - external.tangent + penalty_tangent
    solve reduced K Δd = -R_free
    for each line-search candidate:
        candidate = constraints.update(d_trial, Δd, length, target_s)
        evaluate candidate FROM base.state
        accept candidate only if admissible and Armijo passes
    if no acceptable candidate: fail this attempt

on recoverable attempt failure:
    discard all trial fields
    restore base as a whole
    reduce target_s-base.s
    retry or raise convergence error retaining base
```

关键要求：

- Newton 修正和线搜索候选都从同一个 `base.state` 积分；上一迭代的试算状态不能成为下一次材料输入。
- 接受线搜索候选只更新迭代位置，不提交塑性历史。只有整个荷载步达到平衡才提交。
- 位移、`Cp_inv`、`eqp`、路径参数及输出场应原子提交，失败时全部回到同一快照。
- 采用步内固定尺度 `Fref=max(force_scale,||f_ext_free||,||f_int_free||)`，在初始试算确定；判据为 `||R_free|| <= atol + rtol*Fref`。罚约束满足程度另行报告。
- 位移增量小只能作为停滞诊断，不能覆盖未满足的平衡残差条件。
- 塑性耗散问题的线搜索使用残差，不把弹性储能当作全系统势能下降目标。
- 反力必须说明含义：直接约束的系数广义反力取物理残差约束分量；罚约束的施加力是罚残量的相反数。物理边界合力应由实际约束/边界离散还原，不能把所有残差直接相加。

异常分类必须在 `finite_strain_contracts.py` 冻结：

| 异常 | 触发条件 | 处理 |
|---|---|---|
| `InvalidDeformationError` | 试算 `J` 非正/低于下限、试算弹性张量不可用 | 候选线搜索缩短；仍失败则全局切步 |
| `FiniteStrainMaterialIntegrationError` | 局部返回映射未收敛或试算不变量失效 | 回退并切步，记录点号与局部残差 |
| `InvalidMaterialStateError` | 已提交状态损坏、维度错误、非正定或非法 `eqp` | 立即报错，不能用切步掩盖输入错误 |
| `FiniteStrainNewtonConvergenceError` | 全局迭代/线搜索/切步预算耗尽，或线性系统持续失败 | 保留最后成功 checkpoint 和完整失败诊断 |

形状/协议错误使用 `ValueError/TypeError`，不纳入可恢复失败。不要宽泛捕获所有异常继续计算。错误信息至少包含活动批量点号与全局积分点号映射、`s`、Newton 次数、`J`、局部残差和原因。

正式基准不启用材料内部自适应子步。后续若加入子步，必须对全部子步复合映射求一致切线；最后一个子步的切线不能代表整个荷载步。

## 8. 重启、后处理与输出合同

`finite_strain_checkpoint.py` 使用 NPZ 保存数组、JSON 保存元数据，`schema_version=1`，不使用 pickle。保存/读取操作属于 I/O 层，不在材料中执行。

```python
def save_checkpoint(path: Path, step: FiniteStrainCommittedStep, *,
                    metadata: dict) -> None: ...

def load_checkpoint(path: Path, *, expected_metadata: dict
                    ) -> FiniteStrainCommittedStep: ...
```

`path` 是 `.npz` 文件，JSON 使用相同 stem；先写临时文件再替换，JSON 记录 NPZ 内容哈希，读取时拒绝不匹配的文件对。`load_checkpoint` 校验格式和元数据；模型重建后的运动学/应力复核由应用启动流程在调用 `solve` 前完成。

必须保存：`s`、总系数、全积分点 `Cp_inv,eqp`、活动点号、活动点总 `F`、已提交 Cauchy 应力，以及与以下内容对应的签名/哈希：参考坐标、积分点坐标/顺序/权重/活动集、近似支撑及值/梯度、材料模型标识和参数、单位制、约束与载荷路径配置。回调不能序列化为 Python 对象；由算例重建并校验其可序列化配置及版本标识。

重启必须验证点序、参数和模型一致性，并重新由系数计算 `F`、由 `observe` 核对响应。单独保存 VTK 或末步位移不构成可续算 checkpoint。若网格或积分点改变，必须另行实现历史变量转移，不能按数组长度凑合恢复。

输出至少包含：

- 节点/采样点参考与当前坐标、插值后的物理位移；明确区分原始 RKPM 系数。
- 积分点 `σ`、`qσ`、`qτ`、`eqp`、本步 `Δγ`、`J`、`det(Cp_inv)`、弹性储能密度。
- 路径曲线：`s`、载荷/位移幅值、实际边界反力、自由残差、罚约束误差、接受步长、切步次数。
- 元数据：本构名称、屈服应力度量、积分规则、稳定化设置、材料参数、软件版本/提交及命令。

Gauss 积分点场首先按原点序保存 NPZ，VTK 可导出积分点点云；不得直接将 `Qa` 点应力当作 `num_nodes` 点数据。可视化插值或投影须注明方法，且结果不得写回材料历史。新增塑性压力输出统一为三维 `p=-tr(σ)/3`，平面应变也包含 `σ33`。

## 9. 后续空间装配、F-bar 与 NSNI 稳定化

### 9.1 T7：空间装配适配

新增 `FiniteStrainSpatialRKPMAssembler`，对外与 V1 装配器合同一致。使用材料的 `P,dP_dF` 推导空间响应，避免重新编写一套塑性更新：

```text
σ = P @ F.T / J
L = δF @ inv(F)
δP = dP_dF : δF
δσ = (δP @ F.T + P @ δF.T)/J - tr(L)*σ
δg = -g @ L
δJ = J*tr(L)
δf_int = w0 * [δJ*(σ@g) + J*(δσ@g) + J*(σ@δg)]
```

最后一行按每个测试形函数的梯度列向量理解，实现时保持 `g[I,j]` 指标约定。不再额外加入 Jaumann 修正或从旧 `dS/dE` 拼接材料切线。

验收要求：任意合法且包含塑性历史的状态，两个装配器的内力、切线、试算状态和求解轨迹一致。当前形函数梯度通过推前获得，参考邻域与积分点不重建；真正重网格/重邻域的 updated-reference 方法需要独立的历史转移方案。

### 9.2 T8a：F-bar

塑性流动近似不可压缩可能导致位移离散锁死，即使初始弹性 `ν` 并不接近 0.5。因此 V1 对网格/积分敏感性负责，但不宣称已解决塑性体积锁死。

复用现有 `FBarDomainSet` 的几何数据前，必须形成独立推导并决定：投影作用于哪个 `J`、采用哪套离散弱式、材料从 `F` 还是 `Fbar` 更新、历史变量的定义，以及投影跨积分点耦合的切线。不同 F-bar/B-bar 变体不能混用。

不得只修改 `J`、压力或材料输入 `Fbar`，同时沿用未经链式求导的原 `dP_dF`。全局差分必须覆盖投影域内所有受影响自由度和塑性点。

V3a 门槛：均匀变形下恢复基准；弹性和塑性状态的非局部切线通过差分；压力/反力随加密稳定；无额外零能模态；有明确的体积锁死对照算例。

### 9.3 T8b：NSRKPM/NSRKPMDEV 的塑性稳定化

NIRKPM 不含 Taylor 稳定项，其有限应变塑性形式直接在节点控制体上计算 V1 的 `P-F` 弱式。当前 `FiniteStrainNIRKPMAssembler` 已实现该路径，要求近似数据在节点积分点求值，并保持每个活动节点独立的提交/试算历史。真实二维 RKPM 仿射场、塑性全局切线、Newton 路径和 checkpoint 续算已有专项测试。

当前代码提供 `FiniteStrainNSRKPMAssembler` 和
`FiniteStrainNSRKPMDEVAssembler` 的 `ns-subcell-v1` 实现：固定节点胞矩的
moment-matched Taylor 子点、每子点独立历史、解析材料切线，以及完整/等容通道
均已接通。二维/三维再现、方向切线、状态安全、通道差异和非比例加载已有专项
回归；更大工程网格、塑性区演化和性能数据仍待补充。

现有 UL 稳定化用 `S_,a = (dS/dE):E_,a` 和 `dD/dE`，依赖超弹性无历史响应。塑性下固定一个时间步的材料映射是 `P(F,z_n)`，空间上 `z_n(X)` 通常不均匀，因此：

```text
∂P/∂X_a = (∂P/∂F):F_,a + (∂P/∂z_n)·z_n_,a
```

这里包含历史梯度项；对位移做算法切线时又要对该离散稳定化整体线性化。不能简单用 `C_alg` 替换旧弹性 `D`，也不能认为对 `F` 做差分就补足了状态的空间梯度。

已完成的设计与实现包括：

1. 已写清胞内历史场重构规则、取样点状态归属及随加载的提交方式。
2. 已选择胞内独立子积分点状态方案，并记录在 `docs/FINITE_STRAIN_NS_DESIGN.md`。
3. 已明确等容/体积稳定化通道与塑性应力/耗散的关系，未复用旧材料的 `tangent_iso`。
4. 已接入解析材料切线和塑性切换分支处理；未把数值平滑后的模型当作原模型。
5. 刚体/仿射再现、方向切线、状态安全和通道差异已验证；塑性区演化、空间加密和
   工程级零能模态/性能数据仍待补充。

剩余验收完成前，能力表应标明“V3b-NS 核心已实现，工程级验证待补”；不得通过
将稳定化系数设为零来替代验收。

### 9.4 T9：编译后端

Python 基准通过后已接入 Numba/Taichi。对同一 `F,state_n` 的应力、状态、切线、
局部残差、分支和失败状态比较已覆盖 Numba；完整加载/卸载轨迹与拒绝候选后的
状态一致性也已覆盖 Numba 装配路径。Taichi 当前完成 CPU 材料点应力、状态和切线
验证，CUDA 和全局稀疏 scatter 性能仍待验收。

有限应变编译内核位于 `materials.finite_strain_j2_numba`、
`materials.finite_strain_j2_taichi` 和对应 `assemble` 入口，不复用无历史
Neo-Hookean 内核。并行工作线程只能写自己的 trial 缓冲；committed 缓冲只读，
由全局求解器统一提交。性能报告要包含编译预热和稳态耗时，不能牺牲容差或删掉
状态检查后比较。

## 10. 验收矩阵与数值容差

以下数值是 mm–N–MPa、float64、尺度适中的基准起点。若需调整，执行 agent 必须给出误差随步长/网格变化的证据并记录原因，不能只放宽阈值让测试通过。

| 编号 | 层级 | 必须检查的现象 | 验收条件 |
|---|---|---|---|
| M01 | 状态 | 复制、take、with_points、非法输入 | 原数组与所有旧快照不变；无共享可写内存 |
| M02 | 材料 | 单位 `F`、纯刚体转动 | 初始应力归一化误差 `<1e-10`；无新增塑性 |
| M03 | 材料 | 静水伸缩 | `eqp=0`，`qτ≈0`，体积应力符合对数弹性公式 |
| M04 | 材料 | 理想、线性、饱和硬化 | 返回残差按应力尺度归一化 `<1e-10`；正确退化到闭式特例 |
| M05 | 材料 | 重复/接近重复特征值 | 应力和切线有限且连续；无特征向量跳变导致的峰值 |
| M06 | 材料 | 应力旋转客观性 | `τ(QF)=Qτ(F)Qᵀ`、`P(QF)=QP(F)`；同一参考状态下新 `Cp_inv,eqp` 一致，误差 `<1e-9` |
| M07 | 历史 | 对整条非比例路径叠加逐步旋转 | `F'_k=Q_k F_k`；各步标量历史一致、应力正确旋转，不能只测无应力初态 |
| M08 | 切线 | 固定历史的材料方向差分 | 同分支下最佳相对误差 `<1e-6`，误差随 `h` 有收敛区间 |
| M09 | 历史 | 加载、卸载、反向加载 | 弹性卸载时 eqp 不增长；塑性不可压缩；反向屈服符合各向同性硬化 |
| M10 | 状态 | 多步 `det(Cp_inv)` 与正定性 | 所有步最小特征值正；基准中 `|log(det(Cp_inv))|<1e-9` |
| M11 | 渐近 | 小变形 J2 极限 | 按缩放 `F=I+ηH` 比较；弹性极限误差随 η 下降。塑性比较须同步缩放屈服/硬化尺度或设计仍屈服的路径 |
| A01 | 运动学 | RKPM 平移、仿射 F、刚体转动 | 达到形函数再现误差尺度；不可将系数误当物理点值 |
| A02 | 装配 | 内力方向差分 | 固定 state_n，`K v` 对内力差分相对误差 `<1e-5` |
| A03 | 装配 | 状态交接、活动点、Gauss 点序 | 逐点等于相同 F/state 输入的材料更新，非活动历史不变 |
| A04 | 装配 | 非均匀已塑化状态 | 至少一个非仿射位移场的切线和残量通过，覆盖混合弹塑分支 |
| A05 | 二维 | 平面应变与三维嵌入 | 全状态及 σ33 一致，面内力/切线块正确 |
| S01 | 求解 | 加载与卸载全过程 | 所有接受步满足声明残差；有限迭代内真正求解自由未知量 |
| S02 | 状态 | 重复装配、拒绝线搜索、失败切步 | history 不重复累加，旧 checkpoint 严格不变 |
| S03 | 求解 | 人为注入局部失败、负 J 候选、奇异系统 | 分类正确；可恢复失败回退，无效输入立即报错；末次成功状态保留 |
| S04 | 续算 | 连续运行与中途 NPZ 重启 | 在相同后续步序下末态相对差 `<1e-9` |
| S05 | 路径 | 20/40/80 步非比例加载 | 在共同路径点比较反力、eqp 分布及 F，差异趋于稳定；必要时加 160 步 |
| U01 | 空间 | 参考与空间装配同状态对照 | 内力 `<1e-10`、切线 `<1e-8` 的相对误差，状态一致 |
| B01 | 结构 | 点云与积分细化分开研究 | 至少三级分辨率；最后两级关键反力差目标 `<2%`，否则报告未收敛 |

差分步长采用 `h=10^-4…10^-8` 的扫值，`δF` 或位移方向归一化，并保证 `J>0`；每次正负扰动都从同一份 committed state 开始。报告绝对误差、相对误差和分母尺度，不能只取单个偶然较好的 `h`。

刚体测试至少用 90°、180° 和随机三维旋转；预塑化再旋转还应无新增塑性。对跨越屈服面的扰动单独报告，不纳入光滑分支中心差分门槛。

全局切线不能无条件强制对称。若该模型/离散在指定条件下应对称，先推导并用测试检查；不能通过 `(K+K.T)/2` 掩盖推导或索引错误。屈服集合稳定、全步 Newton 接受后应检查局部快速收敛趋势，不要求塑性切换或切步阶段始终二次收敛。

## 11. 最小算例集合

### 11.1 可解析的均匀单轴应力材料点

建议参数 `E=210000 MPa, ν=0.3, σy0=250 MPa, Hlin=1000 MPa`，先设 `Q=0`，再补 `Q=150 MPa,b=10`。

单调拉伸取轴向总对数伸长 `h=log(λ1)`，可用标量独立参考求解：

```text
h = t/E + α
t = σy(α)                 # 塑性段，t=τ11
λ2 = λ3 = exp(-ν*t/E - α/2)
J = λ1*λ2*λ3
σ11 = t/J
P11 = t/λ1
```

弹性段 `α=0,t=E*h`。这提供无需调用生产返回映射的独立应力/横向伸长参考。规定加载至 `h=0.2`，并增加卸载历史测试；卸载参考需按分段弹塑性关系处理，不能继续用上述单调塑性等式。

### 11.2 单位块拉伸与剪切

- 三维参考域 `[0,1]^3 mm³`；材料采用上节参数；背景六面体 Gauss 积分。
- 分别做均匀拉伸验证、`F=I+γ e1⊗e2` 的材料点/仿射剪切，以及至少一个边界加载、内部自由的非均匀块体求解。
- 单轴结构测试保留横向自由收缩，比较反力和横向伸长；不能将横向锁死算例与单轴应力解析式比较。
- 剪切材料点输入可到 `γ=0.5` 并回卸；全局求解逐级推进并保留失败记录。
- Gauss RKPM 受数值积分和边界约束影响，结构 patch 误差应做积分/空间细化，不能无依据要求机器精度。

### 11.3 有限转动与塑性结构

选定一个矩形块非比例拉伸–剪切或短柱扭转载荷算例，配置几何、支撑半径、阶数、积分规则、边界和路径。要求存在自由未知量、发生屈服、经历大转动或明显有限应变，输出完整路径。

固定一条连续路径逐渐达到 90° 扭转可作为目标，不能只设置终点旋转后把 `s=0` 与终点矩阵线性插值；转动边界应使用随 `s` 变化的旋转矩阵。达到目标前失败时必须报告实际达到的路径值，不宣称算例完成。

外部 FEM/文献对照是扩展证据：先核对 Hencky/Neo-Hookean、Kirchhoff/Cauchy 屈服、硬化、积分与边界定义。缺少相同模型数据时，以独立解析点解、客观性和差分一致性完成 V1 数学验证，并明确外部结构对照仍待完成。

## 12. Agent 任务分解、依赖和文件所有权

下表是未来执行分工，不代表已经启动 agent。顺序执行也应遵守依赖；如果组织并行 agent，先由协调者冻结合同，各任务只修改所属文件。

| 任务 | 前置 | 所属文件/职责 | 必须交付与退出条件 |
|---|---|---|---|
| T0 基线与合同 | 无 | 当前计划、`finite_strain_contracts.py`、合同测试 | 记录 git 状态与旧测试基线；实现第 6 节数据合同；确认形状、复制和错误分类 |
| T1 本构推导与实现 | T0 | 材料新文件、推导文档、材料测试 | 第 4 节算法与解析切线；M01–M10；记录公式到代码映射 |
| T2 运动学与参考装配 | T0；真实验收需 T1 | 新 formulation 与参考 assembler、装配测试 | 实现总 F 与 P–F 弱式；A01–A05；可先用明确标记的测试材料开发 |
| T3 Newton 与状态管理 | T0；真实验收需 T1/T2 | 新 solver、求解器测试 | 实现外载合同、路径、提交、线搜索、切步；S01–S03；测试替身不能代替真实塑性验收 |
| T4 I/O 与场恢复 | T0；联调需 T1–T3 | 新 checkpoint、postprocessing 和对应测试 | NPZ/JSON、物理位移与 Gauss 场；S04；输出不能重新积累塑性 |
| T5 三维/平面应变与路径联调 | T1–T4 | benchmark 新目录、相关测试补充 | 单轴解析验证、真实结构自由度求解、加载卸载、M11/S05/B01 |
| T6 V1 集成与独立审查 | T0–T5 | 包导出、源码布局/功能文档、验收报告 | 全部 V1 门槛；旧测试回归；用户可运行命令；确认未宣称扩展阶段能力 |
| T7 空间装配与外载 | T6 | `finite_strain_spatial.py`、空间测试、算例扩展 | U01；状态相关外载全局切线差分；全部状态生命周期测试复用 |
| T8 F-bar/NSNI | T6；空间方案需 T7 | 新推导、独立稳定化实现、专项测试 | 分开完成 V3a/V3b 门槛；合同变更先记录，不挤入旧超弹性内核 |
| T9 性能 | T6；优化对象对应阶段已验收 | 新性能内核及对照测试 | 全路径数值等价、线程状态隔离、性能报告 |

可并行部分：T0 后，T1/T2/T3/T4 可在冻结合同上各自实现；最终联调必须等待真实前置完成。T8 的方案推导可提前研究，但实现不得绕过基准验收。

共用文件如 `__init__.py`、本计划和项目级配置由协调者负责；接口 agent 完成 T0 后不得在未通知依赖方时更改字段名或含义。新需求先修改本计划的决策记录，再修改合同和使用方；普通 bug 修复无需扩大架构。

### 12.1 每个执行 agent 的交接模板

```text
任务编号：
完成范围与公开符号：
修改文件：
采用的本构/应力/切线/状态约定：
执行命令与退出码：
实测误差/残差/迭代次数：
失败测试与基线对照：
未完成项及具体阻塞：
对后续任务的接口要求：
```

不能只写“测试通过”或“支持大变形”。必须区分材料点、全局平衡、积分稳定性和正式结构算例的完成情况。多 agent 独立审查时，审查者至少复算一个切线差分、一个预塑化旋转路径和一个失败回退测试。

## 13. 验证命令与完成门槛

先记录当前回归基线，再运行新增测试。以下新增文件命令在对应任务完成后才有效：

```bash
# 当前相关基线；在仓库根目录执行
venv/bin/python -B -m unittest tests.material.test_j2_saturation tests.test_j2_structural tests.test_updated_lagrangian tests.test_updated_lagrangian_3d tests.test_gauss_assembly tests.test_nonlinear_constraints tests.test_linear_solver -q

# 合同与材料；新增文件实现后执行
venv/bin/python -B -m unittest tests.material.test_finite_strain_j2 -q

# 装配、求解、续算
venv/bin/python -B -m unittest tests.test_finite_strain_assembly tests.test_finite_strain_solver tests.test_finite_strain_checkpoint -q

# T7 完成后
venv/bin/python -B -m unittest tests.test_finite_strain_assembly -q
```

算例入口由 T5 固定为 `benchmark/finite_strain_plasticity/main/run_finite_strain.py`，至少支持 `--case uniaxial|shear|nonproportional`、`--output-dir`、`--restart`，以及外部配置文件。T6 必须在算例 README 写出实际可执行的命令、参数文件和小规模验证耗时；本文不会把尚未存在的命令标为已运行。

基线失败必须记录并区分是否由新改动引起；不得删除旧断言、降低精度或改旧算例答案来隐藏回归。

当前实现检查表：

- [x] T0 合同与数组所有权测试通过。
- [x] 有限应变材料、客观性、塑性体积约束和解析切线验证通过。
- [x] 参考构形全局切线与残量一致，覆盖塑性历史。
- [x] 三维和二维平面应变接口已实现；平面应力仍明确拒绝。
- [x] 真实自由未知量问题完成加载、切步和失败回退。
- [x] checkpoint 往返和完整性校验通过。
- [x] 材料点、参考装配和最小加载路径 benchmark 已加入。
- [x] 空间 Cauchy 装配与参考 `P-F` 装配的残量、切线和状态逐步一致。
- [x] NIRKPM 直接节点积分、真实 RKPM 仿射再现、塑性切线和全局 Newton 路径已接通。
- [x] NSRKPM/NSRKPMDEV `ns-subcell-v1` Taylor 子点装配、独立历史、解析切线和最小 benchmark 已接通。
- [x] 切步后重新到达原请求点；非法状态不再被切步掩盖；初态和选项校验已补齐。
- [x] checkpoint 验证模型签名并复核运动学/应力；连续与中途重启结果一致。
- [x] 旧分支回归结果与基线对比清楚；当前有限应变目标回归 33 项通过。
- [x] 包导出、源码布局、算例说明已更新。
- [x] 功能表明确 Gauss V1、空间装配、F-bar、NSNI 与编译后端各自状态。

当前状态：Gauss V1/V2、空间装配和 NIRKPM 已实现；V3b-NS 的 `ns-subcell-v1`
核心已实现并有专项回归，但工程级结构细化、塑性区演化和性能数据仍待补充。
V4 的 Numba CPU 材料点、参考弱式收缩和完整 Newton 等价路径已完成；Taichi CPU
材料点已验证，CUDA 和全局性能仍待验收。F-bar 尚未实现，因此不能宣称 V3a 完成。

若只能完成材料点而全局切线/状态管理尚未通过，交付标记为“材料原型”；若只完成 Gauss 分支，标记为“V1”，不能标记为“NSNI 大变形弹塑性完成”。

## 14. 设计决策与参考来源

### 14.1 本次冻结的决策

| 决策 | 原因 | 后续变更条件 |
|---|---|---|
| Hencky 弹性 + 乘法 J2 | 能明确写出径向返回与完整切线，适合金属塑性基准 | 更换弹性势需新增模型标识与独立验证，不能沿用原径向返回公式 |
| `Cp_inv,eqp` 为历史 | 各向同性模型所需状态紧凑，客观性清楚 | 增加各向异性或背应力时另立合同 |
| `P,dP_dF` 为核心接口 | 四阶导数唯一，参考装配简单，可严格转换为空间形式 | 如新增其他切线必须以独立字段标明导数定义 |
| 先参考装配，后空间等价 | 降低应力率/几何项重复计入风险 | 两者须通过逐点和全局等价测试 |
| Gauss 基准先行 | 将本构/求解正确性与节点欠积分稳定性分别验证 | 稳定化方案通过 T8 后再列为正式支持 |
| 不整体重构旧 solver | 保留既有算例可用性，先证明新状态流程 | 至少两条真实路径共享且回归覆盖后才提取公共框架 |

### 14.2 参考资料

以下资料用于核对有限应变塑性的理论背景和应力度量，不意味着外部实现与本计划全部参数约定自动一致。

1. [J. C. Simo (1992), Algorithms for static and dynamic multiplicative plasticity that preserve the classical return mapping schemes of the infinitesimal theory](https://doi.org/10.1016/0045-7825(92)90123-2)。作为乘法塑性与返回映射的原始研究入口；执行 T1 时应记录实际取得的章节/公式，不能声称已核对未读全文。
2. [Ansys Material Reference, Finite-Strain Plasticity, 2024 R2](https://ansyshelp.ansys.com/public/Views/Secured/corp/v242/en/ans_mat/finitestrainplas.html)。官方说明涵盖乘法分解、Kirchhoff 屈服、指数映射与对数应变返回方法；仅作为理论/软件定义对照，外部结果比较还需逐项匹配材料设置。
3. [TFEL FiniteStrainBehaviourTangentOperatorBase](https://thelfer.github.io/tfel/doxygen/structtfel_1_1material_1_1_finite_strain_behaviour_tangent_operator_base.html)。官方 API 列出 `DPK1_DF` 等有限应变切线类型，支持将导数对象明确写进接口；本计划不依赖 TFEL 库。
4. [Neff et al., The exponentiated Hencky-logarithmic strain energy. Part I](https://arxiv.org/abs/1403.3843)。用于了解经典二次 Hencky 势的适用性与椭圆性局限；本计划不采用该文的指数 Hencky 模型。
5. 仓库既有设计：[小变形 J2 开发文档](J2_small_strain_elastoplasticity_development_plan.md)、[UL 架构](UPDATED_LAGRANGIAN_ARCHITECTURE.md)、[程序架构](PROGRAM_ARCHITECTURE.md)。复用状态生命周期和公共数据边界，有限应变部分以本文新合同为准。

本计划第 4 节的具体离散算法、第 6 节的软件合同与各项验收阈值是本项目的设计要求。T1 必须在推导文档中逐项复核，并以独立差分和客观性验证支撑；若发现数学不一致，记录最小反例和修订原因后更新合同，不能静默选择另一模型继续开发。
