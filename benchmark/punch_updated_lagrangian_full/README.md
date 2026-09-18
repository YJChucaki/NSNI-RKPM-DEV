# 三维 punch：Updated Lagrangian 全模型

本算例参考 `cantilever_Gauss.jl` / `import_cantilever.jl` 的组织方式：主文件按照
力学计算顺序展示研究参数和求解流程，导入文件只负责离散模型和边界组准备，
位移边界和力边界均在主文件中声明并施加，输出文件负责场恢复
与结果持久化。计算过程只调用 `src` 公共框架，但不要求研究者修改 `src`：

```text
punch_updated_lagrangian_full/
├── main/
│   ├── import_punch.py  # 网格/边界组识别、积分、RKPM、材料与共享数据类型
│   ├── run_punch.py     # 边界/载荷施加、Newton/Pardiso、延续与主流程
│   └── output_punch.py  # 场恢复与 NPZ/CSV/VTU/JSON 输出
├── generate_mesh/   # 原 Gmsh 网格生成器
├── generate_msh/    # 保留目录名的网格生成入口
├── msh/             # Gmsh 求解网格
├── plot/            # 后处理脚本与图片输出
├── png/             # 图片与动画帧
└── result/          # 数值结果
```

`main/run_punch.py` 是当前算例入口。根目录的 `run_punch_full_ul.py` 仍是旧命令的
兼容启动器；`main/run_punch_old.py` 暂时保留，用于重构前后的数值等价性核对。

## 模型与公式

参考域和加载面分别为

\[
\Omega_0=[-1,1]\times[-1,1]\times[-0.5,0.5]\ \mathrm{mm}^3,
\qquad
\Gamma_p=[-0.5,0.5]^2\times\{0.5\}.
\]

底面满足 `u_z=0`，顶面满足 `u_x=u_y=0`。压力 `p` 沿 `-z` 方向作用于
`Γ_p`。程序中的主要变量与公式保持一致：

\[
M(x)=\sum_I V_Iw_Ip_Ip_I^T,
\qquad
\phi_I=V_Iw_Ie_0^TM^{-1}p_I,
\]

\[
F=I+\sum_Iu_I\otimes\nabla\phi_I,
\qquad J=\det F,
\qquad
R(u,\lambda)=f_{\rm int}(u)-\lambda f_{\rm ext},
\]

\[
K_T\Delta u=-R,
\qquad
p_h=-\frac{1}{3}\operatorname{tr}(\sigma).
\]

对应关系按职责分布在三个算例文件中：

1. `import_punch.py`：读取网格，识别/建立命名边界组，构造积分、RKPM 和材料；
2. `run_punch.py`：集中声明并施加位移边界和压力边界，再按自适应荷载
   增量调用 Newton-Pardiso 求解器，组织 import → apply BC/load → solve → recover → output；
3. `output_punch.py`：恢复 `F、J、σ、p_h` 并保存结果。

材料参数采用近不可压缩的 `μ=80.194 MPa`、`κ=400889.806 MPa`。
三种离散模式为
`NIRKPM`（无稳定项）、`NSRKPM`（完整稳定项）和 `NSRKPMDEV`
（仅等容/偏量稳定项）。

## 研究者入口

通常只需修改 `main/run_punch.py` 顶部的 `RESEARCHER INPUT` 区域：

| 研究内容 | 参数 |
|---|---|
| 网格与方法 | `MESH_FILES`、`METHODS` |
| 压力路径 | `PRESSURE_MILESTONES`、`TARGET_PRESSURE` |
| 位移边界 | `DISPLACEMENT_BOUNDARIES`，显式给出集合、方向和值 |
| 压力边界 | `BOUNDARY_CONDITIONS` 中的加载组、方向和作用区间 |
| 材料 | `MU`、`KAPPA`，单位 MPa |
| RKPM 与稳定项 | `HORIZON_FACTOR`、`STABILIZATION_SCALE` |
| 边界与载荷离散 | `BOUNDARY_CONDITIONS.enforcement`、`.load_application` |
| 装配 | `ASSEMBLY_BACKEND`、`ASSEMBLY_THREADS`、`ASSEMBLY_CHUNK_SIZE` |
| 非线性求解 | `NEWTON` 中的 Newton、线搜索和自适应增量参数 |
| 输出 | `OUTPUT_ROOT`、`EXPORT_LOAD_STEPS` |

主程序按以下固定顺序执行：

```text
build_case_input
    -> import_punch                 # 网格、边界组、积分、RKPM、材料（尚未施加边界）
    -> apply_boundary_conditions_and_loads
                                    # 在 run 中构造约束、单位压力和组装器
    -> solve_punch
        -> solve_adaptive_load_path
            -> solve_equilibrium_increment
    -> recover_case_result          # u、J、Cauchy 应力、静水压力
    -> save_case_result             # NPZ、CSV、VTU、JSON
```

程序在 Newton 迭代开始前打印网格规模、自由度数、材料参数、等效泊松比、加载面积、
稳定模式、边界施加方式、装配后端和求解容差，便于研究者核对当前数值实验。

位移和压力边界采用声明式写法。例如当前算例为：

```python
UX, UY, UZ = 0, 1, 2

DISPLACEMENT_BOUNDARIES = (
    DirichletCondition("z_min", (UZ,), 0.0),       # 底面：u_z = 0
    DirichletCondition("z_max", (UX, UY), 0.0),   # 顶面：u_x = u_y = 0
)

BOUNDARY_CONDITIONS = PunchBoundaryConditions(
    displacement=DISPLACEMENT_BOUNDARIES,
    enforcement="direct",
    penalty_factor=1.0e5,
    pressure_node_set="z_max",
    pressure_direction=(0.0, 0.0, -1.0),
    pressure_patch_min=(-0.5, -0.5),
    pressure_patch_max=(0.5, 0.5),
    load_application="rkpm",
)
```

第一个字符串是 Gmsh Physical Group 或 `model.node_sets` 中的集合名；分量使用
`UX/UY/UZ`，最后一个参数是规定值。以后网格提供 `support_bottom`、`guided_top`、
`punch_surface` 等 Physical Groups 时，只需替换这些集合名称，无需修改求解流程。

## 运行

先生成一个 level-4 求解网格。`--edge-node-count`
为每条面内边上的节点数，`level = edge-node-count - 1`，生成
`msh/punch_tet4_uniform_5.msh`：

```bash
python benchmark/punch_updated_lagrangian_full/generate_mesh/generate_punch_grid.py \
  --edge-node-count 5
```

计算 `run_punch.py` 顶部配置的算例：

```bash
venv/bin/python benchmark/punch_updated_lagrangian_full/main/run_punch.py
```

修改 `MESH_FILES`、`METHODS` 和 `PRESSURE_MILESTONES` 后，可沿同一平衡路径连续计算
多个方法、网格和压力状态；其余材料、Newton、continuation、组装和输出参数也都在
同一个研究者参数区。

绘制载荷曲线；指定 `--case` 时同时绘制该结果的变形与压力场：

```bash
python benchmark/punch_updated_lagrangian_full/plot/plot_results.py \
  --case benchmark/punch_updated_lagrangian_full/result/CASE_FOLDER
```

收敛汇总和节点离散图位于 `plot/`：

```bash
python benchmark/punch_updated_lagrangian_full/plot/summarize_results.py
python benchmark/punch_updated_lagrangian_full/plot/plot_level_convergence.py
python benchmark/punch_updated_lagrangian_full/plot/plot_nodes.py
```

每个结果目录包含 `fields.npz`、`newton_history.csv`、
`displacement_pressure_fields.vtu` 和 `summary.json`。内部单位为 mm、N、MPa。

Newton 控制参数属于算例入口中的 `NewtonControl`，包括
`nominal_load_steps`、`maximum_iterations`、`residual_tolerance`、
`line_search_reduction`、`minimum_step_length` 和 `armijo_coefficient`。
`src/solvers` 只实现残量、切线、线搜索和约束算法，不提供这些参数的默认策略。

## 框架边界

算例层只描述几何、材料参数、边界条件、外载与求解参数。RKPM 形函数、
中心积分数据、材料响应、Updated-Lagrangian 装配、约束、线性求解和 Newton
迭代均来自 `src`。活动代码不导入其他算例、`common` 目录或旧的
`updated_lagrangian_from_centered_geometry` 适配器。
