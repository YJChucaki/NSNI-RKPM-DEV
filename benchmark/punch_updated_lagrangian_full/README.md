# 三维 punch：Updated Lagrangian 全模型

本算例按 `sin-cos` 的目录职责重新组织，并且计算过程只调用 `src` 新框架：

```text
punch_updated_lagrangian_full/
├── generate_mesh/   # Gmsh 网格生成器
├── main/            # 求解与绘图入口
├── msh/             # Gmsh 求解网格
├── plot/            # 后处理脚本与图片输出
└── result/          # 数值结果
```

根目录的 `run_punch_full_ul.py` 仅是兼容旧命令的薄启动器，不包含算法。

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

对应关系集中在 `main/run_punch.py` 的计算阶段：

1. `import_mesh`：读取 Gmsh 网格并构造 `X_I、x_I、V_I、M_I`；
2. `build_punch_model` + `evaluate_rkpm`：构造模型并计算 `φ_I、grad_φ_I、hess_φ_I`；
3. `build_unit_pressure_load`：离散 `f_ext`；
4. `build_newton_options`：从本算例的 `CaseConfig` 显式构造六个 Newton 参数；
5. `continue_load`：按自适应荷载增量调用 `src` Newton 求解器完成 `K_T Δu=-R`；
6. `recover_state`：恢复 `F、J、σ、p_h`。

材料参数采用近不可压缩的 `μ=80.194 MPa`、`κ=400889.806 MPa`。
三种离散模式为
`NIRKPM`（无稳定项）、`NSRKPM`（完整稳定项）和 `NSRKPMDEV`
（仅等容/偏量稳定项）。

## 运行

先生成一个 level-4 求解网格。`--edge-node-count`
为每条面内边上的节点数，`level = edge-node-count - 1`，生成
`msh/punch_tet4_uniform_5.msh`：

```bash
python benchmark/punch_updated_lagrangian_full/generate_mesh/generate_punch_grid.py \
  --edge-node-count 5
```

计算顶部 `CASE DEFINITION` 中配置的算例：

```bash
venv/bin/python benchmark/punch_updated_lagrangian_full/main/run_punch.py
```

修改 `MESH_FILES`、`METHODS` 和 `PRESSURES` 后，可沿同一平衡路径连续计算多个方法、
网格和压力状态；其余材料、Newton、continuation、组装和输出参数也都在同一配置区。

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
`displacement_pressure_fields.vtk` 和 `summary.json`。内部单位为 mm、N、MPa。

Newton 控制参数属于算例入口（顶部 `CASE DEFINITION` 和 `CaseConfig`），包括
`load_steps`、`max_iterations`、`residual_tolerance`、
`line_search_reduction`、`minimum_step_length` 和 `armijo_coefficient`。
`src/solvers` 只实现残量、切线、线搜索和约束算法，不提供这些参数的默认策略。

## 框架边界

算例层只描述几何、材料参数、边界条件、外载与求解参数。RKPM 形函数、
中心积分数据、材料响应、Updated-Lagrangian 装配、约束、线性求解和 Newton
迭代均来自 `src`。活动代码不导入其他算例、`common` 目录或旧的
`updated_lagrangian_from_centered_geometry` 适配器；根目录脚本仅保留为
兼容启动器。
