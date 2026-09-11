# Cook membrane：Updated Lagrangian

本算例已经按 `punch_updated_lagrangian_full` 的职责结构重组，活动计算代码只调用
`src` 新框架：

```text
cook_membrane_updated_lagrangian/
├── generate_mesh/   # Gmsh 网格生成器
├── main/            # 求解入口
├── msh/             # Gmsh 四边形网格
├── plot/            # 汇总与绘图
├── result/          # 新计算结果
└── run_cook_membrane_ul.py  # 旧命令兼容启动器
```

根目录的 `run_cook_membrane_ul.py` 只负责转发，实际计算位于
`main/run_cook_membrane.py`。

## 计算链路

1. `import_mesh` 通过 `src.preprocessing.readers.read_msh` 读取网格，并构造
   `MeshData` 和中心积分胞的 `NodalIntegrationData`；
2. `build_model_and_discretization` 构造带边界条件的 `ComputationalModel`；
3. `evaluate_rkpm` 使用 `RKPM2D` 计算积分点和节点处的形函数、梯度及 Hessian；
4. `build_setup` 构造材料、`UpdatedLagrangianRKPMAssembler`、类型化约束和外载；
   `NSRKPMDEV_FBAR` 在参考构形中为每个积分点建立可重叠的 one-ring
   dilatational cell domain；
5. `continue_load` 以固定增量 `Δλ = 1 / LOAD_STEPS` 调用 `src` Newton
   求解器；每一步收敛解直接作为下一步初值，Newton 内部线搜索仍然启用；
6. `recover_state` 与 `save_case_result` 恢复并保存位移、`J`、Cauchy 应力和压力。

活动代码不再继承旧 `NSRKPMDEV` 类，也不再调用
`updated_lagrangian_from_centered_geometry` 兼容适配器。

## 网格

生成一个 level-4（5×5 节点）网格：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/generate_mesh/generate_cook_grid.py \
  --edge-node-count 5
```

仓库已提供 `5×5`、`9×9`、`13×13` 和 `17×17` 四个节点网格，对应
level 4、8、12、16。

## 运行

求解文件顶部的 `CASE DEFINITION` 集中定义网格、方法、材料、边界、Newton
和固定载荷步数 `LOAD_STEPS`。默认使用 20 个等分载荷步，并依次计算
`NIRKPM`、`NSRKPM`、`NSRKPMDEV` 和 `NSRKPMDEV_FBAR`：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/main/run_cook_membrane.py
```

若某个强非线性参数组合在给定步数内无法收敛，应增大 `LOAD_STEPS` 后从头重算；
该操作保持固定步长，不会恢复自适应缩步或重试。

旧命令仍可使用：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/run_cook_membrane_ul.py
```

每个结果目录包含：

- `fields.npz`：紧凑的节点和积分点字段；
- `newton_history.csv`：Newton 收敛历史；
- `displacement_pressure_fields.vtk`：公共 `src.data_io.vtk` 输出；
- `summary.json`：材料、离散、误差与求解元数据。

F-bar 结果的 `fields.npz` 还包含 `J_raw`、`J_bar`、`p_raw`、`p_bar`、
`p_eff`、`fbar_domain_size` 和 `fbar_domain_volume`。其中 `p_bar` 是每个目标
domain 的本构压力，`p_eff` 是与实际组装内力等效的 source-cell 压力；已有
`integration_pressure` 保持压缩为正的后处理约定。

## 重叠 dilatational-domain F-bar

`NSRKPMDEV_FBAR` 保留原有 DEV Taylor 稳定项，只替换标准项中的体积能：

```text
P_IC = V_C / sum_{D_I}(V_C)
barJ_I = sum_{C in D_I}(P_IC J_C)
bar_g_I = sum_{C in D_I}(P_IC g_C)
R_vol = sum_I V_I U'(barJ_I) bar_g_I
K_vol = sum_I V_I [U''(barJ_I) outer(bar_g_I,bar_g_I)
                     + U'(barJ_I) bar_H_I]
```

`D_I` 默认由目标积分胞自身及共享边的直接相邻积分胞组成，边界处自然截断；
不同目标的 domain 允许重叠，且不跨材料界面。`fbar_dilatational_ring=1` 为默认，
可设为 2 做尺度敏感性分析。它只使用现有 NSRKPM direct gradient，不引入 SCNI、
第二套形函数或压力自由度。旧 PPS 路径已经删除。

运行同一网格、材料、载荷下的 baseline/F-bar 对比：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/compare_fbar.py
```

之前由互不重叠 macro-patch 得到的 F-bar 数值不属于当前方法，已不再作为有效
对比结论。修改后应重新运行 `compare_fbar.py`，生成新的
`result/fbar_comparison/comparison.{csv,json}`。

## 两代算例定义下的网格收敛

`result/` 里同时存在两代算例定义，两者的顶点位移相差明显，画图前必须确认用哪
一代（`plot_convergence_comparison.py` 会把选中的定义写进图标题）：

| 目录 | 基函数 | `horizon_factor` |
|---|---|---|
| `*-direct-basis-p2` | p=2 | 3.0（当前 `CASE DEFINITION`） |
| `*-direct`（旧 schema，无 `basis_order` 字段） | p=1 | 2.5 |

当前定义（p=2、horizon 3.0），四个网格 4×4、8×8、12×12、16×16 单元上相对参考解
`u_y(C)=6.9253 mm` 的顶点竖向位移：

| 方法 | 4×4 | 8×8 | 12×12 | 16×16 |
|---|---:|---:|---:|---:|
| NIRKPM | 6.88810 | 7.05231 | 7.06554 | 7.09286 |
| NSRKPM | 5.56898 | 6.38512 | 6.59762 | 6.70362 |
| NSRKPMDEV | 6.51613 | 6.81903 | 6.87991 | 6.89382 |

`NSRKPMDEV` 在四个网格上误差都已低于 6%，`NSRKPM` 从下方单调收敛，
`NIRKPM` 收敛后略高于参考解（约 2.4%）。

旧定义（p=1、horizon 2.5）对应的历史数据（`plot/convergence.csv` 即来自这一代，
核验方式是当前代码用 p=1、horizon 2.5 重算可逐位复现这些值）：

| 方法 | 4×4 | 8×8 | 12×12 | 16×16 |
|---|---:|---:|---:|---:|
| NIRKPM | 7.35883 | 7.20526 | 7.07354 | 7.07635 |
| NSRKPM | 5.36157 | 6.11275 | 6.40581 | 6.54752 |
| NSRKPMDEV | 6.91150 | 6.94459 | 6.93831 | 6.93569 |

用 `--basis-order 1` 可以画这一代：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py \
  --basis-order 1 \
  --output benchmark/cook_membrane_updated_lagrangian/plot/cook_three_method_convergence_legacy_p1_h2p5.png
```

需要把 F-bar 一起纳入收敛对比时，先用 `run_fbar_convergence.py` 复用同一个
算例定义在四个网格上补齐数据（已存在的算例自动跳过，`--force` 强制重算），
再用 `--methods` 把它加到图上：

运行器默认读取同网格、同离散参数的 `NSRKPMDEV` 位移，缩放为第一个固定载荷点
的 Newton 初值，并对后续载荷点使用载荷比例预测。该预测只改善初值，不改变固定
载荷点或收敛判据；可用 `--cold-start` 禁用。

```bash
python3 benchmark/cook_membrane_updated_lagrangian/run_fbar_convergence.py \
  --fbar-ring 1 --force
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py \
  --methods NIRKPM NSRKPM NSRKPMDEV NSRKPMDEV_FBAR --fbar-ring 1
```

仓库中已有的 F-bar 收敛数据和四方法图片来自旧的互不重叠 macro-patch，不能与
当前重叠 dilatational-domain 方法混用。请使用 `--force` 重新计算后再绘图：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/run_fbar_convergence.py \
  --basis-order 1 --horizon-factor 2.5 --fbar-ring 1 --force
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py \
  --methods NIRKPM NSRKPM NSRKPMDEV NSRKPMDEV_FBAR --basis-order 1 \
  --fbar-ring 1 \
  --output benchmark/cook_membrane_updated_lagrangian/plot/cook_four_method_convergence_p1_h2p5.png
```

## 后处理

```bash
python3 benchmark/cook_membrane_updated_lagrangian/plot/summarize_results.py
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_results.py \
  --case benchmark/cook_membrane_updated_lagrangian/result/CASE_FOLDER
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_nodes.py
```

`plot_convergence_comparison.py` 默认绘制 `NIRKPM`、`NSRKPM`、`NSRKPMDEV`
三种方法与参考解的收敛对比，输出 `plot/cook_three_method_convergence.{png,pdf}`；
`--basis-order` 选择算例定义（默认 `2`），`--methods` 与 `--result-root` 可
替换方法集合和数据目录，例如把 F-bar 一起画上：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py \
  --methods NIRKPM NSRKPM NSRKPMDEV NSRKPMDEV_FBAR \
  --output benchmark/cook_membrane_updated_lagrangian/plot/cook_all_method_convergence.png
```

内部单位为 mm、N、MPa；材料为平面应变 Updated-Lagrangian Neo-Hookean 模型。
