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
5. `continue_load` 调用 `src` Newton 求解器完成自适应载荷延拓；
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
和自适应延拓参数。默认依次计算三个网格上的 `NIRKPM`、`NSRKPM` 和
`NSRKPMDEV`：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/main/run_cook_membrane.py
```

旧命令仍可使用：

```bash
python3 benchmark/cook_membrane_updated_lagrangian/run_cook_membrane_ul.py
```

每个结果目录包含：

- `fields.npz`：紧凑的节点和积分点字段；
- `newton_history.csv`：Newton 收敛历史；
- `displacement_pressure_fields.vtk`：公共 `src.data_io.vtk` 输出；
- `summary.json`：材料、离散、误差与求解元数据。

## 后处理

```bash
python3 benchmark/cook_membrane_updated_lagrangian/plot/summarize_results.py
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_convergence_comparison.py
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_results.py \
  --case benchmark/cook_membrane_updated_lagrangian/result/CASE_FOLDER
python3 benchmark/cook_membrane_updated_lagrangian/plot/plot_nodes.py
```

内部单位为 mm、N、MPa；材料为平面应变 Updated-Lagrangian Neo-Hookean 模型。
