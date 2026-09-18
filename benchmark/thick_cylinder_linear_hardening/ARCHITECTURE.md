# 线性硬化厚壁圆筒算例 - 最终架构

## 目录结构

```
thick_cylinder_linear_hardening/
├── main/                        # 核心计算模块
│   ├── import_cylinder.py       # 导入：网格读取、模型构建、数据类型
│   ├── run_cylinder.py          # 运行：主求解逻辑、Newton迭代
│   ├── output_cylinder.py       # 输出：VTU导出、CSV/JSON保存
│   └── run_all_methods.py       # 批量运行脚本
├── plot/                        # 绘图模块
│   ├── plot_load_displacement.py           # 荷载-位移曲线
│   └── plot_plastic_strain_evolution.py    # 塑性应变演化
├── mesh/                        # 网格文件
│   ├── generate_mesh.py         # 网格生成脚本
│   ├── cylinder_coarse.msh      # 粗网格 (93 nodes)
│   ├── cylinder_medium.msh      # 中等网格 (314 nodes)
│   └── cylinder_fine.msh        # 细网格 (1125 nodes)
├── results/                     # 数值结果输出
│   ├── *.csv                    # 每个配置的数据表
│   └── *.json                   # 元数据（几何、材料、离散化）
├── vtu_output/                  # VTU可视化文件
│   ├── *_step##.vtu             # ParaView可视化（步骤1,5,10,15,20）
│   └── *_step##_plastic_strain.txt  # 塑性应变数据
└── png/                         # 图片输出
    ├── *_load_displacement.png
    ├── *_plastic_strain_evolution.png
    └── overview_all_methods.png
```

## 模块职责

### main/ - 核心计算模块（4个文件）

**import_cylinder.py** - 数据导入和预处理
- ✓ 定义数据类型（CylinderInput, CylinderDiscretization, etc.）
- ✓ 读取网格文件
- ✓ 构建RKPM近似
- ✓ 设置边界条件
- ✓ 计算基准测试配置

**run_cylinder.py** - 主求解逻辑
- ✓ 增量加载求解
- ✓ Newton迭代控制
- ✓ 场恢复和结果收集
- ✓ 命令行接口

**output_cylinder.py** - 场恢复和文件输出
- ✓ 计算压力载荷
- ✓ 提取内壁位移
- ✓ 导出VTU文件（使用 `src/data_io/vtk.py`）
- ✓ 保存CSV数据
- ✓ 保存JSON元数据

**run_all_methods.py** - 批量运行
- ✓ 运行9个配置（3网格 × 3方法）
- ✓ 自动创建输出目录

### plot/ - 绘图模块（2个文件）

**plot_load_displacement.py** - 荷载-位移曲线
- ✓ 单方法曲线
- ✓ 多方法对比
- ✓ 网格收敛性分析
- ✓ 输出到 `png/`

**plot_plastic_strain_evolution.py** - 塑性应变演化
- ✓ 最大塑性应变 vs 加载步
- ✓ 塑性区节点数演化
- ✓ 输出到 `png/`

## 工作流程

### 1. 网格生成（可选）

```bash
cd mesh
python3 generate_mesh.py
```

### 2. 运行计算

**单个配置：**
```bash
cd /home/enine/Documents/Python/NSNI-RKPM-DEV/benchmark/thick_cylinder_linear_hardening
python3 main/run_cylinder.py cylinder_fine.msh NIRKPM
```

**所有配置：**
```bash
python3 main/run_all_methods.py
```

### 3. 后处理绘图

```bash
# 荷载-位移曲线
python3 plot/plot_load_displacement.py

# 塑性应变演化
python3 plot/plot_plastic_strain_evolution.py
```

### 4. 可视化（ParaView）

打开 `vtu_output/*.vtu` 文件查看：
- 位移场
- 应力场
- 压力场
- 塑性应变分布

## 输出文件说明

### results/

- `{mesh}_{method}.csv`: 荷载-位移-塑性应变数据
  - 列：step, load_factor, pressure, u_r, max_ep, n_plastic, n_iter
- `{mesh}_{method}.json`: 元数据
  - 几何参数、材料参数、RKPM参数、求解器参数

### vtu_output/

- `{mesh}_{method}_step##.vtu`: 3D点云VTU文件
  - 标量场：pressure（水压力）
  - 矢量场：displacement（位移）
  - 张量场：stress（应力，6分量）
- `{mesh}_{method}_step##_plastic_strain.txt`: 等效塑性应变

### png/

- `{mesh}_{method}_load_displacement.png`: p/q_lim - u_r 曲线
- `{mesh}_{method}_plastic_strain_evolution.png`: εᵖ演化
- `overview_all_methods.png`: 所有方法对比

## 设计原则

✓ **模块分离** - import/run/output 职责清晰
✓ **绘图独立** - plot/ 目录单独存放绘图脚本
✓ **复用 src** - 零修改，完全使用现有框架
✓ **标准化输出** - CSV + JSON + VTU 三种格式
✓ **可扩展** - 易于添加新的方法或参数研究

## 参考规范

本架构严格遵循 `benchmark/punch_updated_lagrangian_full/` 的组织方式。

## 材料模型

使用 `src/materials/j2_saturation.py` 的 `J2SaturationPlasticity`：

```python
material = J2SaturationPlasticity(
    young_modulus=70000.0,
    poisson_ratio=0.3,
    initial_yield_stress=250.0,
    linear_hardening=707.07,      # H = E·Et/(E-Et)
    saturation_stress=250.0,       # 消除饱和
    saturation_rate=0.0,          # 变为线性
)
```

屈服应力：`σ_y = σ_y0 + H·εᵖ`

## 加载策略

- 20个增量步
- 加载因子：`λᵢ = √(1.1i/20)`, i=1,...,20
- 压力：`pᵢ = λᵢ · q_lim`
- 极限压力：`q_lim = (2/√3)·σ_y0·ln(Re/Ri) ≈ 75.74 MPa`

## 依赖关系

```
run_cylinder.py
    ├── import_cylinder.py
    │   ├── src/preprocessing/readers.py
    │   ├── src/preprocessing/build_model.py
    │   └── src/approximation/meshfree/rkpm2d.py
    ├── output_cylinder.py
    │   └── src/data_io/vtk.py
    ├── src/materials/j2_saturation.py
    ├── src/assemble/small_strain_plasticity.py
    └── src/solvers/small_strain_newton_solver.py
```

绘图脚本独立，仅依赖 `results/*.csv` 和标准库（numpy, matplotlib）。
