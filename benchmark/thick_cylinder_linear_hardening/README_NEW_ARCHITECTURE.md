# 线性硬化厚壁圆筒基准算例 - 新架构

本文档说明按照 `punch_updated_lagrangian_full` 标准重新组织后的架构。

## 目录结构

```
thick_cylinder_linear_hardening/
├── main/
│   ├── import_cylinder.py       # 导入、预处理、数据类型定义
│   ├── run_cylinder.py          # 主求解逻辑
│   ├── output_cylinder.py       # 场恢复、VTU输出
│   └── run_all_methods.py       # 批量运行脚本
├── plot/
│   ├── plot_load_displacement.py           # 荷载-位移曲线
│   └── plot_plastic_strain_evolution.py    # 塑性应变演化
├── mesh/
│   ├── cylinder_coarse.msh
│   ├── cylinder_medium.msh
│   └── cylinder_fine.msh
├── results/                     # CSV和JSON输出
├── vtu_output/                  # VTU可视化文件
└── png/                         # 图片输出

```

## 模块说明

### main/import_cylinder.py

负责数据导入和预处理：

**数据类型**
- `CylinderInput`: 输入参数（几何、材料、RKPM）
- `CylinderDiscretization`: 离散化（网格、积分、RKPM）
- `CylinderBoundaryConditions`: 边界条件
- `CylinderImportedModel`: 完整导入模型
- `BenchmarkConfig`: 基准测试配置

**主要函数**
- `import_cylinder()`: 导入网格并构建计算模型
- `compute_benchmark_config()`: 计算基准测试配置

### main/run_cylinder.py

主求解逻辑和工作流程：

**主要函数**
- `solve_cylinder()`: 求解线性硬化圆筒问题
- `run_benchmark()`: 运行单个基准测试案例

**工作流程**
1. 导入网格和构建RKPM近似
2. 定义材料、边界条件和压力加载
3. 增量求解20个加载步
4. 恢复位移、应力和塑性应变场
5. 输出CSV、JSON和VTU文件

### main/output_cylinder.py

场恢复和文件输出：

**数据类型**
- `StepResult`: 单个加载步结果
- `CaseResult`: 完整案例结果

**主要函数**
- `compute_pressure_force()`: 计算压力载荷
- `extract_inner_wall_displacement()`: 提取内壁径向位移
- `export_step_to_vtu()`: 导出VTU可视化文件
- `export_plastic_strain_to_txt()`: 导出塑性应变文本文件
- `save_case_result_csv()`: 保存CSV结果
- `save_case_metadata()`: 保存JSON元数据

### main/run_all_methods.py

批量运行所有配置（3种网格 × 3种方法 = 9个配置）

## 使用方法

### 运行单个案例

```bash
cd /home/enine/Documents/Python/NSNI-RKPM-DEV/benchmark/thick_cylinder_linear_hardening
python3 main/run_cylinder.py cylinder_fine.msh NIRKPM
```

### 运行所有方法

```bash
python3 main/run_all_methods.py
```

### 生成图表

```bash
# 荷载-位移曲线
python3 plot/plot_load_displacement.py

# 塑性应变演化
python3 plot/plot_plastic_strain_evolution.py
```

## 输出文件

### results/ 目录

- `*.csv`: 每步的荷载-位移-塑性应变数据
- `*.json`: 案例元数据（几何、材料、离散化参数）

### vtu_output/ 目录

- `*_step##.vtu`: ParaView可视化文件（步骤1, 5, 10, 15, 20）
- `*_step##_plastic_strain.txt`: 塑性应变场数据

### png/ 目录

- `*_load_displacement.png`: 荷载-位移曲线
- `*_plastic_strain_evolution.png`: 塑性应变演化
- `*_plastic_zone_growth.png`: 塑性区增长
- `overview_all_methods.png`: 所有方法对比图

## VTU文件使用

VTU文件可以在ParaView中打开：

1. 打开ParaView
2. File → Open → 选择 `vtu_output/*.vtu`
3. 点击 Apply
4. 在左侧面板选择要显示的场（displacement, pressure, stress, etc.）
5. 使用 `*_plastic_strain.txt` 文件可以看到塑性应变分布

## 材料模型

使用 `J2SaturationPlasticity` 配置为纯线性硬化：

```python
material = J2SaturationPlasticity(
    young_modulus=70000.0,
    poisson_ratio=0.3,
    initial_yield_stress=250.0,
    linear_hardening=707.07,      # H = E*Et/(E-Et)
    saturation_stress=250.0,       # 消除饱和效应
    saturation_rate=0.0,          # 指数项=1
)
```

这样屈服应力公式自动变为：`σ_y = σ_y0 + H·εᵖ`

## 加载策略

20个增量加载步，加载因子为：

```
λᵢ = √(1.1i/20)  for i=1,...,20
```

压力为：`pᵢ = λᵢ · q_lim`

其中极限压力：`q_lim = (2/√3)·σ_y0·ln(Re/Ri) ≈ 75.74 MPa`

## 参考

本架构参考了 `benchmark/punch_updated_lagrangian_full/` 的组织方式：

- 分离的 import/run/output 模块
- 独立的 plot 目录存放绘图脚本
- png 目录存放输出图片
- VTU导出使用 `src/data_io/vtk.py`
