# NSNI-RKPM-DEV 程序架构与维护边界

> 更新日期：2026-08-17。本文说明当前代码组织、TL/UL 隔离关系、计算数据流、并行方式、输出链路和维护约束。

## 1. 总体架构

本项目是研究型 Python 仓库，尚未安装为正式包。整体由“公共数值核心、方法/公式层、算例应用层、后处理层、测试层”组成。

```text
NSNI-RKPM-DEV/
├── common/
│   ├── nsni_pd_libs.py              # 历史二维准静态/PD公共代码
│   ├── write_rkpm_vtk.py            # 统一二维/三维 legacy VTK 接口
│   ├── hyperelastic/                 # 原 Total-Lagrangian 超弹性核心
│   └── updated_lagrangian/           # 新 Updated-Lagrangian 空间形式核心
├── sin-cos/                          # 二维小变形制造解与三种 RKPM 方法
├── cantilever/                       # 二维线弹性悬臂梁
├── driven-cavity/                    # 二维驱动腔边界算例
├── patch-test/                       # 二维多项式 Patch Test
├── shape-function-consistency/       # 形函数一致性专项检查
├── incompressible-block-3d/          # 三维小变形公共基类和块体算例
├── cantilever_hyperelastic/          # TL 超弹性悬臂梁
├── cook_membrane_hyperelastic/       # TL Cook membrane
├── cook_membrane_updated_lagrangian/ # UL Cook membrane
├── wang_punch_hyperelastic/          # 原 TL 三维 punch
├── wang_punch_updated_lagrangian_half/ # UL 三维 punch 1/2 模型
├── tests/                            # 超弹性、UL、Cook、Wang 等核心测试
└── docs/                             # 进度、架构和功能维护文档
```

## 2. 不可破坏的公式边界

### 2.1 Total Lagrangian 链路

TL 公共核心位于 `common/hyperelastic/`，应用包括：

- `cantilever_hyperelastic/`；
- `cook_membrane_hyperelastic/`；
- `wang_punch_hyperelastic/`。

其典型未知量和弱式在参考构形中表达，使用 Green-Lagrange 应变、PK2 应力、材料刚度和几何刚度。

### 2.2 Updated Lagrangian 链路

UL 公共核心位于 `common/updated_lagrangian/`，应用包括：

- `cook_membrane_updated_lagrangian/`；
- `wang_punch_updated_lagrangian_half/`。

UL 在每次 Newton 迭代更新当前构形空间梯度，内部残量以 Cauchy 应力和当前体积表达。

### 2.3 隔离规则

- `common/hyperelastic/` 和 `common/updated_lagrangian/` 不互相导入。
- UL 应用不导入 TL 组装器，TL 应用也不借用 UL 求解状态。
- 两套 Cook 和两套 Wang 使用不同目录和输出根目录。
- 公共 RKPM 几何数据可以被两套公式适配，但材料、残量、切线和 Newton 类型不得混用。
- 修改一条链路时，不得以复制覆盖另一条链路作为临时方案。

## 3. 二维小变形 RKPM

### 3.1 类关系

现代二维实现以 `sin-cos/nsrkpmdev.py` 中的 `NSRKPMDEV` 为主干：

```text
QSsolver2D
└── NSRKPMDEV
    ├── NIRKPM   # 无 Taylor/NSNI 稳定化
    └── NSRKPM   # 完整材料 Taylor/NSNI 稳定化
```

`NSRKPMDEV` 负责网格、核函数、RKPM 形函数/梯度/Hessian、积分胞几何矩、边界约束、位移重构和偏量稳定化。两个派生类主要替换组装策略，从而保持方法比较中的几何与形函数实现一致。

### 3.2 三种离散策略

标准直接节点积分项为：

```text
K_DNI = sum_K V_K B_K^T C B_K
```

- `NIRKPM`：仅标准项；
- `NSRKPM`：Taylor/NSNI 稳定项使用完整材料通道；
- `NSRKPMDEV`：稳定项仅使用偏量材料通道。

## 4. 三维小变形 RKPM

`incompressible-block-3d/rkpm3d_common.py` 中的 `RKPM3DBase` 统一实现三维：

- Cartesian 粒子网格；
- 紧支撑核函数与多项式基；
- 形函数、梯度和 Hessian；
- 中心积分胞及几何矩；
- 三维稀疏刚度、边界约束和结果恢复；
- 再现性、条件数、误差和 VTK 输出。

三个方法类仅传入稳定化模式：

```text
NIRKPM3D     -> none
NSRKPM3D     -> full
NSRKPMDEV3D  -> deviatoric
```

UL 三维 punch 复用 `RKPM3DBase` 提供的参考节点、积分点、支持域、梯度、Hessian 和中心二阶矩，但不使用它的小变形刚度组装。

## 5. 更新拉格朗日公共核心

### 5.1 模块职责

| 模块 | 主要职责 |
| --- | --- |
| `voigt.py` | 二维/三维工程应变与应力 Voigt 转换 |
| `kinematics.py` | 平面应变嵌入、`F`、`F_,a`、`J`、空间梯度和偏量投影 |
| `material.py` | 材料能量、PK2/Cauchy 应力、空间材料响应、切线及其方向导数 |
| `assembly.py` | 标准空间残量、稳定化残量和一致全局切线组装 |
| `newton.py` | Newton 选项、直接/罚约束、线性增量、线搜索和迭代历史 |
| `__init__.py` | 对应用层暴露稳定公共接口 |

核心对象关系：

```text
二维/三维 RKPM 参考几何
          │
          ▼
UpdatedLagrangianRKPMAssembler
          │       ├── UpdatedLagrangianNeoHookean
          │       └── UpdatedLagrangianWangNeoHookean
          ▼
UpdatedLagrangianNewtonSolver
          │
          ▼
位移系数 + Newton 历史 + 积分点材料状态
```

### 5.2 每个积分点的状态更新

参考梯度记为 `G_I`，位移系数为 `d_I`。每次迭代执行：

1. 计算 `F = I + sum_I d_I ⊗ G_I` 和 `J=det(F)`；
2. 将参考梯度 push-forward 为当前空间梯度 `g_I=F^{-T}G_I`；
3. 计算材料能量、PK2 应力、Cauchy 应力和材料切线；
4. 组装标准残量 `omega * J * A:sigma`；
5. 按稳定化策略组装完整或仅等容 Taylor 修正；
6. 同时线性化 `J`、空间梯度、应力和高阶稳定化项；
7. 若 `J<=0`，拒绝该试探构形或载荷步。

积分胞形心作为展开点，因此归一化一阶矩为零；中心二阶矩进入高阶修正。NSRKPMDEV 不将近不可压缩的体积刚度带入稳定化通道。

## 6. UL Cook membrane 应用层

`cook_membrane_updated_lagrangian/run_cook_membrane_ul.py` 负责：

1. 建立梯形 Cook 几何和中心积分胞；
2. 根据分辨率构造 RKPM 数据；
3. 根据 `--method` 选择稳定化策略；
4. 根据 `--poisson-ratio` 或 `--bulk-modulus` 创建材料；
5. 构造右侧参考 dead traction；
6. 施加直接或罚边界；
7. 自适应推进载荷并在终端打印每次 Newton 残差；
8. 恢复位移、`J`、Cauchy 应力和压力；
9. 写出单算例结果及多网格收敛数据。

UL Cook 输出默认进入 `cook_membrane_updated_lagrangian/results_updated_lagrangian/`，不会写入 TL Cook 的 `results/`。

## 7. UL Wang 三维 punch 应用层

### 7.1 几何和离散

`WangPunchHalfUpdatedGeometry` 派生自 `RKPM3DBase`，重写半结构网格、中心积分胞和问题边界。full level `L` 对应半模型网格：

```text
(L/2+1) × (L+1) × (L/2+1)
```

例如 level 12 为 `7×13×7=637` 个节点。

### 7.2 进程级并行

`run_wang_punch_half_ul.py` 使用 `ProcessPoolExecutor`：

```text
调度器
├── NIRKPM / level L / 压力序列
├── NSRKPM / level L / 压力序列
└── NSRKPMDEV / level L / 压力序列
```

- 方法/网格组之间并行；
- 同组的压力值顺序计算，前一级解作为后一级初值；
- 每个进程将 OpenBLAS、OMP、MKL、NumExpr 线程数限制为 1，避免进程与 BLAS 双重超额并行；
- `--workers` 上限还受任务数和 `os.cpu_count()` 限制；
- `spawn` 上下文避免继承不安全的数值库线程状态；
- `--resume-existing` 从完整的 summary 和位移系数恢复。

### 7.3 后处理数据流

```text
积分点位移/应力/J
        │
        ├── p = -tr(sigma)/3
        │
        ▼
边界节点投影到最近积分层
        │
        ▼
规则网格三线性插值
        │
        ├── 变形外表面 PNG（各自 colorbar）
        └── 参考 STRUCTURED_GRID VTK 点字段
```

PNG 使用 `nodes + displacement` 作为绘图表面；VTK 使用参考节点作为 `POINTS`，并保存位移矢量，以便 ParaView 正确执行 `Warp By Vector`。

## 8. VTK 架构

公共接口位于 `common/write_rkpm_vtk.py`：

- `write_point_data_vtk()`：二维 structured/unstructured 点数据；
- `write_point_data_vtk_3d()`：三维 Cartesian `STRUCTURED_GRID`；
- `validate_vtk()`：验证网格和必要字段标记。

三维 punch 不复制 VTK 写出代码，而是把参考节点、节点位移、节点压力和节点六分量 Cauchy 应力传入公共三维接口。公共接口按 VTK 的 x-fastest 顺序重排坐标和所有点字段，避免数组字段与网格错位。

## 9. 结果目录和可追溯性

每个非线性算例目录至少应保存：

```text
nodes / integration_points
displacement_coefficients / reconstructed displacement
integration displacement / pressure / Cauchy stress / J
surface pressure / surface Cauchy stress（需要时）
newton_history.csv
summary.json
PNG/PDF/VTK 后处理文件
```

三维 punch 目录名编码方法、level、网格、压力和边界方式。汇总程序只读取 `summary.json`，因此不应手工复制 summary 到参数不一致的目录。

## 10. 测试架构

`tests/` 中与本次工作直接相关的测试包括：

- `test_updated_lagrangian.py`：二维材料、空间残量、稳定化和方向切线；
- `test_updated_lagrangian_3d.py`：三维材料、偏量投影和三维组装切线；
- `test_cook_membrane_updated_lagrangian.py`：Cook 几何、载荷和边界；
- `test_wang_punch_half_ul.py`：半模型体积、RKPM 再现、载荷合力、边界、并行分组、压力/张量投影和 common VTK 写出。

旧二维和三维小变形测试分别保留在各算例目录。当前总基线为 101 项测试。

## 11. 维护时的影响范围

| 修改位置 | 必须复核的范围 |
| --- | --- |
| `common/updated_lagrangian/material.py` | 二维/三维材料测试、Cook、Wang |
| `common/updated_lagrangian/assembly.py` | 方向切线、Newton 收敛、最小 `J` |
| `common/updated_lagrangian/newton.py` | 所有 UL 算例的残差历史和载荷续算 |
| `rkpm3d_common.py` | 三维小变形测试和 Wang 半模型 |
| `write_rkpm_vtk.py` | 旧三维块 VTK 和 Wang VTK |
| Cook/Wang 应用脚本 | 对应算例、汇总脚本和结果 schema |

维护提交前应检查：公式边界未串线、测试通过、结果目录未覆盖、压力符号一致、VTK 字段可读、文档命令可运行。

## 12. 当前技术边界

- 尚未正式打包，应用脚本仍使用 `sys.path` 接入公共模块。
- 依赖没有通过 `pyproject.toml` 或 lock 文件声明。
- 高阶稳定化和密集支持域在细网格下计算/内存成本较高。
- 多进程能并行方法或网格组，但单个大算例仍主要是单进程稀疏组装与直接求解。
- 结果目录较大，Git 跟踪策略尚未统一；删除前必须区分临时缓存和验证基准。
