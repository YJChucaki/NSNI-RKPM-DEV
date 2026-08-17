# NSNI-RKPM-DEV 程序功能与运行维护指南

> 更新日期：2026-08-17。本文面向程序使用者和后续维护者，列出当前可用功能、推荐命令、结果字段、ParaView 操作、测试方法和常见故障处理。

## 1. 项目功能概览

NSNI-RKPM-DEV 用于实现和比较三类再生核粒子法（RKPM）离散：

| 方法 | 直接节点积分 | Taylor/NSNI 稳定化 | 稳定化通道 |
| --- | --- | --- | --- |
| `NIRKPM` | 是 | 无 | 无 |
| `NSRKPM` | 是 | 有 | 完整体积 + 偏量 |
| `NSRKPMDEV` | 是 | 有 | 仅偏量/等容 |

当前支持：

- 二维、三维小变形线弹性；
- 二维和三维有限变形超弹性；
- Total Lagrangian 与 Updated Lagrangian 两套独立公式；
- 普通与近不可压缩材料；
- 直接和罚边界条件；
- 分步 Newton、自适应载荷、线搜索、续算和残差记录；
- TXT、CSV、JSON、Markdown、PNG、PDF 和 VTK 输出；
- 三维算例的方法/网格进程级并行。

## 2. 运行环境

### 2.1 当前可用环境

从仓库根目录执行：

```bash
source venv/bin/activate
python --version
```

也可以不激活环境，始终使用明确解释器：

```bash
venv/bin/python path/to/script.py
```

2026-08-17 实测环境：

- Python `3.10.12`；
- NumPy `2.2.6`；
- SciPy `1.15.3`；
- Matplotlib `3.10.9`。

当前 `venv/bin/activate` 已存在。若出现旧终端中的 `No such file or directory`，先确认当前目录确实是 `/home/enine/Documents/Python/NSNI-RKPM-DEV`，然后执行：

```bash
ls venv/bin/activate venv/bin/python
source venv/bin/activate
```

若出现 `ModuleNotFoundError: matplotlib`，说明调用的不是当前已配置环境；优先改为 `venv/bin/python`，不要假设任意名为 `python` 的解释器都包含项目依赖。

## 3. 小变形算例

### 3.1 二维正弦制造解

```bash
venv/bin/python sin-cos/nsni_pd_run.py
venv/bin/python sin-cos/analyze_sin_cos_convergence.py
venv/bin/python sin-cos/plot_rkpm_contours.py
```

用于验证分片统一、线性/二次再现、梯度、Hessian、误差收敛和三种稳定化策略。

### 3.2 二维线弹性悬臂梁

```bash
venv/bin/python cantilever/nsni_pd_run_cantilever.py
venv/bin/python cantilever/analyze_cantilever_convergence.py
venv/bin/python cantilever/plot_cantilever_contours.py
```

用于比较普通和近不可压缩材料下的位移、应力、压力和网格收敛。

### 3.3 驱动腔

```bash
venv/bin/python driven-cavity/nirkpm_driven_cavity.py
venv/bin/python driven-cavity/nsrkpm_driven_cavity.py
venv/bin/python driven-cavity/nsrkpmdev_driven_cavity.py
```

用于检查 RKPM 非插值边界约束和近不可压缩压力响应。

### 3.4 Patch Test

```bash
venv/bin/python patch-test/nsrkpmdev_patch_test.py --degree 1 --strict
```

`--strict` 会在再现、残量或求解误差超限时返回失败状态，适合维护后的快速数值验收。

### 3.5 三维不可压缩块

```bash
venv/bin/python incompressible-block-3d/validate_rkpm3d.py
venv/bin/python incompressible-block-3d/run_incompressible_block3d.py
venv/bin/python incompressible-block-3d/run_full_block3d.py
```

该目录还包含刚度秩、三维切片、收敛图和 VTK 后处理工具。

## 4. Total-Lagrangian 超弹性

原 TL 实现继续保留：

```text
common/hyperelastic/
cantilever_hyperelastic/
cook_membrane_hyperelastic/
wang_punch_hyperelastic/
```

例如 TL Cook membrane：

```bash
venv/bin/python cook_membrane_hyperelastic/run_cook_membrane.py \
  --resolutions 4,8,16
```

维护 UL 程序时不要修改这些文件来“同步公式”；TL 和 UL 的弱式、应力度量和切线构造不同。

## 5. Updated-Lagrangian Cook membrane

### 5.1 默认小算例

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py
```

默认运行 `4×4`、NSRKPMDEV、罚边界的 UL Cook 算例。

### 5.2 三种方法与直接边界

直接边界下分别运行三种方法：

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NIRKPM \
  --boundary-enforcement direct

venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPM \
  --boundary-enforcement direct

venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPMDEV \
  --boundary-enforcement direct
```

程序在终端逐项打印每个载荷步和 Newton 迭代的残差。完成后生成三方法直接边界对比：

```bash
venv/bin/python \
  cook_membrane_updated_lagrangian/collect_direct_method_comparison.py
```

### 5.3 指定 Poisson 比

保持剪切模量不变，使用 `nu=0.3`：

```bash
venv/bin/python cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12 --method NSRKPMDEV \
  --poisson-ratio 0.3 --boundary-enforcement direct
```

程序会由 `mu` 和 `nu` 换算体积模量，并在目录名中加入材料后缀，避免覆盖近不可压缩基准。

### 5.4 关键求解参数

| 参数 | 作用 |
| --- | --- |
| `--load-steps` | 名义载荷步数 |
| `--initial-load-increment` | 覆盖默认初始载荷增量 |
| `--load-increment-growth` | 成功后增量放大倍数 |
| `--maximum-load-increment` | 最大载荷增量 |
| `--minimum-load-increment` | 失败二分的停止下限 |
| `--max-iterations` | 单个载荷步最大 Newton 次数 |
| `--residual-tolerance` | 相对残差容限 |
| `--higher-tangent-step` | 稳定化材料高阶导数差分步长 |
| `--output-root` | 独立输出根目录 |

近不可压缩材料默认初始增量为 `min(1/load_steps, 0.05*mu/kappa)`，用于跨过零位移附近的强非线性区。不要为了加速而盲目增大该参数；应同时检查拒绝步、最终残差和最小 `J`。

## 6. Updated-Lagrangian Wang 三维 punch

### 6.1 半结构与参数

- 模型：`x>=0` 的 `1/2` 结构；
- 材料：Wang 可压缩 Neo-Hookean；
- 方法：`NIRKPM`、`NSRKPM`、`NSRKPMDEV`；
- 目标网格：full level `4、8、12`；
- 目标荷载：`80、160、240、320 MPa`；
- 主结果：`results_half_ul_recomputed_20260817/`。

### 6.2 三方法多进程计算

推荐命令：

```bash
venv/bin/python \
  wang_punch_updated_lagrangian_half/run_wang_punch_half_ul.py \
  --methods NIRKPM,NSRKPM,NSRKPMDEV \
  --levels 4,8,12 --pressures 80,160,240,320 \
  --workers 3 --boundary-enforcement penalty \
  --resume-existing \
  --output-root \
  wang_punch_updated_lagrangian_half/results_half_ul_recomputed_20260817
```

并行原则：不同方法/网格组并行，同组压力顺序续算。`--workers 3` 通常适合三方法并行；继续增加进程会增加内存占用，而且单个大算例不会因此自动拆分到多核。

### 6.3 断点续算

保留原输出目录并再次加入 `--resume-existing`。程序只会复用同时具有 `summary.json` 和 `displacement_coefficients_mm.txt` 的完整算例。不要手工创建空 summary 来绕过计算。

### 6.4 不重新求解的 surface 云图重绘

```bash
venv/bin/python \
  wang_punch_updated_lagrangian_half/run_wang_punch_half_ul.py \
  --replot-existing --levels 4,8,12 \
  --output-root \
  wang_punch_updated_lagrangian_half/results_half_ul_recomputed_20260817
```

位移和压力绘制在变形后的六个外表面；每个算例独立计算 colorbar 范围。该命令只读取现有结果，不进行 Newton 求解。

### 6.5 不重新求解的 VTK 导出

```bash
venv/bin/python \
  wang_punch_updated_lagrangian_half/run_wang_punch_half_ul.py \
  --export-vtk-existing --levels 4,8,12 \
  --output-root \
  wang_punch_updated_lagrangian_half/results_half_ul_recomputed_20260817
```

每个算例生成：

```text
displacement_pressure_fields.vtk
```

VTK 是 `STRUCTURED_GRID`，包含 `displacement`、`displacement_magnitude`、`hydrostatic_pressure` 和 `stress`。同时保存 `surface_cauchy_stress_mpa.txt`，六分量顺序为 `xx, yy, zz, xy, yz, zx`。

### 6.6 汇总与收敛图

```bash
venv/bin/python \
  wang_punch_updated_lagrangian_half/summarize_wang_punch_results.py \
  wang_punch_updated_lagrangian_half/results_half_ul_recomputed_20260817 \
  --levels 4,8,12

venv/bin/python \
  wang_punch_updated_lagrangian_half/plot_level_convergence.py
```

汇总脚本只读取所选 level 的 `summary.json`。level 16 临时或中断目录不会进入指定为 `4,8,12` 的结果。

## 7. ParaView 查看 VTK

1. 打开某算例的 `displacement_pressure_fields.vtk`；
2. 点击 `Apply`；
3. Representation 选择 `Surface`；
4. 压力云图选择 `hydrostatic_pressure`；
5. 位移模云图选择 `displacement_magnitude`；
6. 查看变形构形时添加 `Warp By Vector`；
7. Vectors 选择 `displacement`，Scale Factor 取 `1`；
8. 在 Warp 后对象上再次按压力或位移模着色。

VTK 的 `POINTS` 是参考坐标，不要在读入后再把坐标手工加一次位移，否则会造成双重变形。

## 8. 结果字段说明

### 8.1 Newton 历史

`newton_history.csv` 主要字段：

- `load_step`；
- `load_factor`；
- `iteration`；
- `residual_norm`；
- `relative_residual`；
- `increment_norm`；
- `step_length`；
- `minimum_jacobian`。

正常收敛不要求每次迭代严格单调，但接受步应在容限内结束；线搜索或载荷二分后恢复下降属于正常行为。若残差长期平台、反复达到最大迭代数或 `J` 接近零，应检查切线、载荷增量和边界条件，而不是只放宽容限。

### 8.2 三维 punch 压力

压力统一为：

```text
p = -tr(sigma) / 3
```

压缩为正。`integration_pressure_mpa.txt` 是积分点压力；`surface_pressure_mpa.txt` 是投影到节点后的 surface/VTK 压力。比较 PNG、TXT 和 VTK 范围时必须比较同一种场。

### 8.3 位移

- `displacement_coefficients_mm.txt`：RKPM 非插值未知系数；
- `displacement_mm.txt`：节点处重构物理位移；
- `integration_displacement_mm.txt`：积分点重构位移。

云图和 VTK 使用 `displacement_mm.txt`，不能直接把系数当作节点物理位移。

## 9. 测试与交付检查

完整测试：

```bash
venv/bin/python -m unittest discover -s tests
venv/bin/python -m unittest discover -s sin-cos -p 'test_*.py'
venv/bin/python -m unittest discover -s driven-cavity -p 'test_*.py'
venv/bin/python -m unittest discover -s incompressible-block-3d -p 'test_*.py'
```

当前基线为 101 项全部通过。只修改 UL 核心时，至少先运行：

```bash
venv/bin/python -m unittest \
  tests.test_updated_lagrangian \
  tests.test_updated_lagrangian_3d \
  tests.test_cook_membrane_updated_lagrangian \
  tests.test_wang_punch_half_ul
```

交付前还应确认：

- 最终相对残差满足设定容限；
- 所有积分点 `J>0`；
- 直接边界误差或罚边界误差在可接受范围；
- 载荷合力与几何面积一致；
- summary 中材料、网格、边界和荷载与目录名一致；
- PNG 使用 surface，且方法之间没有错误共享 colorbar；
- VTK 通过 common 校验并可在 ParaView 打开。

## 10. 性能维护建议

- 三种方法并行优先使用 `--workers 3`；
- 保持每个进程的 BLAS 线程数为 1，避免 CPU 超额订阅；
- 同一方法的压力必须顺序续算，不能把四个压力完全拆散并行；
- 大网格先跑单一方法和最低压力，估算内存与单步时间；
- 使用 `--resume-existing`，避免因中断重复已完成算例；
- PNG 重绘和 VTK 导出使用专用选项，不要重跑 Newton；
- level 16 以上计算前检查可用内存，当前代码尚未实现单算例的分布式并行。

## 11. 常见问题

### 11.1 `venv/bin/activate` 不存在

确认仓库路径和 `venv/` 是否完整。当前工作区已具有该文件；若在其他副本中缺失，需要重新建立环境，不能只复制 `activate` 文件。

### 11.2 `ModuleNotFoundError: matplotlib`

使用了错误解释器。执行：

```bash
venv/bin/python -c "import numpy, scipy, matplotlib"
```

通过后再用同一个 `venv/bin/python` 运行算例。

### 11.3 三维计算很慢

RKPM 支持域、Hessian、高阶稳定化、稀疏切线和 Newton 多次重组装共同决定成本。多进程只能并行独立算例；level 加倍会显著增加节点、自由度、支持域和内存，不能按线性时间估计。

### 11.4 NSRKPMDEV 细网格点值不是单调收敛

局部 punch 荷载下的中心点位移对支持域和稳定化敏感。先检查残差、`J`、边界误差、加载面积和独立重算；这些均正常时，轻微非单调不等同于程序错误。

### 11.5 VTK 中看不到变形

VTK 默认显示参考网格。添加 `Warp By Vector` 并选择 `displacement`；不要改为点显示，Representation 应使用 `Surface`。

## 12. 文档维护约定

- 开发完成情况和测试数字更新到 `DEVELOPMENT_PROGRESS.md`；
- 模块依赖、公式边界和数据流更新到 `PROGRAM_ARCHITECTURE.md`；
- 用户命令、参数、结果字段和故障处理更新到本文件；
- 算例特有的数值结果保留在各结果目录报告中，不在三份顶层文档复制完整表格；
- 命令行参数变化时，同步修改算例 README 和本文件；
- 测试数量只记录实际执行结果，不根据测试文件数估算。
