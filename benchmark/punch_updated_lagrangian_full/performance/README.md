# CPU 数量 vs Wall Time 测试

本目录实现装配与线性求解完全隔离的 strong-scaling 测试。装配脚本不会调用
Pardiso；求解脚本只读取已经导出的 `K` 和 `rhs`，不会导入 RKPM 或执行装配。
每个线程数都使用独立 Python 进程，因此 Taichi 和 MKL/Pardiso 的线程池在计时前
按目标值创建。

以下命令使用仓库虚拟环境。先选择已收敛的 `NSRKPMDEV, p=320 MPa` 结果目录：

```bash
STATE=benchmark/punch_updated_lagrangian_full/result/NSRKPMDEV-punch_tet4_uniform_33-33x33x17-p320MPa-direct
PYTHON=venv/bin/python
```

执行 Taichi CPU 装配测试（Residual-only 和 Residual + Tangent）：

```bash
$PYTHON benchmark/punch_updated_lagrangian_full/performance/benchmark_assembly.py \
  --state "$STATE" --threads 1,2,4,8,16,32,64 --pin
```

从完全相同的非线性状态导出固定约束系统：

```bash
$PYTHON benchmark/punch_updated_lagrangian_full/performance/export_linear_system.py \
  --state "$STATE"
```

执行 Pardiso 与 `TaichiLinearSystemSolver` 完整求解对比。每次 Pardiso 正式重复均
清除已有 factorization；Taichi 每次重新执行矩阵传输、排序、分解和求解：

```bash
$PYTHON benchmark/punch_updated_lagrangian_full/performance/benchmark_linear_solver.py \
  --matrix benchmark/punch_updated_lagrangian_full/performance/data/linear_system/K_33.npz \
  --rhs benchmark/punch_updated_lagrangian_full/performance/data/linear_system/rhs_33.npy \
  --threads 1,2,4,8,16,32,64 --solvers pardiso,taichi --mode full --pin
```

两个求解器默认都会运行，因此 `--solvers pardiso,taichi` 可以省略。若只需其中一个，
使用 `--solvers pardiso` 或 `--solvers taichi`。Taichi 默认采用 `LU/COLAMD`，可以用
`--taichi-solver-type` 和 `--taichi-ordering` 修改。

若需额外测 Pardiso 固定分解后的 phase 33 backsolve，使用 `--mode both`。默认重复次数为
1–16 线程 10 次、32–64 线程 7 次；可用 `--repeats 5` 统一覆盖。装配 warm-up
默认 2 次，求解 warm-up 默认 1 次。

生成 scaling 图：

```bash
$PYTHON benchmark/punch_updated_lagrangian_full/performance/plot_scaling.py
```

输出包括 `assembly_raw.csv`、`assembly_summary.csv`、`solver_raw.csv`、
`solver_summary.csv`、机器/协议 metadata，以及 wall time、speedup、efficiency 和
assembly-vs-solver 图片。若同时测试 17 与 33 网格，请为每个网格指定不同
`--output-dir`，或在汇总前合并同结构 CSV。

`--pin` 按当前进程可用 CPU 集合选择前 N 个逻辑 CPU。正式 NUMA 测试如需特定
socket/memory policy，应在外层使用 `numactl`，并保留生成的 `lscpu` metadata。

## 现有数据的 CPU 效率分析

中文综合图保存在 `data/cpu_analysis/taichi_pardiso_cpu_analysis.png`，
同名 SVG 为矢量版本。复现命令：

```bash
MPLBACKEND=Agg venv/bin/python benchmark/punch_updated_lagrangian_full/performance/plot_scaling.py \
  --output-dir benchmark/punch_updated_lagrangian_full/performance/data/cpu_analysis
```

综合图包含耗时、加速比、并行效率和相邻线程配置的耗时降幅。
加速比为 `T(1)/T(p)`，效率为 `T(1)/(p*T(p))`，相邻降幅为
`1-T(p)/T(p_previous)`；负降幅表示增加线程后变慢。
耗时使用重复测试中位数，阴影为最小–最大值，不是置信区间。
装配和求解分别计时，不能把两者之和当作已测得的完整非线性分析耗时。

当前数据为 `punch_tet4_uniform_33.msh`、NSRKPMDEV、320 MPa；求解系统
有 52,272 个自由度和 12,729,582 个非零元。机器为 AMD Ryzen Threadripper
PRO 9985WX（64 物理核、128 逻辑 CPU），测试启用了 CPU affinity。
横轴表示配置的线程数，不是实测 CPU 利用率。
装配预热 2 次、重复 10 次（1–16 线程）或 7 次（32–64 线程）；
求解预热 1 次、每种线程数重复 3 次。

| 线程数 | Taichi R+K / s | 装配加速比 | 装配效率 | PARDISO full / s | 求解加速比 | 求解效率 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.706 | 1.00 | 100.0% | 13.198 | 1.00 | 100.0% |
| 2 | 3.557 | 1.88 | 94.2% | 7.972 | 1.66 | 82.8% |
| 4 | 2.143 | 3.13 | 78.2% | 4.581 | 2.88 | 72.0% |
| 8 | 1.075 | 6.24 | 78.0% | 2.738 | 4.82 | 60.2% |
| 16 | 0.690 | 9.71 | 60.7% | 2.212 | 5.97 | 37.3% |
| 32 | 0.398 | 16.87 | 52.7% | 2.287 | 5.77 | 18.0% |
| 64 | 0.338 | 19.81 | 31.0% | 6.200 | 2.13 | 3.3% |

装配在已测试配置中以 64 线程最快，但从 32 增至 64 线程仅再降低
14.9% 耗时，32 线程是资源效率与速度之间的可选折中。
PARDISO 在 16 线程时中位耗时最低；32 线程比 16 线程慢 3.4%，
两者样本范围重叠且各仅重复 3 次，不能据此断言差异显著。
64 线程比 16 线程慢约 2.80 倍，不适合本次测试的求解阶段。
这些建议仅适用于当前矩阵和机器；现有数据不足以确定高线程数退化的具体原因。
