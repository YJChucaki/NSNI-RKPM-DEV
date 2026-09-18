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
