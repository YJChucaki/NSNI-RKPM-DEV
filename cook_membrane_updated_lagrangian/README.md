# Cook membrane：更新拉格朗日 RKPM

本目录是独立的更新拉格朗日（空间弱式）Cook membrane 算例，不会导入或修改
`common/hyperelastic` 中的完全拉格朗日组装器。核心实现位于
`common/updated_lagrangian`。

实现对应给定推导：

- 标准项使用当前构形中的 Cauchy 应力：`omega * J * A:sigma`；
- NSRKPMDEV 稳定项仅使用等容 Cauchy 应力梯度；
- 一致切线包含 `J`、空间试函数梯度、等容应力梯度及材料三阶导数的变化；
- 积分点取每个物理积分胞的形心，因而展开点处一阶矩严格为零；
- 体积通道不作 Taylor 稳定化，避免近不可压缩条件下的高阶体积锁定。

运行默认 4x4 NSRKPMDEV 算例：

```bash
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py
```

运行网格序列或关闭稳定化：

```bash
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,6,8 --method NSRKPMDEV

python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4 --method NIRKPM
```

结果写入 `results_updated_lagrangian`，与原完全拉格朗日算例的 `results` 分离。

原近不可压缩材料、直接边界、三方法网格对比可分别运行：

```bash
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NIRKPM --boundary-enforcement direct
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPM --boundary-enforcement direct
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,8,12,16 --method NSRKPMDEV --boundary-enforcement direct
python3 cook_membrane_updated_lagrangian/collect_direct_method_comparison.py
```

默认初始载荷增量取 `min(1/load_steps, 0.05*mu/kappa)`，用于跨过近不可压缩
模型在零位移附近的强非线性边界层；后续采用 secant predictor 并快速放大增量。
可用 `--initial-load-increment` 覆盖该值。

保持剪切模量不变并改用指定泊松比时，可用：

```bash
python3 cook_membrane_updated_lagrangian/run_cook_membrane_ul.py \
  --resolutions 4,6,8 --poisson-ratio 0.3
```

此时程序根据 `nu` 自动换算体积模量，并将结果写入带 `-nu0.3` 后缀的目录，
不会覆盖近不可压缩基准结果。

已有多个网格结果时可汇总收敛表和曲线：

```bash
python3 cook_membrane_updated_lagrangian/collect_results.py
```
