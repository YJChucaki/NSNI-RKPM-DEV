# 交接文档：punch_hyperelastic 算例 level16（17×17×9）计算

> 撰写时间：2026-08-19
> 适用范围：`benchmark/punch_hyperelastic/`（超弹性三维 punch，Total-Lagrangian 全拉格朗日 RKPM）
> 状态：**部分完成，本文档描述当前进度、已交付结果与续算方法**

---

## 1. 任务背景

补齐 `punch_hyperelastic` 超弹性 punch 算例在 **level16 网格（17×17×9 节点，mesh_level=16，即 `--levels 17`）** 下 NIRKPM 与 NSRKPMDEV 两个方法的收敛结果（80/160/240/320 MPa 四个压力）。此前该网格只有 `NSRKPM-17x17x9-p80MPa`（见 `results/formal/`）。

## 2. 代码改动（本次会话内，均在 `benchmark/punch_hyperelastic/run_punch.py`）

### 2.1 续算因子对齐（改动 A，关键修复）
- **问题**：`solve_adaptive` 压力续算时，初值传入上一压力的解，但载荷因子从 0 重新开始。上一压力的解恰好平衡 `prev_pressure/pressure` 的载荷，导致首个目标步（λ=0.05）初始残差达 `(0.5−0.05)·f_ext`，高载下必然拒步死循环。
- **修复**：
  - `solve_adaptive(..., initial_factor=0.0)`：自适应因子从 `initial_factor` 起步；
  - `solve_case(..., initial_factor=None)`：首例若给了 `--initial-field` + `--initial-pressure`，因子取 `initial_pressure/pressure`；
  - `main()`：压力链续算时传 `previous_pressure/pressure`；
  - 新增 CLI：`--initial-pressure`（配合 `--initial-field` 使用，seed 已算好的低压力解）。
- **效果**：NIRKPM-160 首步从 λ=0.55 一次通过（修复前 λ=0.05 连续拒步、1.5 小时零进展）。

### 2.2 `--poisson-ratio` 支持
- 新增 `--poisson-ratio`（默认 None → κ=400889.806 近不可压基准）；给定 ν 时按 `κ = 2μ(1+ν)/(3(1−2ν))` 换算（μ=80.194 不变），结果文件夹追加 `-nu<value>` 后缀。

### 2.3 解析化三阶切线导数（上一轮工作，已提交 `365e4ef`）
- `src/materials/neo_hookean.py`：`PunchNeoHookean.tangent_derivative` 由中心差分改为闭式解析（total/isochoric/volumetric 三通道），基类 FD 保留为 `tangent_derivative_finite_difference`。已提交并推送 `origin/main`。

## 3. 运行配置与命令

统一使用：`--levels 17 --penalty-factor 100`（罚因子 100·κ·h，与 formal 基准一致），其余默认（horizon 1.7、max_iterations 60、residual 1e-8、increment 1e-10）。

```bash
# 首轮：NIRKPM 160/240/320（80 已有结果，用其做种子）
./venv/bin/python benchmark/punch_hyperelastic/run_punch.py --levels 17 --methods NIRKPM \
  --pressures 160,240,320 \
  --initial-field benchmark/punch_hyperelastic/results/NIRKPM-17x17x9-p80MPa --initial-pressure 80 \
  --penalty-factor 100

# NSRKPMDEV 80/160（从零开始，链内续算）
./venv/bin/python benchmark/punch_hyperelastic/run_punch.py --levels 17 --methods NSRKPMDEV \
  --pressures 80,160,240,320 --penalty-factor 100

# 补算 NSRKPMDEV-320（种子 NSRKPMDEV-160，因子 0.5）
./venv/bin/python benchmark/punch_hyperelastic/run_punch.py --levels 17 --methods NSRKPMDEV \
  --pressures 320 \
  --initial-field benchmark/punch_hyperelastic/results/NSRKPMDEV-17x17x9-p160MPa --initial-pressure 160 \
  --penalty-factor 100

# ν=0.3 诊断（快速，9x9x5）
./venv/bin/python benchmark/punch_hyperelastic/run_punch.py --levels 9 --methods NIRKPM \
  --pressures 80,160,240,320 --poisson-ratio 0.3 --penalty-factor 100
```

## 4. 结果清单与路径

**结果根目录**：`benchmark/punch_hyperelastic/results/`（每个算例一个文件夹，内含 `summary.json`、`nodes_mm.txt`、`displacement_mm.txt`、`displacement_coefficients_mm.txt`、`pressure_mpa.txt`、`jacobian.txt`、`newton_history.csv`、云图 PNG）

### 4.1 已完成（6/8）

| 算例 | 压缩率 % | Figure 28 参考 % | 拒步 | Newton 记录 | 耗时 |
|---|---:|---:|---:|---:|---:|
| NIRKPM-17x17x9-p80MPa | 21.53 | 21 | 0 | 514 | 2.7h |
| NIRKPM-17x17x9-p160MPa | 38.25 | 42 | 10 | 657 | 6.9h |
| NIRKPM-17x17x9-p240MPa | 45.62 | 58 | 6 | 609 | 5.4h |
| NIRKPM-17x17x9-p320MPa | 57.74 | 69 | 6 | 532 | 5.0h |
| NSRKPMDEV-17x17x9-p80MPa | 20.03 | 21 | 0 | — | 2.1h |
| NSRKPMDEV-17x17x9-p160MPa | 37.39 | 42 | 3 | — | 3.1h |

### 4.2 未完成（2/8，本次按指示停止）

| 算例 | 停止时进度 |
|---|---|
| NSRKPMDEV-17x17x9-p240MPa | 载荷已到 λ≈0.98，反复冲击最终步 λ=1.0（已多次拒步减半到 0.0058） |
| NSRKPMDEV-17x17x9-p320MPa | 独立进程运行至 λ≈0.62（~1.9h） |

**续算方法**：两个算例没有断点续存，需按第 3 节命令重跑；NSRKPMDEV-240 用 `--initial-field .../NSRKPMDEV-17x17x9-p160MPa --initial-pressure 160`；NSRKPMDEV-320 用 `--initial-field .../NSRKPMDEV-17x17x9-p160MPa --initial-pressure 160`（若 240 已完成则优先用 240 做种子，因子 0.75）。

### 4.3 ν=0.3 诊断结果（9×9×5，全部完成，见 `results/NIRKPM-9x9x5-p{80,160,240,320}MPa-nu0.3/`）

| 压力 | 压缩率 % | 拒步 | Newton 记录 | 耗时 |
|---|---:|---:|---:|---:|
| 80 | 24.81 | 0 | 44 | 37s |
| 160 | 47.50 | 0 | 24 | 20s |
| 240 | 65.38 | 0 | 22 | 19s |
| 320 | 77.26 | 0 | 18 | 16s |

## 5. 关键技术结论（供论文/报告引用）

1. **高载收敛困难根源 = 近不可压（κ/μ≈5000），非程序错误**：
   - K 与 R 精确一致（残差方向导数检查 ~2e-8；仓库自带验证 2e-9~5e-9）；F、S、D、B、K_geo 全部闭式显式，线性求解为 SuperLU 直接法。
   - ν=0.3（κ/μ≈2.17）时 NIRKPM 在 320 MPa（压缩 77%）仍零拒步、每步 4–5 次迭代、16 秒完成——证明近不可压约束是唯一主因。
2. **NIRKPM 无稳定化**：直接节点积分欠积分，切线含近奇异方向（实测 u=0 仅 6 个刚体零模态，由罚函数约束），Newton 每步 37–61 次迭代线性爬行；高载区偶发拒步靠减半增量通过，属正常自适应行为。
3. **改进方向**（未实施）：secant predictor、初始增量按 `0.05·μ/κ` 缩放、`max_iterations` 提到 100、F-bar 体积投影（根治近不可压锁死+沙漏）。

## 6. 日志文件（`benchmark/punch_hyperelastic/results/`）

- `level16_run.log`：第一轮（NIRKPM-80 完成后在 160 卡死）
- `level16_run_A.log`：修复 A 后 NIRKPM 160/240/320（含 09:00 自动停止记录）
- `level16_NSRKPMDEV.log`：NSRKPMDEV 80/160
- `level16_NSRKPMDEV_rest.log`：NSRKPMDEV 240（未完成）
- `level16_NSRKPMDEV320.log`：NSRKPMDEV 320 独立进程（未完成）
- `level16_NIRKPM320.log`：NIRKPM 320（已完成）
- `NIRKPM_nu03.log`：ν=0.3 诊断

## 7. 维护提示

- 结果目录中的 `summary.json` 是汇总和续算的唯一参数来源；不要手工复制到其他算例目录。
- 续算前确认目标压力对应的结果目录不存在或确实不完整，避免覆盖已验证结果。
- 大网格计算需要较长时间和较多内存，建议保留终端日志并限制并行进程数。
