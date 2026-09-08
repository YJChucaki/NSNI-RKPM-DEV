# Neo-Hookean 超弹性悬臂梁

本算例沿用 `cantilever` 的二维平面应变几何和端部抛物线剪力：

- 梁域：`0 <= X <= 48`、`-6 <= Y <= 6`；
- 左端粒子的两个位移系数直接置零并消元；
- 右端施加参考构形 dead traction，竖向合力 `P=+1000`（向上）；
- 材料：解耦可压缩 Neo-Hookean；
- 离散：NSRKPMDEV，只对等容通道进行完整积分胞矩稳定化；
- 求解：Total Lagrangian、分步 Newton、直接系数边界、回溯
  line search。

原线性 `cantilever` 把解析位移施加到四条边。本算例改为真正的“左端夹持、
右端受力”边值问题，因此不再有可直接比较的 Timoshenko 精确位移。
RKPM 形函数不具有 Kronecker 插值性，因此“直接边界”精确固定的是左端粒子
系数；重构后的左端物理位移一般仍有一个很小但非零的误差，程序会将其写入
`run_summary.txt`。

## 运行

快速验证：

```powershell
python benchmark/cantilever_hyperelastic/run_cantilever_hyperelastic.py --spacing 2 --load-steps 8
```

默认网格与原算例一致，粒子间距为 1：

```powershell
python benchmark/cantilever_hyperelastic/run_cantilever_hyperelastic.py
```

主要参数：

```text
--young-modulus       Young 模量，默认 1e5
--poisson-ratio       Poisson 比，默认 0.3，且必须小于 0.5
--load                端部竖向合力，默认 +1000
--method              NIRKPM、NSRKPM 或 NSRKPMDEV
--spacing             粒子间距，默认 1
--load-steps          载荷步数，默认 1，以保留较完整的 Newton 残差序列
--load-step-exponent  幂次载荷延续指数，默认 1
--load-predictor      使用相邻收敛载荷步的割线预测器
--stabilization-scale 等容稳定化系数，默认 1
--mesh-type           uniform 或 nonuniform
```

## 输出

结果写入 `benchmark/cantilever_hyperelastic/results/...`：

- `nodes.txt`：参考坐标；
- `disp.txt`：RKPM 重构位移；
- `disp_coeff.txt`：非插值 RKPM 位移系数；
- `newton_history.csv`：每次 Newton 迭代的残差、增量、步长和最小 `J`；
- `quadratic_convergence.txt`：逐载荷步的二次收敛检查；
- `displacement_contours.png`：`u_x`、`u_y` 和位移模云图；
- `newton_residual_history.png`：各载荷步残差历史；
- `pressure.txt`：当前构形 Cauchy 压力 `p=-tr(sigma)/3`；
- `pressure_contour.png`：压力云图；
- `run_summary.txt`：参数和最终诊断量。

二次收敛用末段全步 Newton 迭代检查：

```text
q_k = r_(k+1) / r_k^2
p_k = log(r_(k+1)/r_k) / log(r_k/r_(k-1))
```

其中 `p_k -> 2` 表示残差观测到二次收敛；`q_k` 用于辅助判断二次型下降。
发生 line search 截断的迭代不会被用来判断标准 Newton 的局部收敛阶。

脚本还对最终自由自由度残量和切线做随机方向中心差分。若方向导数相对误差接近
机器精度，说明材料和稳定化切线是一致的，具备局部二次 Newton 收敛
的必要条件。若迭代过快进入浮点残差平台，报告会明确区分“切线一致性通过”和
“残差序列是否实际解析出 `p≈2`”。

本算例采用可压缩罚体积能，并要求 `-1 < nu < 0.5`。对于 `nu=0.4999`
这类近不可压缩输入，建议使用较小的初始载荷增量和割线预测器，例如：

```powershell
python benchmark/cantilever_hyperelastic/run_cantilever_hyperelastic.py --poisson-ratio 0.4999 --load-steps 20 --load-step-exponent 2 --load-predictor --residual-tolerance 1e-6
```
