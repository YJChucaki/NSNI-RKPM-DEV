# NSRKPMDEV 方法说明

`NSRKPMDEV` 是本算例新增的二维线弹性 RKPM 求解器。名称表示：标准 Reproducing Kernel Particle Method 节点积分，并且只对偏量部分施加自然稳定节点积分的泰勒稳定项。

## 1. 与原实现的区别

- 使用标量 RKPM 形函数 `N_I(x)`，满足分片统一和多项式再现条件，不再把位移差型 `Phi` 当作 RKPM 插值形函数。
- 显式计算 `N_I` 的一阶、二阶空间导数，用于应变矩阵和泰勒稳定项。
- 采用对称 Galerkin 节点积分组装全局刚度矩阵。
- 物理域节点积分单元由 Voronoi 区域裁剪到矩形物理域得到。
- 物理边界位移通过 RKPM 形函数约束和拉格朗日乘子精确施加；ghost 粒子仅提供完整支持域。
- 完整材料矩阵 `C` 只用于基础节点积分项；泰勒稳定项仅使用 `C_dev`，不对体积刚度进行额外稳定化。
- 线弹性问题直接求解一次稀疏线性方程，不再使用有限差分 Jacobian 迭代。

## 2. RKPM 形函数

对积分点 `x` 及其支持域节点 `x_I`，定义 `r_I=x_I-x`、多项式基 `p(r_I)`、B-spline 核函数 `w_I` 和粒子体积 `V_I`：

```text
M(x) = sum_I p(r_I) p(r_I)^T w_I V_I
N_I(x) = p(0)^T M(x)^(-1) p(r_I) w_I V_I
```

代码对 `M`、`M^(-1)`、`p` 和 `w` 进行解析微分，得到 `N_I,a` 和 `N_I,ab`。支持一次和二次多项式基。

## 3. 偏量泰勒稳定化

基础直接节点积分使用完整材料矩阵：

```text
K_DNI = sum_J V_J B_J^T C B_J
```

材料矩阵按三维偏量/体积能在二维平面应变中的限制形式分解：

```text
C = C_vol + C_dev
C_vol = K * [1, 1, 0]^T [1, 1, 0]
```

节点域内只对偏应变作一阶泰勒展开。若 `m_J,a` 和 `M_J,ab` 分别为节点域关于节点的一、二阶归一化几何矩，则稳定项为：

```text
K_stab = sum_J V_J * {
    m_J,a [B_J,a^T C_dev B_J + B_J^T C_dev B_J,a]
  + M_J,ab B_J,a^T C_dev B_J,b
}
```

对称内部节点域的一阶矩为零，只剩二阶矩项。完整刚度为 `K=K_DNI+gamma*K_stab`，当前 `gamma=1.0`。

这种分解遵循选择性稳定化思想：基础项保留完整材料响应，稳定项排除体积高刚度模态，以减少体积锁死风险。

## 4. 运行

`nsni_pd_run.py` 已默认选择：

```python
solver_list = np.array(['NSRKPMDEV'])
```

运行：

```powershell
& "D:\python\python.exe" "D:\CODE\NSNI-PD-MANUFACTURESOLUTION (1)\NSNI-PD-manufacture-2D-sin-cos\nsni_pd_run.py"
```

结果目录中额外包含：

- `disp.txt`：RKPM 形函数重构后的物理位移。
- `disp_coeff.txt`：非插值 RKPM 的节点参数。
- `RKPM_diagnostics.txt`：形函数再现误差和矩矩阵最大条件数。

## 5. 验证

运行：

```powershell
cd "D:\CODE\NSNI-PD-MANUFACTURESOLUTION (1)\NSNI-PD-manufacture-2D-sin-cos"
& "D:\python\python.exe" -m unittest -v test_nsrkpmdev.py
```

测试内容包括：

- 分片统一、线性函数和线性梯度再现；
- 二次基对二次函数值、梯度和 Hessian 的再现；
- 全局刚度矩阵对称性；
- 稀疏线性方程残差和位移误差有限性。

## 6. 主要源码

- `nsrkpmdev.py`：新方法完整实现。
- `nsni_pd_libs.py`：通过模块延迟加载暴露 `NSRKPMDEV`。
- `nsni_pd_run.py`：新增求解器分支并设置为默认方法。
- `test_nsrkpmdev.py`：确定性小网格验证。

## 7. 参考依据

- Nguyen, Tanaka, Bui, "An improved natural stabilized nodal integration for locking-related materials in meshfree methods," IJNME, 2024, DOI: 10.1002/nme.7584。
- Chen, Wu, Yoon, You, "A stabilized conforming nodal integration for Galerkin mesh-free methods," IJNME, 2001。
