# Complete-polynomial RKPM manufactured solution

This example uses a complete cubic displacement field on
`[-1,1] x [-1,1]`.  For each component,

```text
u_i = c_i0 + c_ix x + c_iy y + c_ixx x^2 + c_ixy xy + c_iyy y^2
    + c_ixxx x^3 + c_ixxy x^2y + c_ixyy xy^2 + c_iyyy y^3.
```

Thus every monomial through total degree three is present.  The spatially
linear body force is evaluated analytically from the plane-strain Navier
equations.  Defaults are a uniform grid, direct Dirichlet enforcement, no
ghost nodes, `nu=0.3`, explicit RKPM derivatives and `delta=1.75h`.

Run the default five refinement levels and plot the relative error:

```bash
python3 benchmark/complete-polynomial/nsrkpm_run_complete_polynomial.py
python3 benchmark/complete-polynomial/plot_complete_polynomial_convergence.py
```

The reported relative `H1` error is the gradient-only seminorm

```text
sqrt(integral |grad(u_h)-grad(u)|^2 / integral |grad(u)|^2).
```

The former full norm containing displacement and gradient terms is retained as
`H1_full_error_disp.txt`. Plot the gradient-only error after running the case:

```bash
python3 benchmark/complete-polynomial/plot_complete_polynomial_convergence.py --norm H1
```

Plot the relative `L2` and gradient-only `H1` convergence results side by
side with:

```bash
python3 benchmark/complete-polynomial/plot_complete_polynomial_l2_h1_convergence.py
```

Additional levels can be appended without overwriting existing levels:

```bash
python3 benchmark/complete-polynomial/nsrkpm_run_complete_polynomial.py --levels 5
python3 benchmark/complete-polynomial/plot_complete_polynomial_convergence.py
```

## 二维张量积 B-spline（方形影响域）

以下程序保持线性 RK 基、`a/h=1.75`、均布节点、直接边界、无 ghost 节点，
分别计算二次与三次完备多项式解析解下的 NIRKPM、NSRKPM 和 NSRKPMDEV：

```bash
python3 benchmark/complete-polynomial/run_tensor_product_polynomial_convergence.py
python3 benchmark/complete-polynomial/plot_tensor_product_polynomial_convergence.py
```

核函数为

```text
W_I(x,y) = W(|x-x_I|/a_x) W(|y-y_I|/a_y),  a_x=a_y=1.75h
```

因此影响域是轴对齐正方形。圆形径向核仍是其他算例的默认设置，只有显式传入
`Kernel_geometry="tensor-product"` 时才启用方形核。

五级网格的拟合收敛阶如下：

| 解析解 | 方法 | 相对 L2 阶 | 梯度 H1 阶 |
|---|---|---:|---:|
| 二次 | NIRKPM | 1.978058 | 1.312738 |
| 二次 | NSRKPM | 1.918931 | 1.467003 |
| 二次 | NSRKPMDEV | 1.971271 | 1.468459 |
| 三次 | NIRKPM | 1.966056 | 1.279661 |
| 三次 | NSRKPM | 1.906004 | 1.443924 |
| 三次 | NSRKPMDEV | 1.950228 | 1.449219 |
