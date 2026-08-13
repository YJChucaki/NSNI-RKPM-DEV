# `PK2_isochoric_stabilization_derivation_codegen.tex` 审查结论

## 总体结论

文档的 Total Lagrangian 运动学、功共轭 Voigt 约定、解耦 Neo-Hookean
PK2 应力、`dS/dE` 材料切线、普通材料/几何刚度以及零一阶矩条件下的稳定
残量和一致线性化，主体推导正确，可以作为实现依据。

但它不能不加修改地用于当前仓库。最重要的原因是文档在稳定项推导中假设

```text
int(cell) (X - X_K) dV = 0
```

而当前程序的边界裁剪胞和非均匀 Voronoi 胞通常不满足这个条件。

## 已核对正确的部分

- `S = 2 d(Psi)/dC = d(Psi)/dE` 的应力定义；
- `S_vol = J U'(J) C^{-1}`；
- 等容 PK2 应力满足 `S_iso:C = 0`，推前后的 Kirchhoff 应力无迹；
- `B_green(F,g)` 和
  `B_green(F_,a,g) + B_green(F,h_,a)`；
- Neo-Hookean 能量
  `mu/2*(J^(-2/3) I1 - 3) + kappa/2*(ln J)^2`；
- `S_iso`、`S_vol` 及文中给出的两个切线方向作用；
- 普通 Total Lagrangian 切线中的材料刚度和初应力几何刚度；
- 当稳定残量采用 `B_,a^T D_iso e_,b` 时，严格方向导数确实包含
  `d(D_iso)/d(e)` 的高阶材料项；
- 平面应变仍采用三维材料分裂，活动 Voigt 索引为 `[0, 1, 3]`。

这些材料公式已经通过能量--应力、应力--切线、刚体转动和小变形切线数值
测试。

## 必须修正或补充的部分

### 1. 非零一阶积分矩

若 Taylor 展开点仍取粒子 `X_K`，定义归一化一阶矩

```text
m^a = 1/w * int(cell) xi_a dV
```

则等容 Taylor 弱式除文中的二阶矩项外，还应包含

```text
w m^a delta(E)_,a : S_iso
w m^b delta(E)     : S_iso_,b
```

完整的局部残量应为

```text
r_I = w B_I^T s
    + gamma*w*m^a * B_I,a^T s_iso
    + gamma*w*m^b * B_I^T   s_iso,b
    + gamma*w*M^ab* B_I,a^T s_iso,b
```

当前线性代码中的两个一阶矩刚度项正是前两项线性化后的结果。后续有限变形
组装必须保留它们及其完整方向导数，或者改在积分胞形心展开并在形心重新计算
RKPM 形函数和导数。

### 2. 材料入口不能只接收 `E`

由 `C = I + 2E` 得到的 `sqrt(det(C))` 只能恢复 `abs(det(F))`，无法识别
`det(F) < 0` 的翻转构形。实际主接口应接收 `F`，先验证 `det(F)>0`，再构造
`C`。由 `E` 构造材料状态只适合内部切线差分，并且必须检查 `det(C)>0`。

### 3. 稳定化尺度必须进入所有稳定项

当前程序有 `Stabilization_scale`。有限变形的稳定残量以及材料、几何、`H`
切线都应乘同一个 `gamma`，否则残量和切线不一致。

### 4. 不应无条件强制切线对称

文档的应力梯度型稳定残量不一定来自一个离散势能；其严格方向导数虽然包含
`H`，但不应先验假定矩阵对称。当前线性代码中的
`0.5*(K+K.T)` 不能直接搬到超弹性代码。应以全局残量--切线方向导数测试为
判据。

### 5. 边界与外载荷的实现约束

- 当前 RKPM 不是 Kronecker 插值。`direct` 法直接指定边界系数，并不等于精确
  指定重构后的物理位移；超弹性默认应使用拉格朗日约束，或明确接受 direct
  法的近似含义。
- 文档普通外载荷切线只对参考构形 dead load 成立；当前阶段不支持 follower
  traction。
- 大变形计算需要载荷步和 line search，仅用单次 Newton 或单步满载不够稳健。

## 实施决定

1. 材料层先完成并独立验证；
2. 第一版全局组装先实现无稳定 Total Lagrangian NIRKPM；
3. 加入包含非零一阶矩的完整等容稳定残量；
4. 对残量做方向差分，以此逐项加入普通和稳定一致切线；
5. 默认使用分步加载、拉格朗日边界约束和回溯 line search；
6. 只有全局 tangent check 通过后才开展近不可压大变形算例。
