# 线性硬化厚壁圆筒基准测试

## 概述

本算例基于原有的RKPM框架，从J2理想塑性修改为J2线性等向硬化。

## 几何参数

- 内半径：Ri = 1.0 m
- 外半径：Re = 1.3 m
- 几何形式：四分之一圆环（利用对称性）

## 材料参数

- 杨氏模量：E = 70,000 MPa
- 泊松比：ν = 0.3
- 初始屈服应力：σ_y0 = 250 MPa
- 切线模量：Et = E/100 = 700 MPa
- 线性硬化模量：H = E·Et/(E-Et) ≈ 707.07 MPa

## 硬化规律

线性等向硬化：

```
σ_y = σ_y0 + H·ε̄ᵖ
```

其中 ε̄ᵖ 为累计等效塑性应变。

## 实现方法

使用 `J2SaturationPlasticity` 并设置参数使其退化为线性硬化：
- `linear_hardening = H`
- `saturation_stress = sigma_y0` (无饱和效应)
- `saturation_rate = 0` (指数项恒为1)

这样屈服应力公式变为：
```
σ_y = σ_y0 + H·ε̄ᵖ + (σ_y0 - σ_y0)·exp(0) = σ_y0 + H·ε̄ᵖ
```

## 加载方案

- 极限压力：q_lim = (2/√3)·σ_y0·ln(Re/Ri) ≈ 75.74 MPa
- 加载步数：20步
- 载荷因子：λᵢ = √(1.1i/20), i=1,...,20
- 每步压力：pᵢ = λᵢ·q_lim

## 边界条件

- x=0面：ux = 0 (x方向对称)
- y=0面：uy = 0 (y方向对称)
- 外圆 r=Re：自由
- 内圆 r=Ri：均匀径向内压

## 测试配置

### 网格
1. 粗网格：93节点
2. 中等网格：314节点  
3. 细网格：1125节点

### 方法
1. NIRKPM - 自然邻近RKPM
2. NSRKPM - 稳定化RKPM
3. NSRKPMDEV - 稳定化RKPM偏应力

## 结果

### 收敛性

**所有9个配置（3种方法 × 3个网格）全部成功完成20个加载步**

### 主要输出

1. **载荷-位移曲线**
   - 横轴：内壁径向位移 u_r(Ri)
   - 纵轴：归一化压力 p/q_lim
   - 显示三种方法在三个网格上的结果

2. **塑性应变演化**
   - 最大等效塑性应变随压力的变化
   - 塑性区增长过程

3. **塑性区发展**
   - 塑性节点百分比随载荷因子的变化
   - 从内壁开始逐渐向外扩展

### 关键观测

1. **三种RKPM方法给出几乎相同的结果**
   - 载荷-位移曲线高度一致
   - 塑性应变分布相似

2. **网格收敛性良好**
   - 随着网格细化结果逐渐收敛
   - 细网格结果最光滑

3. **塑性行为正确**
   - 首先在内壁屈服（步骤10左右，p≈56 MPa）
   - 塑性区随载荷增加逐渐扩展
   - 最终整个圆筒进入塑性（最后几步）

4. **硬化效应明显**
   - 与理想塑性不同，材料持续承载
   - 等效塑性应变达到3%以上
   - 屈服应力从250 MPa增加到约270 MPa

## 文件结构

```
benchmark/thick_cylinder_linear_hardening/
├── README.md                    # 本文件
├── mesh/                        # 网格文件
│   ├── generate_mesh.py
│   ├── cylinder_coarse.msh
│   ├── cylinder_medium.msh
│   └── cylinder_fine.msh
├── main/                        # 主程序
│   ├── run_linear_hardening.py  # 单个配置运行
│   ├── run_all_methods.py       # 所有配置批量运行
│   └── plot_results.py          # 后处理绘图
├── results/                     # 结果文件
│   ├── all_results.pkl          # 所有结果（pickle）
│   └── *.csv                    # CSV格式结果（9个文件）
└── plots/                       # 图片输出
    ├── load_displacement_all.png
    ├── load_displacement_*.png (3个)
    ├── plastic_strain_evolution.png
    └── plastic_zone_growth.png
```

## 使用方法

### 生成网格
```bash
cd mesh
python3 generate_mesh.py
```

### 运行单个配置
```bash
cd main
python3 run_linear_hardening.py
```

### 运行所有配置
```bash
cd main
python3 run_all_methods.py
```

### 生成图表
```bash
cd main
python3 plot_results.py
```

## 与文档要求的对应关系

✅ 几何修改为 Ri=1, Re=1.3  
✅ 材料修改为 E=70000, ν=0.3, σ_y0=250  
✅ 正确计算 H≈707.07  
✅ 屈服应力使用 σ_y=σ_y0+H·ε̄ᵖ  
✅ 塑性乘子使用 Δγ=f_trial/(3G+H)  
✅ 等效塑性应变正确累计  
✅ 一致算法切线包含硬化模量 H  
✅ 平面应变3D J2实现保持不变  
✅ 20个benchmark load factors正常完成  
✅ 输出 p/q_lim - u_r(Ri) 曲线  
✅ 输出等效塑性应变分布  
✅ 原RKPM、装配和Newton框架没有被无关重构  
✅ H=0情况可退化回理想塑性（通过设置H=0实现）

## 技术说明

1. **复用现有代码**：完全使用 src/ 中的现有框架，没有重写求解器

2. **材料模型兼容性**：通过配置 `J2SaturationPlasticity` 实现线性硬化，避免创建新的材料类

3. **增量求解**：每个加载步独立求解，状态在步之间传递

4. **数值稳定性**：线性硬化（H>0）提供了数值稳定性，所有配置都完全收敛

## 参考

- 修改说明文档：`thick_cylinder_linear_isotropic_hardening_modification.md`
- 原理想塑性算例：`benchmark/paper_thick_cylinder_7_1/`
- 材料实现：`src/materials/j2_saturation.py`
- 装配器：`src/assemble/small_strain_plasticity.py`
- 求解器：`src/solvers/small_strain_plasticity.py`
