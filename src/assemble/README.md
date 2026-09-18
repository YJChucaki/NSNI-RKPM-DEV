# 公共装配层

`assemble` 只负责从离散数据构造全局刚度/切线矩阵、内力、外力和残量。
它接收支持域、形函数及其导数、积分权重/矩和材料响应，不读取网格，也不定义
具体算例的几何、边界或载荷参数。

- `elasticity.py`：二维和三维小应变线弹性、NSNI/PPS 稳定化及向量载荷；
- `hyperelastic.py`：Total-Lagrangian 超弹性内力与一致切线；
- `updated_lagrangian.py`：Updated-Lagrangian 超弹性空间残量与一致切线，包含
  可选 Numba 积分点后端；
- `poisson.py`：标量泊松方程 DNI、Taylor 稳定化、Gauss 刚度和源项；
- `numba_punch.py`：Updated-Lagrangian 三维 Punch 的 Numba 积分点内核。

装配器与结果类型应从 `assemble` 或相应子模块导入；`formulations` 只提供运动学。
Numba 内核统一从 `assemble.numba_punch` 导入，旧路径兼容转发已删除。
