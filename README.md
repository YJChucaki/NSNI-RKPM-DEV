# NSNI-RKPM-DEV

计算力学研究代码。可复用实现采用扁平的 ``src`` 功能布局，算例目录只
负责定义几何、材料参数、边界条件和运行流程。

安装开发版本：

```bash
python3 -m pip install -e .
```

主要源码位于 `src/`：

- `preprocessing`：读取网格/点云、命名集合、模型构建及邻域搜索；
- `approximation`：统一形函数接口，`meshfree` 是其中一种近似族；
- `materials`：与离散方法无关的材料本构，含 `LinearElasticIsotropic`、
  Neo-Hookean 系列和 `J2SaturationPlasticity`（小变形 J2 塑性 +
  非线性各向同性饱和硬化）；
- `formulations`：Total/Updated Lagrangian 运动学与弱式定义；
- `assemble`：弹性、TL 超弹性、UL 超弹性、小变形 J2 弹塑性和泊松问题的
  公共 `K/f` 装配；
- `solvers`：载荷控制和 Newton 求解，含带 `state_n` / `state_trial` /
  commit 管理的 `SmallStrainNewtonSolver`；
- `analysis`：统一执行 model → approximation → assembly → solver；
- `integration`：数值积分及稳定化的扩展位置；
- `data_io`、`postprocessing`：结果输出与后处理。使用 `data_io` 是为了避免
  与 Python 标准库的 `io` 模块重名。

小变形 J2 弹塑性的技术方案、实现状态与验收清单见
[小变形 J2 弹塑性开发文档](docs/J2_small_strain_elastoplasticity_development_plan.md)。

详细分层和迁移映射见 [源码架构](docs/SOURCE_LAYOUT.md)。

所有可执行算例、专项验证和收敛研究统一位于 [`benchmark/`](benchmark/)，
目录清单及维护边界见 [算例说明](benchmark/README.md)。
