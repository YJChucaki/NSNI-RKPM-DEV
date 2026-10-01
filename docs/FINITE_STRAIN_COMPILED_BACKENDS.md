# 有限应变塑性编译后端

## 后端边界

V4 保持 `FiniteStrainJ2Hencky` 的本构公式、状态变量和 `dP/dF` 合同不变，
只替换材料点批处理与参考弱式的收缩。committed 状态始终由 Newton solver
持有；编译 kernel 只写独立的 trial 缓冲，失败通过状态码返回到 Python。

### Numba CPU

`NumbaFiniteStrainJ2Hencky` 实现完整材料点返回映射、Hencky 张量函数、
塑性根求解和解析 `dP/dF`。`NumbaFiniteStrainNIRKPMAssembler` 使用编译的
参考弱式力/切线收缩；NSRKPM 与 NSRKPMDEV 复用同一收缩 kernel 和各自的
子点/等容通道。对应入口为：

```text
materials.finite_strain_j2_numba
assemble.finite_strain_numba
```

NumPy 与 Numba 的材料点响应和完整 Newton 路径按逐点状态比较；checkpoint
元数据记录 `backend`，禁止 NumPy/Numba 混用续算。

### Taichi CPU/CUDA

`TaichiFiniteStrainJ2Hencky` 提供同一材料点 kernel，支持 `arch="cpu"` 和
`arch="cuda"`。当前验证覆盖 CPU 上的塑性应力、状态和切线；CUDA 需要在
有可用 CUDA 驱动的机器上单独验收。Taichi assembler 入口保留公共 Python
稀疏 scatter，只把材料点映射编译化，避免把未经验证的塑性历史写入已有
Neo-Hookean Taichi kernel。

Taichi 3x3 特征分解在设备端存在数值差异，塑性度量在写回严格状态合同前
只做最后舍入级的 `det(Cp_inv)=1` 归一化。该归一化不改变模型的本构分支，
但必须纳入跨后端容差报告。

## 运行

```bash
venv/bin/python benchmark/finite_strain_plasticity/main/run_finite_strain.py \
  --backend NUMBA --method NSRKPMDEV --case nonproportional --steps 30
```

Taichi 材料点可直接构造：

```python
TaichiFiniteStrainJ2Hencky(..., arch="cpu", threads=8)
TaichiFiniteStrainJ2Hencky(..., arch="cuda")
```

首次调用包含 Taichi kernel 编译/缓存时间；性能比较应只报告预热后的稳态
时间，并与 NumPy/Numba 使用同一批量大小、切线开关和状态路径。
