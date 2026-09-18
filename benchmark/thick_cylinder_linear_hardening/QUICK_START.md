# 快速开始指南

## 边界条件工作流程

### 第1步：生成网格（gmsh）

```bash
cd mesh
python3 generate_mesh.py
```

**作用：** 生成带有物理组（Physical Groups）的网格文件
- `inner_wall` - 内壁（用于压力加载）
- `outer_wall` - 外壁（自由边界）
- `x_symmetry` - x=0 对称面
- `y_symmetry` - y=0 对称面
- `domain` - 积分域

**输出：**
- `cylinder_coarse.msh` (93节点)
- `cylinder_medium.msh` (314节点)
- `cylinder_fine.msh` (1125节点)

---

### 第2步：识别边界集合（import）

在你的代码中：

```python
from import_cylinder import CylinderInput, import_cylinder

params = CylinderInput(
    mesh_path=Path('mesh/cylinder_coarse.msh'),
    method='NIRKPM',
    Ri=1.0, Re=1.3,
    E=70000.0, nu=0.3, sigma_y0=250.0, H=707.07,
    horizon_factor=1.8,
)

imported = import_cylinder(params)

# 访问边界节点集
print(imported.boundary_sets.inner_wall)   # 内壁节点索引
print(imported.boundary_sets.x_symmetry)   # x对称节点索引
print(imported.boundary_sets.y_symmetry)   # y对称节点索引
```

**作用：** 从gmsh物理组提取节点索引
- 返回 `BoundaryNodeSets` 数据类型
- 仅包含节点索引，不包含约束

**数据结构：**
```python
@dataclass(frozen=True)
class BoundaryNodeSets:
    inner_wall: np.ndarray      # 内壁节点
    outer_wall: np.ndarray      # 外壁节点
    x_symmetry: np.ndarray      # x=0节点
    y_symmetry: np.ndarray      # y=0节点
```

---

### 第3步：施加边界条件（run）

在你的代码中：

```python
from run_cylinder import build_boundary_conditions

# 构建边界条件
bc = build_boundary_conditions(
    imported.boundary_sets, 
    imported.model.dimension
)

# 访问施加的约束
print(bc.fixed_dofs)      # [0, 10, 20, 1, 11, 21, ...] (DOF索引)
print(bc.fixed_values)    # [0.0, 0.0, 0.0, ...] (固定值)
print(bc.loading_nodes)   # [3, 7, 12, ...] (加载节点)
```

**作用：** 从节点集构建具体的物理约束
- x=0 对称面：`u_x = 0`
- y=0 对称面：`u_y = 0`
- 内壁：压力加载
- 外壁：自由

**数据结构：**
```python
@dataclass(frozen=True)
class AppliedBoundaryConditions:
    fixed_dofs: np.ndarray      # 固定的DOF索引
    fixed_values: np.ndarray    # 固定的值
    loading_nodes: np.ndarray   # 加载节点
```

---

### 第4步：求解（solver）

```python
from solvers import SmallStrainNewtonSolver

solver = SmallStrainNewtonSolver(
    assembler=assembler,
    reference_external_force=f_ref,
    fixed_dofs=bc.fixed_dofs,           # 使用施加的约束
    fixed_values=bc.fixed_values,
    options=solver_opts,
)

result = solver.solve()
```

**作用：** 使用边界条件求解位移场

---

## 运行完整算例

### 单个配置

```bash
cd main
python3 run_cylinder.py <mesh_file> <method>
```

**示例：**
```bash
python3 run_cylinder.py cylinder_coarse.msh NIRKPM
python3 run_cylinder.py cylinder_medium.msh NSRKPM
python3 run_cylinder.py cylinder_fine.msh NSRKPMDEV
```

### 所有配置（3方法 × 3网格 = 9个配置）

```bash
cd main
python3 run_all_methods.py
```

**预期输出：**
```
Running 9 configurations...
✓ cylinder_coarse_NIRKPM_n93_h1.8
✓ cylinder_coarse_NSRKPM_n93_h1.8
✓ cylinder_coarse_NSRKPMDEV_n93_h1.8
✓ cylinder_medium_NIRKPM_n314_h1.8
...
All 9 configurations completed successfully
```

---

## 修改边界条件

如果需要修改边界条件类型，只需修改 `run_cylinder.py` 中的 `build_boundary_conditions` 函数。

### 示例1：完全固定边界

```python
def build_boundary_conditions(boundary_sets, dimension):
    bc_dofs = []
    bc_values = []
    
    # x=0 对称: u_x = u_y = 0 (完全固定)
    for node in boundary_sets.x_symmetry:
        bc_dofs.append(node * dimension + 0)  # u_x = 0
        bc_dofs.append(node * dimension + 1)  # u_y = 0
        bc_values.append(0.0)
        bc_values.append(0.0)
    
    # y=0 对称: 已经被上面固定了
    
    return AppliedBoundaryConditions(...)
```

### 示例2：位移控制

```python
def build_boundary_conditions(boundary_sets, dimension):
    bc_dofs = []
    bc_values = []
    
    # 对称边界（不变）
    for node in boundary_sets.x_symmetry:
        bc_dofs.append(node * dimension + 0)
        bc_values.append(0.0)
    
    for node in boundary_sets.y_symmetry:
        bc_dofs.append(node * dimension + 1)
        bc_values.append(0.0)
    
    # 内壁：施加径向位移而不是压力
    prescribed_u_r = 0.01  # 1cm径向位移
    for node in boundary_sets.inner_wall:
        coord = nodes[node]
        r = np.linalg.norm(coord)
        n_vec = coord / r
        bc_dofs.append(node * dimension + 0)
        bc_dofs.append(node * dimension + 1)
        bc_values.append(prescribed_u_r * n_vec[0])
        bc_values.append(prescribed_u_r * n_vec[1])
    
    return AppliedBoundaryConditions(
        fixed_dofs=np.array(bc_dofs, dtype=int),
        fixed_values=np.array(bc_values),
        loading_nodes=np.array([], dtype=int),  # 无压力加载
    )
```

### 示例3：添加新边界类型

**Step 1：** 在 `generate_mesh.py` 中定义新物理组
```python
gmsh.model.addPhysicalGroup(1, [new_line], name="roller_support")
```

**Step 2：** 在 `import_cylinder.py` 中添加字段
```python
@dataclass(frozen=True)
class BoundaryNodeSets:
    inner_wall: np.ndarray
    outer_wall: np.ndarray
    x_symmetry: np.ndarray
    y_symmetry: np.ndarray
    roller_support: np.ndarray  # 新增
```

**Step 3：** 在 `run_cylinder.py` 中处理
```python
def build_boundary_conditions(boundary_sets, dimension):
    # ... 现有代码 ...
    
    # 新增：滚动支座（仅约束法向位移）
    for node in boundary_sets.roller_support:
        # 计算法向
        normal = compute_normal_at_node(node)
        # 仅约束法向DOF
        if abs(normal[0]) > 0.5:  # 主要法向是x
            bc_dofs.append(node * dimension + 0)
            bc_values.append(0.0)
        else:  # 主要法向是y
            bc_dofs.append(node * dimension + 1)
            bc_values.append(0.0)
    
    return AppliedBoundaryConditions(...)
```

---

## 调试技巧

### 检查边界节点集

```python
from import_cylinder import import_cylinder, print_boundary_info

imported = import_cylinder(params)
print_boundary_info(imported)
```

输出：
```
Boundary Node Sets:
  inner_wall (for loading):  17 nodes
  outer_wall (free):         22 nodes
  x_symmetry (u_x=0):        4 nodes
  y_symmetry (u_y=0):        4 nodes
```

### 检查施加的约束

```python
bc = build_boundary_conditions(imported.boundary_sets, 2)
print(f"Fixed DOFs: {bc.fixed_dofs}")
print(f"Fixed values: {bc.fixed_values}")
print(f"Loading nodes: {bc.loading_nodes}")
```

### 可视化边界条件

在ParaView中打开 `vtu_output/step_001.vtu`，查看：
- 位移场
- 应力场
- 塑性应变场

---

## 常见问题

### Q1: 如何改变horizon？

在 `CylinderInput` 中修改 `horizon_factor`：
```python
params = CylinderInput(
    ...
    horizon_factor=2.0,  # 原来是1.8
)
```

### Q2: 如何改变硬化模量？

在 `CylinderInput` 中修改 `H`：
```python
params = CylinderInput(
    ...
    H=1000.0,  # 原来是707.07
)
```

### Q3: 如何添加更多加载步？

在 `compute_benchmark_config` 中修改 `n_steps`：
```python
config = compute_benchmark_config(Ri, Re, sigma_y0, n_steps=50)
```

### Q4: 为什么我的修改没有生效？

确保你修改的是正确的文件：
- 边界条件类型：修改 `run_cylinder.py`
- 边界节点集：修改 `import_cylinder.py`
- 物理组定义：修改 `generate_mesh.py` 并重新生成网格

---

## 文件参考

| 文件 | 作用 | 何时修改 |
|------|------|----------|
| `generate_mesh.py` | 定义gmsh物理组 | 添加新边界类型时 |
| `import_cylinder.py` | 提取边界节点集 | 添加新边界类型时 |
| `run_cylinder.py` | 施加边界条件 | 改变约束类型时 |
| `output_cylinder.py` | 后处理和输出 | 改变输出格式时 |

---

## 更多信息

详细文档请参阅：
- `BOUNDARY_CONDITIONS_WORKFLOW.md` - 完整工作流程
- `BOUNDARY_CONDITIONS_TEST_REPORT.md` - 测试结果
- `REFACTORING_COMPLETE.md` - 架构说明

---

**最后更新：** 2026-09-18
