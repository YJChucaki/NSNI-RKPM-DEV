# 边界条件工作流程

本文档说明从 gmsh 网格生成到边界条件施加的完整流程。

## 工作流程概览

```
┌─────────────────┐
│  1. gmsh        │  定义 Physical Groups
│  generate_mesh  │  (几何边界集合)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  2. import      │  读取网格，提取边界节点集
│  import_cylinder│  (BoundaryNodeSets)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  3. run         │  施加具体边界条件
│  run_cylinder   │  (AppliedBoundaryConditions)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  4. solve       │  求解器使用固定DOF和载荷
│  Newton solver  │
└─────────────────┘
```

## 第一步：gmsh 定义 Physical Groups

**文件：** `mesh/generate_mesh.py`

**功能：** 在 gmsh 中定义几何边界的 Physical Groups

```python
# 定义物理组（边界集合）
gmsh.model.addPhysicalGroup(1, [l1], name="y_symmetry")   # y=0 对称边界
gmsh.model.addPhysicalGroup(1, [l3], name="x_symmetry")   # x=0 对称边界
gmsh.model.addPhysicalGroup(1, [l2], name="outer_wall")   # 外壁（自由）
gmsh.model.addPhysicalGroup(1, [l4], name="inner_wall")   # 内壁（加载）
gmsh.model.addPhysicalGroup(2, [surface], name="domain")  # 域（积分）
```

**输出：** `*.msh` 文件包含 Physical Groups 信息

**关键点：**
- Physical Groups 是几何标记，不是边界条件
- 仅标识"哪些节点在哪个边界上"
- 不指定具体约束类型（那是第三步的事）

## 第二步：import_cylinder 提取边界节点集

**文件：** `main/import_cylinder.py`

**功能：** 从 gmsh Physical Groups 中提取边界节点索引

```python
@dataclass(frozen=True)
class BoundaryNodeSets:
    """从 gmsh Physical Groups 提取的边界节点集合.
    
    这些仅是几何节点集，具体边界条件在 run_cylinder.py 中施加。
    """
    inner_wall: np.ndarray      # 内壁节点（用于加载）
    outer_wall: np.ndarray      # 外壁节点（自由边界）
    x_symmetry: np.ndarray      # x=0 对称节点
    y_symmetry: np.ndarray      # y=0 对称节点

# 从网格中提取
inner_nodes = geometry.point_sets.get("inner_wall", np.array([], dtype=int))
outer_nodes = geometry.point_sets.get("outer_wall", np.array([], dtype=int))
x_sym_nodes = geometry.point_sets.get("x_symmetry", np.array([], dtype=int))
y_sym_nodes = geometry.point_sets.get("y_symmetry", np.array([], dtype=int))

boundary_sets = BoundaryNodeSets(
    inner_wall=inner_nodes,
    outer_wall=outer_nodes,
    x_symmetry=x_sym_nodes,
    y_symmetry=y_sym_nodes,
)
```

**输出：** `CylinderImportedModel` 包含 `boundary_sets`

**关键点：**
- 仅提取节点索引，不施加约束
- 验证必要的边界集合存在
- 可打印边界信息用于调试

## 第三步：run_cylinder 施加具体边界条件

**文件：** `main/run_cylinder.py`

**功能：** 根据物理问题施加具体的边界条件

```python
@dataclass(frozen=True)
class AppliedBoundaryConditions:
    """施加后的边界条件，准备传给求解器."""
    
    fixed_dofs: np.ndarray      # 固定的 DOF 索引
    fixed_values: np.ndarray    # 固定的值
    loading_nodes: np.ndarray   # 加载边界的节点

def build_boundary_conditions(
    boundary_sets: BoundaryNodeSets,
    dimension: int
) -> AppliedBoundaryConditions:
    """从边界节点集构建边界条件.
    
    具体约束：
    1. x_symmetry: u_x = 0 (x=0 平面上的节点)
    2. y_symmetry: u_y = 0 (y=0 平面上的节点)
    3. inner_wall: 内压加载
    4. outer_wall: 自由（无约束）
    """
    bc_dofs = []
    bc_values = []
    
    # x=0 对称: u_x = 0
    for node in boundary_sets.x_symmetry:
        bc_dofs.append(node * dimension + 0)
        bc_values.append(0.0)
    
    # y=0 对称: u_y = 0
    for node in boundary_sets.y_symmetry:
        bc_dofs.append(node * dimension + 1)
        bc_values.append(0.0)
    
    return AppliedBoundaryConditions(
        fixed_dofs=np.array(bc_dofs, dtype=int),
        fixed_values=np.array(bc_values),
        loading_nodes=boundary_sets.inner_wall,
    )
```

**输出：** `AppliedBoundaryConditions` 传给求解器

**关键点：**
- 在这里决定具体的约束类型
- 不同的问题可以对相同的边界施加不同的约束
- 分离了"几何边界"和"物理约束"的概念

## 第四步：求解器使用边界条件

**文件：** `main/run_cylinder.py`

**功能：** 将施加的边界条件传给 Newton 求解器

```python
# 计算加载边界上的力
f_ref = compute_pressure_force(
    nodes,
    boundary_conditions.loading_nodes,  # 内壁节点
    pressure,
    dim
)

# 创建求解器，传入固定 DOF
solver = SmallStrainNewtonSolver(
    assembler=assembler,
    reference_external_force=f_ref,
    fixed_dofs=boundary_conditions.fixed_dofs,      # 固定的 DOF
    fixed_values=boundary_conditions.fixed_values,  # 固定的值
    options=solver_opts,
)
```

## 物理组到边界条件的映射

| Physical Group | 节点集名称 | 具体约束 | 说明 |
|----------------|-----------|----------|------|
| `inner_wall` | `inner_wall` | 内压载荷 `p` | 第一类边界条件 |
| `outer_wall` | `outer_wall` | 自由 | 无约束 |
| `x_symmetry` | `x_symmetry` | `u_x = 0` | 第一类边界条件 |
| `y_symmetry` | `y_symmetry` | `u_y = 0` | 第一类边界条件 |
| `domain` | - | - | 用于积分 |

## 优点

### 1. 关注点分离

- **gmsh**: 只关心几何边界定义
- **import**: 只提取节点索引
- **run**: 施加具体的物理约束

### 2. 灵活性

相同的边界集合可以施加不同的约束：

```python
# 情况 1: 对称边界条件
for node in boundary_sets.x_symmetry:
    bc_dofs.append(node * dim + 0)  # u_x = 0
    bc_values.append(0.0)

# 情况 2: 完全固定（如果需要）
for node in boundary_sets.x_symmetry:
    bc_dofs.append(node * dim + 0)  # u_x = 0
    bc_dofs.append(node * dim + 1)  # u_y = 0
    bc_values.append(0.0)
    bc_values.append(0.0)

# 情况 3: 位移约束
for node in boundary_sets.x_symmetry:
    bc_dofs.append(node * dim + 0)  # u_x = prescribed_value
    bc_values.append(prescribed_value)
```

### 3. 可调试性

可以在每个阶段打印信息：

```python
# import 阶段
print_boundary_info(imported)
# 输出: inner_wall: 42 nodes, x_symmetry: 15 nodes, ...

# run 阶段
print(f"Fixed DOFs: {len(bc.fixed_dofs)}")
print(f"Loading nodes: {len(bc.loading_nodes)}")
```

### 4. 可重用性

边界节点集可以在不同的分析中重用：

- 弹性分析
- 弹塑性分析
- 热-力耦合分析
- ...

每种分析在 `run` 模块中施加不同的边界条件，但都使用相同的边界节点集。

## 示例：修改边界条件

如果要改变边界条件类型，只需修改 `run_cylinder.py` 中的 `build_boundary_conditions` 函数：

```python
# 原始：对称边界条件
def build_boundary_conditions_symmetric(...):
    # x=0: u_x = 0
    # y=0: u_y = 0
    ...

# 新：完全固定的边界
def build_boundary_conditions_clamped(...):
    # x=0 和 y=0: u_x = u_y = 0
    for node in boundary_sets.x_symmetry:
        bc_dofs.extend([node*dim+0, node*dim+1])
        bc_values.extend([0.0, 0.0])
    for node in boundary_sets.y_symmetry:
        bc_dofs.extend([node*dim+0, node*dim+1])
        bc_values.extend([0.0, 0.0])
    ...

# 新：位移控制加载
def build_boundary_conditions_displacement_control(...):
    # inner_wall: prescribed displacement instead of pressure
    for node in boundary_sets.inner_wall:
        bc_dofs.append(node * dim + 0)  # radial direction
        bc_values.append(prescribed_displacement)
    ...
```

## 验证边界条件

### 检查网格中的 Physical Groups

```bash
cd mesh
python3 -c "
import gmsh
gmsh.initialize()
gmsh.open('cylinder_fine.msh')
groups = gmsh.model.getPhysicalGroups()
for dim, tag in groups:
    name = gmsh.model.getPhysicalName(dim, tag)
    entities = gmsh.model.getEntitiesForPhysicalGroup(dim, tag)
    print(f'{name}: dim={dim}, tag={tag}, entities={entities}')
gmsh.finalize()
"
```

### 检查提取的边界节点集

```bash
cd main
python3 -c "
import sys
sys.path.insert(0, '/path/to/src')
from pathlib import Path
from import_cylinder import CylinderInput, import_cylinder, print_boundary_info

params = CylinderInput(
    mesh_path=Path('../mesh/cylinder_fine.msh'),
    method='NIRKPM',
    Ri=1.0, Re=1.3,
    E=70000.0, nu=0.3, sigma_y0=250.0, H=707.07,
    horizon_factor=1.8,
)

imported = import_cylinder(params)
print_boundary_info(imported)
"
```

## 总结

这种三步骤工作流程实现了：

1. ✅ **几何与物理分离** - gmsh 定义几何，run 定义物理
2. ✅ **模块化清晰** - 每个模块职责单一
3. ✅ **易于调试** - 每步可独立验证
4. ✅ **高度灵活** - 容易修改边界条件类型
5. ✅ **可重用** - 边界集合可在不同分析中使用

这是大型有限元/无网格程序的标准做法。
