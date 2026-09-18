"""Generate quarter-cylinder mesh with boundary Physical Groups for BC application.

This script generates gmsh meshes with named Physical Groups that define
boundary node sets. These groups are:

- "inner_wall": Inner boundary (r=Ri) - for pressure loading
- "outer_wall": Outer boundary (r=Re) - free boundary
- "x_symmetry": Symmetry plane at x=0 (θ=90°) - constraint: u_x=0
- "y_symmetry": Symmetry plane at y=0 (θ=0°) - constraint: u_y=0
- "domain": Interior domain for integration

The Physical Groups are read by import_cylinder.py to extract boundary node sets,
then boundary conditions are applied in run_cylinder.py.

Geometry: Ri=1.0, Re=1.3 (quarter cylinder, plane strain)
"""
import gmsh


def generate_quarter_cylinder(
    inner_radius: float = 1.0,
    outer_radius: float = 1.3,
    mesh_size: float = 0.05,
    output_path: str = "cylinder.msh"
):
    """Generate 2D quarter-cylinder mesh with Physical Groups for boundaries.
    
    Args:
        inner_radius: Inner radius Ri
        outer_radius: Outer radius Re
        mesh_size: Characteristic mesh size
        output_path: Output mesh file path
    """
    
    gmsh.initialize()
    gmsh.model.add("quarter_cylinder")
    
    lc = mesh_size
    
    # Points
    p0 = gmsh.model.geo.addPoint(0, 0, 0, lc)  # Center
    
    # Inner arc points
    p1 = gmsh.model.geo.addPoint(inner_radius, 0, 0, lc)  # (Ri, 0)
    p2 = gmsh.model.geo.addPoint(0, inner_radius, 0, lc)  # (0, Ri)
    
    # Outer arc points
    p3 = gmsh.model.geo.addPoint(outer_radius, 0, 0, lc)  # (Re, 0)
    p4 = gmsh.model.geo.addPoint(0, outer_radius, 0, lc)  # (0, Re)
    
    # Curves
    l1 = gmsh.model.geo.addLine(p1, p3)            # y=0 line (y_symmetry)
    l2 = gmsh.model.geo.addCircleArc(p3, p0, p4)   # Outer arc (outer_wall)
    l3 = gmsh.model.geo.addLine(p4, p2)            # x=0 line (x_symmetry)
    l4 = gmsh.model.geo.addCircleArc(p2, p0, p1)   # Inner arc (inner_wall)
    
    # Surface
    loop = gmsh.model.geo.addCurveLoop([l1, l2, l3, l4])
    surface = gmsh.model.geo.addPlaneSurface([loop])
    
    gmsh.model.geo.synchronize()
    
    # Define Physical Groups (these will be extracted as boundary node sets)
    # Names must match those used in import_cylinder.py
    gmsh.model.addPhysicalGroup(1, [l1], name="y_symmetry")   # y=0, constraint: u_y=0
    gmsh.model.addPhysicalGroup(1, [l3], name="x_symmetry")   # x=0, constraint: u_x=0
    gmsh.model.addPhysicalGroup(1, [l2], name="outer_wall")   # r=Re, free
    gmsh.model.addPhysicalGroup(1, [l4], name="inner_wall")   # r=Ri, pressure loading
    gmsh.model.addPhysicalGroup(2, [surface], name="domain")  # Interior for integration
    
    # Generate mesh
    gmsh.model.mesh.generate(2)
    gmsh.write(output_path)
    
    # Statistics
    node_count = len(gmsh.model.mesh.getNodes()[0])
    elem_count = sum(len(gmsh.model.mesh.getElements()[2][i]) 
                     for i in range(len(gmsh.model.mesh.getElements()[2])))
    
    gmsh.finalize()
    
    print(f"Generated {output_path}")
    print(f"  Nodes: {node_count}")
    print(f"  Elements: {elem_count}")
    print(f"  Mesh size: {mesh_size}")
    print(f"  Physical Groups defined:")
    print(f"    - inner_wall (pressure loading)")
    print(f"    - outer_wall (free)")
    print(f"    - x_symmetry (u_x=0)")
    print(f"    - y_symmetry (u_y=0)")
    print(f"    - domain (interior)")


if __name__ == "__main__":
    print("="*70)
    print("Quarter Cylinder Mesh Generator")
    print("Geometry: Ri=1.0, Re=1.3")
    print("="*70)
    print()
    
    # Generate three mesh densities
    configs = [
        ("cylinder_coarse.msh", 0.1),
        ("cylinder_medium.msh", 0.05),
        ("cylinder_fine.msh", 0.025),
    ]
    
    for filename, size in configs:
        generate_quarter_cylinder(
            inner_radius=1.0,
            outer_radius=1.3,
            mesh_size=size,
            output_path=filename
        )
        print()
    
    print("="*70)
    print("All meshes generated with Physical Groups for boundary conditions")
    print("="*70)
