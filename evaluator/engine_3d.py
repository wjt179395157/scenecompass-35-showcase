"""Helpers shared by the static case evaluator and its headless Blender scripts."""


def render_name(camera):
    safe = ''.join(ch if ch.isalnum() or ch in '_-' else '_' for ch in camera)
    return f'cam_{safe}.png'


def select_renders(renders, cameras):
    by_name = {path.name: path for path in renders}
    return [by_name[render_name(camera)] for camera in cameras if render_name(camera) in by_name]


def stair_measure(objects, depsgraph, metric, minimum):
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    count = 0
    # Cast into each evaluated solid separately. Bounding-box height includes
    # empty air between elevated treads and cannot measure structural thickness.
    tread_samples = []
    for obj in objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        evaluated = obj.evaluated_get(depsgraph)
        mesh = evaluated.to_mesh()
        try:
            mesh.calc_loop_triangles()
            count += len(mesh.loop_triangles)
            if metric != 'thickness' or not mesh.loop_triangles:
                continue
            vertices = [evaluated.matrix_world @ v.co for v in mesh.vertices]
            faces = [tuple(t.vertices) for t in mesh.loop_triangles]
            tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)
            for face in faces:
                a, b, c = (vertices[i] for i in face)
                normal = (b-a).cross(c-a)
                if normal.z <= 0 or normal.z < 0.98 * normal.length:
                    continue
                center = (a+b+c)/3
                down = Vector((0, 0, -1))
                hit, outward, _, distance = tree.ray_cast(center + down*1e-5, down)
                thickness = distance+1e-5 if hit is not None and outward.z < 0 else 0
                tread_samples.append((thickness, normal.z))
        finally:
            evaluated.to_mesh_clear()
    if metric == 'triangles':
        return dict(raw_value=float(count >= minimum), evidence=f'{count} evaluated staircase triangles (minimum {minimum})')
    # Weight by projected area so retessellating one face cannot change its vote.
    total_area = sum(area for _, area in tread_samples)
    passing = sum(area for depth, area in tread_samples if depth+1e-6 >= minimum)
    fraction = passing/total_area if total_area else 0.0
    return dict(raw_value=fraction, evidence=f'{fraction:.1%} of sampled horizontal upper surface area has >= {minimum} m solid vertical depth')
