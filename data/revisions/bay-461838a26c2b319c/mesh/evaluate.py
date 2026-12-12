"""Measure static loading-bay mesh penetration in Blender background mode."""
import argparse
from collections import Counter
from functools import cached_property
import hashlib
import itertools
import json
import math
from pathlib import Path
import sys
import tempfile

import bpy
import bmesh
import numpy as np
from mathutils.bvhtree import BVHTree
from scipy.spatial import ConvexHull, QhullError

PAIRS = (
    ('dark_hatchback_car', 'bay_floor_slab'), ('white_commercial_van', 'bay_floor_slab'),
    ('white_commercial_van', 'striped_columns'), ('white_box_trailer', 'bay_floor_slab'),
    ('white_box_trailer', 'blue_orange_pallet_rack'), ('low_flatbed_trailer', 'bay_floor_slab'),
    ('wrapped_pallet_stock', 'blue_orange_pallet_rack'), ('green_trapezoid_skips', 'wood_sided_crates'),
    ('dock_wooden_crate', 'rear_loading_dock'), ('strapped_timber_bundle', 'blue_timber_cart'),
)
FULL_MM, ZERO_MM = 2.5, 25.0


def axes(vectors):
    lengths = np.linalg.norm(vectors, axis=1)
    keep = lengths > 1e-14
    units = vectors[keep] / lengths[keep, None]
    if len(units):
        sign = units[np.arange(len(units)), np.argmax(abs(units), axis=1)]
        units *= np.sign(sign)[:, None]
    return np.unique(units, axis=0)


class Shell:
    def __init__(self, name, verts, faces, closed):
        self.name, self.v, self.f, self.closed = name, verts, faces, closed
        self.lo, self.hi = verts.min(axis=0), verts.max(axis=0)

    @cached_property
    def hull(self):
        if not self.closed or len(self.v) < 4:
            return None
        try:
            hull = ConvexHull(self.v)
        except QhullError:
            return None
        # A triangle's centroid can lie on a supporting plane only if all three
        # vertices lie on it. This rejects reentrant faces and bridges over holes.
        centers = self.v[self.f].mean(axis=1)
        planes = hull.equations
        eps = 2e-9 * max(1, np.ptp(self.v,axis=0).max())
        for batch in np.array_split(centers, max(1, (len(centers)*len(planes))//300000+1)):
            if np.any((batch @ planes[:,:3].T + planes[:,3]).max(axis=1) < -eps):
                return None
        # Qhull triangulation includes internal face diagonals. Testing these
        # additional directions is valid and leaves the minimum unchanged.
        triangles = self.v[hull.simplices]
        edges = (triangles - np.roll(triangles,1,axis=1)).reshape(-1,3)
        return self.v[hull.vertices], axes(planes[:,:3]), axes(edges)

    @cached_property
    def tree(self):
        return BVHTree.FromPolygons(self.v.tolist(), self.f.tolist(), all_triangles=True)

    def interior_radius(self, point):
        _, _, _, distance = self.tree.find_nearest(point)
        if distance is None or distance < 2e-6:
            return 0.0
        # A strict majority of three skew rays, with a small step to leave the
        # hit triangle. Submicron gaps and self-intersections remain limitations.
        votes = 0
        for direction in ((.873,.342,.34),(-.29,.88,.375),(.404,-.31,.86)):
            origin = point.copy()
            count = 0
            while True:
                hit, _, _, _ = self.tree.ray_cast(origin, direction)
                if hit is None:
                    break
                origin = np.array(hit) + np.array(direction)*2e-6
                count += 1
                if count > len(self.f):
                    return 0.0
            votes += count % 2
        return distance if votes >= 2 else 0.0


def convex_depth(a, b):
    av, an, ae = a.hull
    bv, bn, be = b.hull
    def distance(directions):
        best = float('inf')
        for start in range(0, len(directions), 96):
            d = directions[start:start+96].T
            ap, bp = av @ d, bv @ d
            # Both directional exit distances matter when one interval contains the other.
            best = min(best, (ap.max(0)-bp.min(0)).min(), (bp.max(0)-ap.min(0)).min())
            if best <= 0:
                break
        return best
    best = distance(np.vstack((an,bn)))
    for edge in ae:
        if best <= 0:
            return 0.0
        best = min(best, distance(axes(np.cross(edge,be))))
    return max(0.0, float(best))


def triangle_hits(a, b):
    # BVH overlap returns intersecting face pairs; projected SAT also handles
    # coplanar faces, for which Blender BVH overlap may omit contacts.
    pairs = a.tree.overlap(b.tree)
    if pairs:
        return pairs
    hits = []
    other = b.v[b.f]
    lows, highs = other.min(axis=1), other.max(axis=1)
    for i, tri in enumerate(a.v[a.f]):
        indices = np.flatnonzero(np.all((highs >= tri.min(0)) & (lows <= tri.max(0)),axis=1))
        for j in indices:
            tri2 = other[j]
            e1, e2 = tri-np.roll(tri,1,axis=0), tri2-np.roll(tri2,1,axis=0)
            n1, n2 = np.cross(e1[0],e1[1]), np.cross(e2[0],e2[1])
            directions = axes(np.vstack(([n1,n2], np.cross(e1[:,None,:],e2).reshape(-1,3),
                                         np.cross(n1,e1),np.cross(n2,e2))))
            ap, bp = tri @ directions.T, tri2 @ directions.T
            if not np.any((ap.max(0) < bp.min(0)-1e-10) | (bp.max(0) < ap.min(0)-1e-10)):
                hits.append((i,int(j)))
    return hits


def open_depth(a,b,upper):
    if not a.closed and not b.closed:
        if triangle_hits(a,b):
            return 0.0, upper, 'open_open_surface_intersection_only'
        return 0.0, 0.0, 'open_surfaces_disjoint'
    sheet, solid = (a,b) if b.closed else (b,a)
    # A connected sheet with no crossings is either entirely inside or outside.
    hits = triangle_hits(sheet, solid)
    if not hits and solid.interior_radius(sheet.v[0]) == 0:
        return 0.0, 0.0, 'open_closed_disjoint_or_touching'
    # Every witnessed interior point must move at least its distance to the
    # solid boundary. These deterministic samples certify a lower bound only.
    faces = sheet.f[[i for i,_ in hits]] if hits else sheet.f
    triangles = sheet.v[faces]
    samples = np.vstack((sheet.v, triangles.mean(axis=1),
                         ((triangles+np.roll(triangles,1,axis=1))*.5).reshape(-1,3)))
    depth = max(solid.interior_radius(point) for point in np.unique(samples,axis=0))
    return min(depth,upper), upper, 'open_closed_witness_or_crossing'


def component_depth(a, b):
    lo, hi = np.maximum(a.lo,b.lo), np.minimum(a.hi,b.hi)
    if (a.hi <= b.lo).any() or (b.hi <= a.lo).any():
        return 0.0, 0.0, 'aabb_separated_or_touching'
    upper = float(np.minimum(a.hi-b.lo,b.hi-a.lo).min())
    if not (a.closed and b.closed):
        return open_depth(a,b,upper)
    if a.hull is not None and b.hull is not None:
        d = convex_depth(a,b)
        return d, d, 'convex_sat'
    # Connected closed shells without boundary intersection are either disjoint
    # or nested. A vertex handles containment without requiring crossing faces.
    if not a.tree.overlap(b.tree) and not a.interior_radius(b.v[0]) and not b.interior_radius(a.v[0]):
        return 0.0, 0.0, 'closed_shells_disjoint'
    best = 0.0
    for t in itertools.product((.1,.3,.5,.7,.9), repeat=3):
        point = lo + np.array(t)*(hi-lo)
        radius = a.interior_radius(point)
        if radius > best/2:
            best = max(best, 2*min(radius,b.interior_radius(point)))
    return min(best,upper), upper, 'nonconvex_sampled_inscribed_ball'


def extract(obj, graph, scale):
    evaluated = obj.evaluated_get(graph)
    mesh = evaluated.to_mesh()
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.transform(evaluated.matrix_world)
        bmesh.ops.triangulate(bm,faces=list(bm.faces))
        bm.faces.index_update()
        bm.verts.index_update()
        pending = set(bm.faces)
        shells = []
        for face in sorted(bm.faces,key=lambda x:x.index):
            if face not in pending:
                continue
            pending.remove(face)
            stack, island = [face], []
            while stack:
                current = stack.pop()
                island.append(current)
                for edge in current.edges:
                    for neighbor in edge.link_faces:
                        if neighbor in pending:
                            stack.append(neighbor)
                            pending.remove(neighbor)
            verts = sorted({v for f in island for v in f.verts},key=lambda x:x.index)
            indices = {v:i for i,v in enumerate(verts)}
            xyz = np.array([tuple(v.co) for v in verts],dtype=float)*scale
            faces = np.array([[indices[v] for v in f.verts] for f in island])
            tris = xyz[faces]
            areas = np.linalg.norm(np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0]),axis=1)
            if not np.isfinite(xyz).all():
                raise ValueError('nonfinite geometry')
            if not np.any(areas > 1e-14):
                continue
            closed = all(e.is_manifold for f in island for e in f.edges)
            shells.append(Shell(f'{obj.name}#{len(shells)+1}',xyz,faces,closed))
        return shells
    finally:
        bm.free()
        evaluated.to_mesh_clear()


def bindings(entry):
    if isinstance(entry,str):
        return [entry]
    if isinstance(entry,list):
        return entry
    result = []
    for field in ('object_names','object_name','mesh_object','component_names','component_object_names'):
        value = (entry or {}).get(field,[])
        result.extend([value] if isinstance(value,str) else value)
    return list(dict.fromkeys(result))


def pair_score(mm):
    return max(0.0,min(1.0,(ZERO_MM-mm)/(ZERO_MM-FULL_MM)))


def total(values):
    return 4*sum(values)/len(values) + 2*min(values)


def measure_pair(a, b):
    lower = upper = scored = 0.0
    controlling = None
    upper_component = None
    methods = Counter()
    for left,right in itertools.product(a,b):
        low, high, method = component_depth(left,right)
        methods[method] += 1
        depth = low
        if controlling is None or depth > scored:
            controlling = {'components':[left.name,right.name],'method':method,
                           'lower_mm':1000*low, 'upper_mm':1000*high}
        if upper_component is None or high > upper:
            upper_component = {'components':[left.name,right.name],'method':method,'upper_mm':1000*high}
        lower, upper, scored = max(lower,low), max(upper,high), max(scored,depth)
    mm = scored*1000
    return {'depth_mm':mm, 'lower_mm':lower*1000,'upper_mm':upper*1000,
            'score_range':[pair_score(upper*1000), pair_score(mm)],
            'normalized':pair_score(mm) if math.isclose(pair_score(upper*1000),pair_score(mm),abs_tol=1e-8) else None,
            'upper_controlling':upper_component,
            'controlling':controlling,'component_pair_counts':dict(methods)}


def evaluate(scene, manifest):
    graph = bpy.context.evaluated_depsgraph_get()
    all_entities = manifest.get('entities',{})
    ids = sorted({key for pair in PAIRS for key in pair})
    assigned = {name:key for key,entry in all_entities.items() for name in bindings(entry)}
    issues = {key: [] for key in ids}
    geometry, names, owners = {}, {}, {}
    for key in ids:
        declared = bindings(all_entities.get(key))
        objects = {}
        for name in declared:
            obj = scene.objects.get(name)
            if obj is None:
                issues[key].append(f'{key}: missing {name}')
                continue
            meshes = ([obj] if obj.type=='MESH' else [ch for ch in obj.children_recursive
                      if ch.type=='MESH' and assigned.get(ch.name,key)==key] if obj.type in ('EMPTY','ARMATURE') else [])
            if not meshes:
                issues[key].append(f'{key}: no mesh on {name}')
            objects.update({m.name:m for m in meshes})
        names[key] = sorted(objects)
        geometry[key] = []
        if not objects:
            issues[key].append(f'{key}: required geometry absent')
        for name in names[key]:
            if name in owners:
                message = f'{key}: {name} also belongs to {owners[name]}'
                issues[key].append(message)
                issues[owners[name]].append(message)
            owners[name] = key
            shells = [] if objects[name].hide_render else extract(objects[name],graph,scene.unit_settings.scale_length)
            if not shells:
                issues[key].append(f'{key}: {name} has no renderable mesh faces')
            geometry[key].extend(shells)
    rows = []
    for left,right in PAIRS:
        row = {'entities':[left,right]}
        errors = issues[left] + issues[right]
        if not errors:
            row.update(measure_pair(geometry[left],geometry[right]))
        else:
            row.update(normalized=0.0,depth_mm=None,score_range=[0.0,0.0],geometry_errors=errors)
        rows.append(row)
    lows, highs = zip(*(row['score_range'] for row in rows))
    point_range = [total(lows), total(highs)]
    resolved = math.isclose(*point_range, abs_tol=1e-8)
    points = point_range[0] if resolved else None
    if not resolved:
        evidence = f'Inconclusive: measured depth bounds permit {point_range[0]:.6f} to {point_range[1]:.6f} points out of six. See the per-pair geometry and methods.'
    else:
        evidence = f'Ten mesh pairs at frame 1: mean {np.mean(highs):.6f}, worst {min(highs):.6f}. Four times mean plus twice worst gives {points:.6f}/6.'
    errors = list(dict.fromkeys(msg for group in issues.values() for msg in group))
    if errors:
        evidence += ' Affected pairs scored zero: ' + '; '.join(errors)
    return {'checks':{'penetration':{'normalized':points/6 if resolved else None,'evidence':evidence}},'points':points,
            'status':'scored' if resolved else 'inconclusive',
            'point_range':point_range,'pairs':rows,'geometry_errors':errors,'objects':names,
            'thresholds_mm':{'full':FULL_MM,'zero':ZERO_MM},'blender':bpy.app.version_string,
            'metres_per_blender_unit':scene.unit_settings.scale_length,
            'limitations':'Frame 1 evaluated mesh islands interpreted as additive solids. Separate nested shells do not encode subtractive cavities. Exact convex SAT to floating-point precision. Closed nonconvex solids use sampled common-ball diameters as lower bounds, assuming simple watertight boundaries. Small intersections can be missed. Open/closed witnesses bound translation from below. Open/open crossings certify surface intersection only. Bounding boxes supply only upper bounds. Material ambiguity yields an inconclusive checkpoint. Pair depth is the maximum over component pairs; collective rigid separation can require a larger translation.'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    sub, target = args.submission.resolve(),args.output.resolve()
    blend, manifest = sub/'scene.blend',sub/'scene_manifest.json'
    if blend.is_file():
        bpy.ops.wm.open_mainfile(filepath=str(blend),load_ui=False,use_scripts=False)
    scene = bpy.context.scene
    scene.frame_set(1)
    result = evaluate(scene,json.loads(manifest.read_text()) if blend.is_file() and manifest.is_file() else {})
    result['sha256'] = {p.name:hashlib.file_digest(p.open('rb'),'sha256').hexdigest() for p in (blend,manifest,Path(__file__)) if p.is_file()}
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=target.parent,delete=False) as f:
        json.dump(result,f,indent=2,allow_nan=False)
    Path(f.name).replace(target)
    print(result['checks']['penetration']['evidence'])
    if result['status']=='inconclusive':
        raise RuntimeError('Mesh checkpoint inconclusive; diagnostic JSON written.')


if __name__=='__main__':
    main()
