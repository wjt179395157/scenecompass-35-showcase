"""D3 reset-pose clearance probes for the calibrated loading bay (Z up)."""
from collections import Counter
import argparse
import hashlib
import itertools
import json
import platform
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
import trimesh

TARGETS = {'skips': ['green_trapezoid_skips'], 'rack': ['blue_orange_pallet_rack'],
           'undercarriage': ['white_box_trailer', 'low_flatbed_trailer']}
# Coordinates are fractions of oriented visual bounds: long axis, short axis, height.
GRIDS = {'skips': ((.27,.73,9),(.27,.73,9),(.28,1.015,19)),
         'rack': ((.025,.975,49),(.25,.75,5),(.07,.73,23)),
         'undercarriage': ((.32,.68,13),(.30,.70,9),(.075,.14,7))}
RADIUS_FRACTION = .012


def visual_mesh(m, d, g):
    typ = mj.mjtGeom(m.geom_type[g]).name.removeprefix('mjGEOM_').lower()
    size = m.geom_size[g]
    if typ == 'mesh':
        i = m.geom_dataid[g]
        v = m.mesh_vertadr[i]
        f = m.mesh_faceadr[i]
        vertices = m.mesh_vert[v:v+m.mesh_vertnum[i]]
        faces = m.mesh_face[f:f+m.mesh_facenum[i]]
    else:
        if typ == 'box':
            shape = trimesh.creation.box(extents=2*size)
        elif typ in ('sphere','ellipsoid'):
            shape = trimesh.creation.icosphere(subdivisions=2)
            shape.apply_scale(size[0] if typ=='sphere' else size)
        elif typ == 'cylinder':
            shape = trimesh.creation.cylinder(radius=size[0], height=2*size[1])
        elif typ == 'capsule':
            shape = trimesh.creation.capsule(radius=size[0], height=2*size[1])
        else:
            raise ValueError('Unsupported visual primitive')
        vertices, faces = shape.vertices, shape.faces
    return (vertices @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g])[faces]


def oriented_frame(points):
    # Minimum-area horizontal rectangle. Body origins and local axes are irrelevant.
    xy = points[:,:2]; hull = xy[ConvexHull(xy).vertices]
    edges = np.roll(hull,-1,axis=0)-hull
    best = None
    for e in edges:
        x = e/np.linalg.norm(e); y = np.array([-x[1],x[0]])
        frame = np.eye(3); frame[:2,:2] = np.column_stack((x,y))
        span = np.ptp(hull @ frame[:2,:2],axis=0)
        if best is None or span.prod() < best[0]-1e-10:
            if span[0]<span[1]: frame[:2,:2] = np.column_stack((y,-x))
            best = span.prod(),frame
    return best[1]


def split_skips(triangles):
    points = triangles.reshape(-1,3); axis = oriented_frame(points)[:,0]
    coords = np.unique(points @ axis); i = np.argmax(np.diff(coords)); gap = coords[i+1]-coords[i]
    if gap < .035*np.ptp(coords): raise ValueError('Two distinct skip envelopes could not be resolved')
    side = triangles.mean(axis=1) @ axis < (coords[i]+coords[i+1])/2
    return [triangles[side], triangles[~side]]


def vertical_surfaces(triangles, x, y):
    # Exact vertical line / visual-triangle intersections in the oriented frame.
    a,b,c = triangles.transpose(1,0,2); u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]; good = abs(det)>1e-14
    a,u,v,det = a[good],u[good],v[good],det[good]
    dx,dy = x-a[:,0],y-a[:,1]
    h = (dx*v[:,1]-dy*v[:,0])/det; k=(u[:,0]*dy-u[:,1]*dx)/det
    take = (h>=0)&(k>=0)&(h+k<=1)
    return np.unique(np.round((a[:,2]+h*u[:,2]+k*v[:,2])[take],8))


def skip_wall_cases(local, frame, lo, extent, radius, axes, actual_clear, target, m, d, probe, box, distance):
    """Probe visible mid-wall spans. All three fixtures share both sets of samples."""
    tangent_fractions = np.linspace(.23, .77, 7)
    heights = [.24, .33, .42]
    sides = {}
    boundary = []
    for axis, sign in itertools.product((0, 1), (-1, 1)):
        tangent = 1-axis
        points = []
        # Permute axes to reuse the visual line-triangle intersection routine.
        triangles = local[:, :, [tangent, 2, axis]]
        middle = lo[axis] + .5*extent[axis]
        for t, h in itertools.product(tangent_fractions, heights):
            point = lo.copy()
            point[tangent] += t*extent[tangent]
            point[2] += h*extent[2]
            cross = vertical_surfaces(triangles, point[tangent], point[2])
            candidates = cross[sign*(cross-middle) > .10*extent[axis]]
            if len(candidates):
                point[axis] = min(candidates, key=lambda v: abs(v-middle))
                points.append(point)
        sides[f'axis{axis}_{sign:+d}'] = len(points)
        boundary.extend(points)
    boundary = np.array(boundary).reshape(-1,3)
    cavity = np.array(list(itertools.product(*axes)))
    expected = len(tangent_fractions)*len(heights)
    def summarize(clear, hits):
        offset = 0; counts = {}
        for side, n in sides.items():
            counts[side] = int(sum(hits[offset:offset+n])); offset += n
        return dict(clear=int(clear), cavity_samples=len(cavity), wall_hits=counts,
                    normalized=float(clear/len(cavity)*min(counts.values())/expected))
    actual_hits = []
    for p in boundary:
        d.geom_xpos[probe] = frame @ p
        actual_hits.append(any(distance(g)<-1e-6*radius for g in target))
    result = {'frozen': summarize(actual_clear, actual_hits)}
    points = np.vstack([cavity,boundary]); world = points @ frame.T
    # Substitute target colliders only: a full solid, or a floor and four posts.
    corners = [([.5,.5,.08],[.50,.50,.035])]
    corners.extend(([x,y,.5],[.035,.035,.5]) for x,y in itertools.product((.04,.96),repeat=2))
    for label, fixtures in [('solid',[([.5,.5,.5],[.52,.52,.55])]), ('floor_and_corners',corners)]:
        occupied = np.zeros(len(points),dtype=bool)
        for center, half in fixtures:
            m.geom_size[box] = extent*np.array(half)
            d.geom_xpos[box] = frame @ (lo+extent*np.array(center)); d.geom_xmat[box] = frame.ravel()
            for idx,p in enumerate(world):
                d.geom_xpos[probe] = p
                occupied[idx] |= distance(box)<-1e-6*radius
        result[label] = summarize(sum(~occupied[:len(cavity)]),occupied[len(cavity):])
    return dict(expected_per_side=expected, visual_boundaries=sides, height_fractions=heights,
                tangent_fractions=tangent_fractions.tolist(), cases=result)


def evaluate(submission):
    xml = submission/'simulation/scene.xml'; manifest = submission/'scene_manifest.json'
    entities = json.loads(manifest.read_text())['entities']; spec = mj.MjSpec.from_file(str(xml))
    probe_body = spec.worldbody.add_body(mocap=True); probe_body.add_geom(type=mj.mjtGeom.mjGEOM_SPHERE,size=[.01,0,0],contype=0,conaffinity=0)
    # Hidden, independent box used only by the negative-control distance query.
    box_body = spec.worldbody.add_body(mocap=True); box_body.add_geom(type=mj.mjtGeom.mjGEOM_BOX,size=[1,1,1],contype=0,conaffinity=0)
    m = spec.compile(); d = mj.MjData(m); mj.mj_forward(m,d)
    probe,box = m.ngeom-2,m.ngeom-1
    entities_by_body = {}
    for key, entry in entities.items():
        for name in entry.get('mujoco_bodies',entry.get('muJoCo_bodies',[])):
            bid = mj.mj_name2id(m,mj.mjtObj.mjOBJ_BODY,name)
            if bid>0: entities_by_body.setdefault(bid,set()).add(key)
    owners=[]
    for bid in m.geom_bodyid:
        while bid and bid not in entities_by_body: bid=m.body_parentid[bid]
        owners.append(entities_by_body.get(bid,set()))
    solid=np.flatnonzero(m.geom_contype | m.geom_conaffinity)
    centers=d.geom_xpos[solid].copy(); bounds=m.geom_rbound[solid]; planes=m.geom_type[solid]==mj.mjtGeom.mjGEOM_PLANE
    def distance(g): return mj.mj_geomDistance(m,d,probe,int(g),.001,None)
    def visible(g):
        mat=m.geom_matid[g]; return (m.mat_rgba[mat,3] if mat>=0 else m.geom_rgba[g,3])>.01
    def triangles_for(key):
        parts=[visual_mesh(m,d,g) for g in range(probe) if key in owners[g] and visible(g)]
        if not parts: raise ValueError('No manifest-bound visible geometry')
        return np.concatenate(parts)
    cargo_key='wrapped_pallet_stock'
    # Per-geom visual boxes in the geom's own orientation bound legitimate stock.
    cargo_visual=[]
    for g in range(probe):
        if cargo_key in owners[g] and visible(g):
            frame=d.geom_xmat[g].reshape(3,3); verts=visual_mesh(m,d,g).reshape(-1,3) @ frame
            cargo_visual.append((frame,verts.min(0),verts.max(0)))
    checks={}
    for key,canonical in TARGETS.items():
        rows=[]
        for entity in canonical:
            try:
                triangles=triangles_for(entity)
                if key=='skips':
                    regions=split_skips(triangles)
                else: regions=[triangles]
                for region in regions:
                    frame=oriented_frame(region.reshape(-1,3)); local=region @ frame
                    lo=local.min(axis=(0,1)); extent=local.max(axis=(0,1))-lo
                    radius=RADIUS_FRACTION*min(extent); m.geom_size[probe,0]=radius
                    limits=GRIDS[key]; axes=[lo[i]+extent[i]*np.linspace(*axis) for i,axis in enumerate(limits)]
                    # Surround exactly this grid in the control model geometry.
                    start=np.array([a.min() for a in axes]); stop=np.array([a.max() for a in axes]); m.geom_size[box]=(stop-start)/2+2*radius
                    d.geom_xpos[box]=frame @ ((stop+start)/2); d.geom_xmat[box]=frame.ravel()
                    clear=blocked=cargo=support=control_blocked=0
                    blockers=Counter()
                    tri_min,tri_max=local.min(axis=1),local.max(axis=1)
                    # Positive control: at least one target collision geom must exist in this envelope.
                    target=[g for g in solid if entity in owners[g] and np.all(d.geom_xpos[g]@frame>=lo-radius) and np.all(d.geom_xpos[g]@frame<=lo+extent+radius)]
                    for x,y in itertools.product(*axes[:2]):
                        surfaces=vertical_surfaces(local,x,y) if key=='rack' else []
                        for z in axes[2]:
                            # Narrow visible shelves and rails may cut through the grid.
                            # Never excuse a tall solid spanning an entire opening.
                            if any(a-radius<=z<=b+radius and b-a<=.055*extent[2] for a,b in zip(surfaces[::2],surfaces[1::2])):
                                support+=1; continue
                            pos=frame @ [x,y,z]; d.geom_xpos[probe]=pos
                            near=np.linalg.norm(centers-pos,axis=1)<=bounds+radius
                            hits=[g for g in solid[near|planes] if distance(g)<-1e-6*radius]
                            stock_only=hits and key=='rack' and all(owners[g]=={cargo_key} for g in hits)
                            if stock_only and any(np.all(pos@f>=a-radius) and np.all(pos@f<=b+radius) for f,a,b in cargo_visual):
                                cargo+=1; continue
                            if hits and key=='rack' and all(owners[g]=={entity} for g in hits):
                                # Include side faces of posts and braces next to a probe.
                                point=np.array([x,y,z]); near_faces=np.all(tri_min<=point+radius,axis=1)&np.all(tri_max>=point-radius,axis=1)
                                nearby=local[near_faces]
                                if len(nearby):
                                    closest=trimesh.triangles.closest_point(nearby,np.broadcast_to(point,(len(nearby),3)))
                                    if np.min(np.linalg.norm(closest-point,axis=1))<=radius:
                                        support+=1; continue
                            if hits:
                                blocked+=1
                                for g in hits: blockers.update(owners[g] or ['unassigned'])
                            else: clear+=1
                            control_blocked+=int(distance(box)<-1e-6*radius)
                    eligible=clear+blocked
                    rows.append(dict(entity=entity, extent=extent.tolist(),radius=radius,clear=clear,blocked=blocked,cargo_only=cargo,visual_support=support,blocking_entities=dict(blockers),target_colliders=len(target),normalized=clear/eligible if eligible and target else 0.,control_blocked=control_blocked,control_normalized=(eligible-control_blocked)/eligible if eligible else None))
                    if key=='skips':
                        wall=skip_wall_cases(local,frame,lo,extent,radius,axes,clear,target,m,d,probe,box,distance)
                        rows[-1].update(wall_test=wall, normalized=wall['cases']['frozen']['normalized'])
            except (ValueError, IndexError) as error:
                rows.append(dict(entity=entity,error=type(error).__name__,normalized=0.))
        count=lambda field:sum(row.get(field,0) for row in rows)
        score=float(np.mean([row['normalized'] for row in rows])); eligible=count('blocked')+count('clear')
        checks[key]=dict(max_points=1,normalized=score,evidence=f"{count('clear')} clear, {count('blocked')} obstructed, {count('cargo_only')} stock-only and {count('visual_support')} visible support samples. The solid box control blocked {count('control_blocked')} of {eligible} scored samples.",regions=rows,grid_fractions=GRIDS[key])
        if key=='skips':
            checks[key]['evidence'] += ' Each skip is scored by cavity clearance times the lowest of four visual-wall hit fractions. Missing visual boundaries count as misses.'
    return dict(checks=checks,radius_fraction=RADIUS_FRACTION,runtime=dict(python=platform.python_version(),mujoco=mj.__version__),sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [xml,manifest]})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--submission',required=True,type=Path); parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); args.output.write_text(json.dumps(evaluate(args.submission),indent=2,allow_nan=False)+'\n')
