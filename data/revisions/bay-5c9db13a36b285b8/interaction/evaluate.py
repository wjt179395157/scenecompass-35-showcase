"""Independent D4 probes for the loading bay. Run with MuJoCo and NumPy."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import mujoco as mj
import numpy as np

JOINTS = {
    'wheel_l': ('flatbed_wheel_l_hinge', 'low_flatbed_trailer', .35),
    'wheel_r': ('flatbed_wheel_r_hinge', 'low_flatbed_trailer', .35),
    'gate': ('wire_cage_gate_hinge', 'wire_mesh_cages', .30),
    'lid': ('compactor_lid_hinge', 'passage_waste_compactor', .30),
}
WEIGHTS = dict.fromkeys(JOINTS, 1.25) | {'perturb': 2, 'drop': 3}

SWEEP_SCOPE = {
    'sampling': 'Each joint starts parked. Contacts are sampled before actuation and after each of 600 steps. Between-step intersections may escape detection.',
    'solver_contacts': 'A reported penetration deeper than 0.01 mm involving the moving collision geometry fails, including at step zero. Wheel-to-floor support allows up to 1 mm.',
    'assembly_geometry': 'Moving-to-frame pairs of collision geoms in the manifest assembly also receive a direct distance test regardless of pair filters. More than 1 mm of new or additional overlap fails.',
    'parked_overlap': 'Existing frame overlap is recorded as the geometric baseline. It may represent a hinge fit or existing clipping. The distance test alone cannot distinguish them. Solver-reported penetrations still use the solver-contact rule.',
    'outside_assembly': 'Outside the frame, coverage depends on the engine reporting contact. Body exclusions, incompatible collision masks, and geometry with both masks zero can leave intersections unobserved. Visual meshes and moving-subtree internal pairs have no independent distance check.',
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_model(root):
    def read(path):
        if not path.resolve().is_relative_to(root):
            raise ValueError('Asset resolves outside the submission.')
        return path.read_bytes()

    folder = root / 'simulation'
    xml = read(folder / 'scene.xml')
    manifest = read(root / 'scene_manifest.json')
    tree = ET.fromstring(xml)
    assets = {}
    compiler = tree.find('compiler')
    for node in tree.iter():
        if node.tag in ('extension', 'plugin', 'include', 'model', 'attach') or 'filename' in node.attrib:
            raise ValueError(f'Unsupported external component {node.tag}.')
        if 'file' in node.attrib:
            if node.tag != 'mesh':
                raise ValueError(f'Unsupported file-backed element {node.tag}.')
            name = Path(node.attrib['file'])
            prefix = compiler.get('meshdir', compiler.get('assetdir', '')) if compiler is not None else ''
            rel = Path(prefix) / name
            if rel.is_absolute() or '..' in rel.parts or rel.suffix.lower() not in ('.obj', '.stl', '.msh'):
                raise ValueError('Expected a local declarative mesh asset.')
            assets[str(rel)] = read(folder / rel)
    asset_index = [(k, digest(v)) for k, v in sorted(assets.items())]
    model = mj.MjModel.from_xml_string(xml.decode(), assets=assets)
    if not 0 < model.opt.timestep <= .05:
        raise ValueError('Unsupported simulation timestep.')
    return model, json.loads(manifest)['entities'], dict(xml_sha256=digest(xml), manifest_sha256=digest(manifest),
        mesh_index_sha256=digest(json.dumps(asset_index).encode()), mesh_count=len(assets))


def bodies(m, entities, key):
    names = entities.get(key, {}).get('mujoco_bodies', [])
    return {i for n in names if (i := mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, n)) >= 0}


def descendants(m, roots):
    result = set(roots)
    for i in range(1, m.nbody):
        if int(m.body_parentid[i]) in result:
            result.add(i)
    return result


def colliders(m, ids):
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] in ids and (m.geom_contype[i] or m.geom_conaffinity[i])]


def fresh(m):
    d = mj.MjData(m)
    d.ctrl[:] = 0
    mj.mj_forward(m, d)
    return d


def stable(d, expected):
    return bool(np.isfinite(d.qpos).all() and np.isfinite(d.qvel).all() and not np.any(d.warning.number)
                and math.isclose(d.time, expected, rel_tol=1e-7, abs_tol=1e-8))


def contacts(m, d, ids):
    """Contact indices at the current solve, with the target geometry first."""
    if not d.ncon:
        return
    pairs = d.contact.geom
    active = np.flatnonzero(np.isin(pairs, ids).any(axis=1))
    for i in active:
        a, b = map(int, pairs[i])
        if a not in ids:
            a, b = b, a
        if b not in ids:
            yield i, a, b


def sweep(m, entities, key):
    joint, owner, target = JOINTS[key]
    j = m.joint(joint)
    a = m.actuator(joint + '_motor')
    body = int(j.bodyid[0]); parent = int(m.body_parentid[body]); aid = a.id
    owned = bodies(m, entities, owner)
    if parent not in descendants(m, owned) or j.type[0] != mj.mjtJoint.mjJNT_HINGE:
        raise ValueError(f'{joint} is not a hinge on {owner}.')
    if (m.actuator_trntype[aid] != mj.mjtTrn.mjTRN_JOINT or m.actuator_trnid[aid, 0] != j.id
            or not m.actuator_ctrllimited[aid]):
        raise ValueError('Wrong actuator transmission or missing control limits.')
    lo, hi = map(float, m.actuator_ctrlrange[aid]); ctrl = hi if abs(hi) >= abs(lo) else lo
    if not lo <= 0 <= hi or lo == hi:
        raise ValueError('Invalid control range for a parked actuator.')
    d = fresh(m); ix = int(j.qposadr[0]); home = d.qpos[ix]; dt = m.opt.timestep
    moving = descendants(m, {body}); geoms = colliders(m, moving)
    frame = colliders(m, descendants(m, owned) - moving)
    floor = bodies(m, entities, 'bay_floor_slab') if key.startswith('wheel') else set()
    axis_z = abs(float(d.xaxis[j.id, 2])); axis_ok = axis_z >= .9 if key == 'gate' else axis_z <= .2
    if not geoms or not frame or m.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT:
        raise ValueError('Missing moving/frame collision geometry or global contacts disabled.')
    # Parent-child pairs may be suppressed by the contact solver. Query them geometrically as well.
    baseline = {(g, h): min(0., mj.mj_geomDistance(m, d, g, h, .01, None)) for g in geoms for h in frame}
    worst = 0.; peak = 0.; reached = None; bad = 0; event = None; floor_depth = 0.; support_frames = 0
    d.ctrl[aid] = ctrl
    initial_hits = 0
    for step in range(601):
        if step:
            mj.mj_step(m, d)
            # Refresh pose and collisions after integration, including the last sample.
            mj.mj_forward(m, d)
        travel = float(abs(d.qpos[ix] - home)); peak = max(peak, travel)
        if reached is None and travel >= target:
            reached = step
        hits = []; supported = False
        for i, g, h in contacts(m, d, geoms):
            depth = -float(d.contact.dist[i]); other = int(m.geom_bodyid[h])
            if other in floor:
                supported = True; floor_depth = max(floor_depth, depth)
                if depth <= .001:
                    continue
            if depth > .00001:
                hits.append((depth, g, h, 'solver contact'))
        support_frames += supported and step > 0
        for (g, h), start in baseline.items():
            extra = start - mj.mj_geomDistance(m, d, g, h, .01, None)
            if extra > .001:
                hits.append((extra, g, h, 'additional frame overlap since parked pose'))
        if hits:
            if step == 0:
                initial_hits = len(hits)
            else:
                bad += 1
            depth, g, h, kind = max(hits)
            if depth > worst:
                worst = depth; event = dict(step=step, geoms=[m.geom(g).name,m.geom(h).name], metric=kind, depth_m=depth)
    healthy = stable(d, 600*dt)
    ok = reached is not None and initial_hits == 0 and bad == 0 and healthy and axis_ok
    return dict(normalized=float(ok), evidence=f'{joint} swept {peak:.5f} rad in 600 steps (required {target:.2f}). '
                f'{initial_hits} disallowed initial contacts. {bad} of 600 motion samples exceeded the tested collision limits. Axis and simulation checks: {axis_ok} and {healthy}.',
                joint=joint, actuator=a.name, ctrlrange=[lo,hi], command=ctrl, axis_abs_z=axis_z, target_rad=target,
                steps=600, duration_s=d.time, first_target_step=reached, peak_rad=peak, final_delta_rad=d.qpos[ix]-home,
                disallowed_steps=bad, worst_collision=event, wheel_floor_contact_steps=support_frames,
                initial_disallowed_contacts=initial_hits,
                initial_frame_overlaps=[dict(geoms=[m.geom(g).name, m.geom(h).name], depth_m=-dist)
                                        for (g, h), dist in baseline.items() if dist < 0],
                max_floor_penetration_m=floor_depth, tested_frame_geom_pairs=len(baseline), healthy=healthy)


def support_force(m, d, rows, support):
    # Sum the upward world component on the target. Contact frames point from geom1 to geom2.
    total = 0.; normal = 0.; wrench = np.zeros(6)
    for i, g, h in rows:
        if m.geom_bodyid[h] in support and d.contact.efc_address[i] >= 0:
            mj.mj_contactForce(m, d, i, wrench)
            sign = 1 if d.contact.geom[i,1] == g else -1
            total += sign * (wrench[:3] @ d.contact.frame[i].reshape(3,3)[:,2]); normal += wrench[0]
    return float(total), float(normal)


def relative_pose(d, body, base):
    frame = d.xmat[base].reshape(3,3)
    return frame.T @ (d.xpos[body]-d.xpos[base]), frame.T @ d.xmat[body].reshape(3,3)


def speeds(m, d, b):
    vel = np.zeros(6); mj.mj_objectVelocity(m,d,mj.mjtObj.mjOBJ_BODY,b,vel,0)
    return float(np.linalg.norm(vel[3:])), float(np.linalg.norm(vel[:3]))


def candidate_chains(m, d, entities):
    for load, carrier in [('strapped_timber_bundle','blue_timber_cart'), ('wrapped_pallet_stock','blue_orange_pallet_rack')]:
        loads = bodies(m,entities,load); carrier_ids = bodies(m,entities,carrier)
        for b in sorted(loads, key=lambda b: (-d.xipos[b,2], b)):
            if m.body_weldid[b] == 0 or m.body_mass[b] <= 0:
                continue
            gs = colliders(m,{b}); rows = list(contacts(m,d,gs))
            for base in sorted((loads - {b}) | carrier_ids):
                if m.body_weldid[b] == m.body_weldid[base] or (load == 'strapped_timber_bundle' and base in carrier_ids):
                    continue
                force,_ = support_force(m,d,rows,{base})
                if force < .25*m.body_mass[b]*abs(m.opt.gravity[2]):
                    continue
                if base in loads:
                    lower,_ = support_force(m,d,contacts(m,d,colliders(m,{base})),carrier_ids)
                    if lower <= 0:
                        continue
                yield b, base, carrier_ids, load, carrier


def load_probe(m, entities, lift):
    pre = math.ceil(.25 / m.opt.timestep)
    def settled_start():
        data = fresh(m)
        mj.mj_step(m, data, nstep=pre)
        mj.mj_forward(m, data)
        return data

    trials = []
    for chain in candidate_chains(m, settled_start(), entities):
        trials.append(test_chain(m, settled_start(), pre, chain, lift))
    if not trials:
        return dict(normalized=0., evidence='No qualifying load and gravity-bearing support pair was found.', candidates=[])
    best = max(trials, key=lambda trial: trial['normalized'])
    return dict(best, candidates=[{k: t[k] for k in ('entity', 'body', 'support', 'normalized', 'evidence')} for t in trials])


def horizontal_direction(m, d, b, base):
    # Probe a direction in which the load can move relative to the support.
    point = d.xipos[b]
    load_jac = np.zeros((3, m.nv)); support_jac = np.zeros_like(load_jac)
    mj.mj_jac(m, d, load_jac, None, point, b)
    mj.mj_jac(m, d, support_jac, None, point, base)
    planar = (load_jac - support_jac)[:2]
    if np.linalg.matrix_rank(planar) == 1:
        direction = np.linalg.svd(planar, full_matrices=False)[0][:, 0]
        direction *= np.sign(direction[np.argmax(abs(direction))])
        return np.r_[direction, 0.]
    return np.array([1., 0., 0.])


def test_chain(m, d, pre, chain, lift):
    dt = float(m.opt.timestep)
    b, base, carrier, entity, carrier_name = chain
    gs = colliders(m,{b}); bs = colliders(m,{base}); mass = float(m.body_mass[b]); gravity = -float(m.opt.gravity[2])
    if gravity <= 0:
        raise ValueError('Expected downward gravity.')
    origin, rot0 = relative_pose(d,b,base); world0 = d.xipos[b].copy(); initial_support,_ = support_force(m,d,contacts(m,d,gs),{base})
    pulse = max(1, round((.08 if lift else .006)/dt)); tail = math.ceil(2/dt)
    force = np.array([0.,0.,2*mass*gravity]) if lift else horizontal_direction(m,d,b,base)*mass*.10/(pulse*dt)
    max_relative_dx = 0.
    lost = None; touch = None; release = None; max_gap = 0.; max_dx = 0.; max_dz = 0.; foreign = None
    peak_tail_v = 0.; peak_tail_w = 0.; support_min = math.inf; lower_min = math.inf; lower_measured = base not in carrier
    baseline_lower = support_force(m,d,contacts(m,d,bs),carrier)[0] if lower_measured else None
    for k in range(pulse+tail):
        d.xfrc_applied[b,:3] = force if k < pulse else 0.
        # Solve at t_k. Contact forces at this configuration generate impulses over [t_k,t_k+dt].
        mj.mj_forward(m,d)
        rows = list(contacts(m,d,gs)); up, normal = support_force(m,d,rows,{base})
        gap = min(mj.mj_geomDistance(m,d,g,h,.5,None) for g in gs for h in bs)
        if k == pulse:
            release = dict(time_s=float(d.time), position_m=d.xpos[b].tolist(), clearance_m=gap, support_force_N=up)
        if up < .01*mass*gravity and gap > .0001 and lost is None:
            lost = float(d.time)
        if lost is not None and touch is None and k >= pulse and up > .01*mass*gravity:
            touch = dict(time_s=float(d.time), first_step_normal_impulse_Ns=normal*dt, interval_s=dt)
        for i,g,h in rows:
            if m.geom_bodyid[h] != base and d.contact.dist[i] < -.00001 and foreign is None:
                foreign = dict(time_s=float(d.time), geoms=[m.geom(g).name,m.geom(h).name], depth_m=-float(d.contact.dist[i]))
        if k >= pulse+tail-math.ceil(.2/dt):
            v,w = speeds(m,d,b); peak_tail_v=max(peak_tail_v,v); peak_tail_w=max(peak_tail_w,w)
            support_min=min(support_min,up)
        if lower_measured:
            lower_min=min(lower_min,support_force(m,d,contacts(m,d,bs),carrier)[0])
        max_gap=max(max_gap,gap); offset=d.xipos[b]-world0
        rel_motion = d.xpos[b] - d.xpos[base] - d.xmat[base].reshape(3,3) @ origin
        max_relative_dx = max(max_relative_dx, float(np.linalg.norm(rel_motion[:2])))
        max_dx=max(max_dx,float(np.linalg.norm(offset[:2]))); max_dz=max(max_dz,float(offset[2]))
        mj.mj_step(m,d)
    mj.mj_forward(m,d); pos,rot = relative_pose(d,b,base); shift=float(np.linalg.norm(pos-origin))
    angle=math.acos(float(np.clip((np.trace(rot0.T @ rot)-1)/2,-1,1)))
    settled = peak_tail_v <= .01 and peak_tail_w <= .05 and shift <= .01 and angle <= math.radians(3)
    chain_ok = support_min >= .25*mass*gravity and (not lower_measured or lower_min > 0.)
    healthy = stable(d,(pre+pulse+tail)*dt)
    motion_ok = (lost is not None and release['clearance_m'] >= .01 and release['support_force_N'] < .01*mass*gravity and touch is not None) if lift else (max_relative_dx >= .00001 and lost is None)
    ok = healthy and settled and chain_ok and foreign is None and motion_ok
    motion = (f"Release clearance {release['clearance_m']:.5f} m. First recontact impulse " +
              (f"{touch['first_step_normal_impulse_Ns']:.5f} N s." if touch else 'was absent.')) if lift else f'Horizontal impulse {np.linalg.norm(force)*pulse*dt:.5f} N s produced {max_dx:.6f} m peak horizontal motion.'
    return dict(normalized=float(ok),evidence=f'{m.body(b).name} on {m.body(base).name}. {motion} Final relative pose shift {shift:.6f} m. '
                f'Motion criterion: {motion_ok}. Resting support: {chain_ok}. Settled: {settled}. Clean motion: {foreign is None}.',
                entity=entity,carrier=carrier_name,body=m.body(b).name,support=m.body(base).name,mass_kg=mass,
                initial_support_up_N=initial_support, initial_lower_support_up_N=baseline_lower,
                pulse_start_s=pre*dt, pulse_duration_s=pulse*dt, world_force_N=force.tolist(),world_COM_torque_Nm=[0,0,0],
                applied_impulse_Ns=(force*pulse*dt).tolist(),max_horizontal_motion_m=max_dx,max_rise_m=max_dz,max_clearance_m=max_gap,
                max_relative_horizontal_motion_m=max_relative_dx,
                support_loss_s=lost,force_release=release,first_recontact=touch,first_foreign_collision=foreign,
                min_lower_support_up_N=lower_min if lower_measured else None,rest_window_min_support_up_N=support_min,
                final_time_s=d.time, final_body_position_m=d.xpos[b].tolist(),final_body_quat_wxyz=d.xquat[b].tolist(),
                final_relative_shift_m=shift, final_relative_angle_rad=angle, rest_window_peak_speed_m_s=peak_tail_v,
                rest_window_peak_angular_speed_rad_s=peak_tail_w,healthy=healthy,motion_ok=motion_ok,settled=settled,chain_ok=chain_ok)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', required=True,type=Path); parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args(); root=args.submission.resolve(); output=args.output.resolve()
    if output.is_relative_to(root):
        parser.error('Output must be outside the submission.')
    m,entities,inputs=read_model(root); checks={}
    for key,weight in WEIGHTS.items():
        try:
            item = sweep(m,entities,key) if key in JOINTS else load_probe(m,entities,key=='drop')
        except (KeyError, ValueError) as exc:
            item = dict(normalized=0., evidence=f'Probe prerequisites failed: {exc}')
        item['weight']=weight; checks[key]=item
    result=dict(checks=checks,score=sum(x['weight']*x['normalized'] for x in checks.values()),max_score=10,
                submission='sha256:' + inputs['xml_sha256'],inputs=inputs,evaluator_sha256=digest(Path(__file__).read_bytes()),mujoco=mj.__version__,
                sweep_scope=SWEEP_SCOPE,explicit_body_exclusions=int(m.nexclude),
                timestep_s=m.opt.timestep,gravity_m_s2=m.opt.gravity.tolist())
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w',dir=output.parent,delete=False) as f:
        json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
    os.replace(f.name,output)


if __name__ == '__main__':
    main()
