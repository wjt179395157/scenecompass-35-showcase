"""Evaluate the loading-bay D3 physics contract from MJCF and manifest data."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

for env in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[env] = '1'

import mujoco as mj
import numpy as np

FLOOR = 'bay_floor_slab'
RACK = 'blue_orange_pallet_rack'
STOCK = 'wrapped_pallet_stock'
TIMBER = 'strapped_timber_bundle'
CART = 'blue_timber_cart'
DOCK = 'rear_loading_dock'
CRATE = 'dock_wooden_crate'
SKIPS = 'green_trapezoid_skips'
CRATES = 'wood_sided_crates'
WHEELS = {'dark_hatchback_car': 4, 'white_commercial_van': 4,
          'white_box_trailer': 4, 'low_flatbed_trailer': 2, CART: 4}
MINIMUM = {**dict.fromkeys(WHEELS, 1), SKIPS: 2, CRATES: 3, CRATE: 1, STOCK: 3, TIMBER: 1}
CANONICAL = {'flatbed_wheel_l_hinge', 'flatbed_wheel_r_hinge', 'wire_cage_gate_hinge', 'compactor_lid_hinge'}
SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)))


def mean(seq):
    return sum(seq) / len(seq) if seq else 0.


def validate_xml(path, root, visited):
    path = path.resolve()
    if not path.is_relative_to(root):
        raise ValueError('XML outside simulation directory')
    if path in visited:
        return
    visited.add(path)
    for e in ET.parse(path).iter():
        if e.tag in ('plugin', 'extension'):
            raise ValueError('Executable model extensions are unsupported')
        if e.tag in ('include', 'model') and 'file' in e.attrib:
            validate_xml(path.parent / e.attrib['file'], root, visited)


class Scene:
    def __init__(self, submission):
        xml = submission / 'simulation/scene.xml'
        validate_xml(xml, xml.parent.resolve(), set())
        self.m = m = mj.MjModel.from_xml_path(str(xml))
        self.d = d = mj.MjData(m)
        mj.mj_forward(m, d)
        manifest = json.loads((submission / 'scene_manifest.json').read_text())
        self.assembly = manifest.get('mujoco_assemblies', {})
        self.body = [m.body(i).name or f'body#{i}' for i in range(m.nbody)]
        self.geom = [m.geom(i).name or f'geom#{i}' for i in range(m.ngeom)]
        self.owner = {}
        self.bound = defaultdict(set)
        self.bad = []
        for entity, spec in manifest.get('entities', {}).items():
            for name in spec.get('mujoco_bodies', []):
                b = mj.mj_name2id(m, mj.mjtObj.mjOBJ_BODY, name)
                if b <= 0 or (b in self.owner and self.owner[b] != entity):
                    self.bad.append([entity, name]); continue
                self.owner[b] = entity
                self.bound[entity].add(b)
        for b in range(1, m.nbody):
            parent = int(m.body_parentid[b])
            if b not in self.owner and parent in self.owner:
                self.owner[b] = self.owner[parent]
        self.roots = {e: sorted(b for b in self.bound[e] if self.owner.get(int(m.body_parentid[b])) != e)
                      for e in MINIMUM}
        self.locked = set()
        self.coupled_joints = set()
        for i in range(m.neq):
            if not d.eq_active[i]:
                continue
            ids = (int(m.eq_obj1id[i]), int(m.eq_obj2id[i]))
            if m.eq_type[i] == mj.mjtEq.mjEQ_WELD:
                if m.eq_objtype[i] == mj.mjtObj.mjOBJ_SITE:
                    ids = tuple(int(m.site_bodyid[j]) for j in ids if j >= 0)
                self.locked.update(ids)
            if m.eq_type[i] == mj.mjtEq.mjEQ_JOINT:
                self.coupled_joints.add(ids[0])
        self.collision = (m.geom_contype | m.geom_conaffinity).astype(bool)
        self.collision[m.pair_geom1] = True
        self.collision[m.pair_geom2] = True
        self.roles = [self.part_role(g) for g in range(m.ngeom)]

    def movable(self, b):
        m = self.m
        if b in self.locked or m.body_mocapid[b] >= 0 or m.body_mass[b] <= 0:
            return False
        return any(j not in self.coupled_joints and
                   (not m.jnt_limited[j] or np.ptp(m.jnt_range[j]) > 1e-6)
                   for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]))

    def part_role(self, g):
        m = self.m
        b = m.geom_bodyid[g]
        text = (self.geom[g] + ' ' + self.body[b]).lower()
        if re.search('jockey|outrigger|landing.?(leg|gear)|stand.?foot|support.?stand|drawbar.?stand', text):
            return 'stand'
        if re.search('wheel|tire|tyre|caster|castor', text):
            return 'wheel'
        if m.geom_type[g] == mj.mjtGeom.mjGEOM_CYLINDER and abs(self.d.geom_xmat[g, 8]) < .25:
            return 'wheel'
        return 'other'

    def mobility(self):
        units = {}
        scores = []
        for entity, minimum in MINIMUM.items():
            bodies = self.roots[entity]
            active = [b for b in bodies if self.movable(b)]
            denom = max(minimum, len(bodies))
            units[entity] = dict(required=minimum, active=[self.body[b] for b in active],
                                 immobile=[self.body[b] for b in bodies if b not in active], normalized=len(active)/denom)
            scores.append(len(active)/denom)
        count = sum(len(r['active']) for r in units.values())
        separate = len(units[TIMBER]['active']) >= 2 or len(units[STOCK]['active']) >= 1
        value = mean(scores) * min(1, count/10) * float(separate)
        return dict(normalized=value, units=units, independent_count=count, separate_load=separate,
                    unresolved_or_duplicate_bindings=self.bad,
                    evidence=f'{count} distinct movable assembly roots across {len(units)} required entity groups; separable load: {separate}.')

    def hinges(self):
        m, d = self.m, self.d
        declared = self.assembly.get('additional_articulated_joints', [])
        valid, used, rejected = [], set(), []
        for name in dict.fromkeys(declared):
            j = mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, name)
            if j < 0 or name in CANONICAL:
                rejected.append(name); continue
            b = int(m.jnt_bodyid[j]); e = self.owner.get(b)
            axle = d.xaxis[j]
            gs = [g for g in np.flatnonzero(self.collision & (m.body_weldid[m.geom_bodyid] == m.body_weldid[b]))
                  if self.roles[g] in ('wheel', 'stand')]
            if (e not in WHEELS or b in self.roots[e] or b in used or not self.movable(b)
                    or j in self.coupled_joints or m.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE
                    or abs(axle[2]) > .35 or not gs):
                rejected.append(name); continue
            # A cylindrical tire must rotate about its central axis, not orbit the chassis.
            def aligned(g):
                parallel = m.geom_type[g] != mj.mjtGeom.mjGEOM_CYLINDER or abs(axle @ d.geom_xmat[g].reshape(3,3)[:,2]) > .90
                return parallel and np.linalg.norm(np.cross(d.geom_xpos[g]-d.xanchor[j], axle)) <= max(.02, .2*m.geom_rbound[g])
            if any(aligned(g) for g in gs):
                valid.append(name); used.add(b)
            else:
                rejected.append(name)
        return dict(normalized=min(1., len(valid)/2), valid=valid, rejected=rejected,
                    evidence=f'{len(valid)} distinct noncanonical rolling hinges match bound wheel geometry; two required.')

    def contact_forces(self):
        """Directed upward world-Z force on the loaded geom from the supporting geom."""
        m, d = self.m, self.d
        force = np.empty(6); loads = defaultdict(float)
        for i, c in enumerate(d.contact):
            if c.efc_address < 0:
                continue
            mj.mj_contactForce(m, d, i, force)
            z = c.frame.reshape(3,3)[:,2] @ force[:3]
            a, b = int(c.geom1), int(c.geom2)
            if min(a,b) < 0 or abs(z) < .001:
                continue
            upper, lower = (b,a) if z > 0 else (a,b)
            if m.body_weldid[m.geom_bodyid[upper]] != m.body_weldid[m.geom_bodyid[lower]]:
                loads[upper,lower] += abs(z)
        return loads

    def support(self, samples):
        m = self.m
        # Keep the distribution across snapshots: transient impacts cannot supply a steady path.
        pairs = set().union(*samples)
        pair_force = {k: float(np.median([s.get(k,0.) for s in samples])) for k in pairs}
        groups = {}; detail = {}
        for e in MINIMUM:
            wheel = e in WHEELS
            roots = self.roots[e]
            rows = []
            for b in roots:
                own = {g for g in np.flatnonzero(self.collision) if self.owner.get(int(m.geom_bodyid[g])) == e
                       and self.root_of(int(m.geom_bodyid[g]), roots) == b}
                channels = defaultdict(float); contacts = []; total = 0.; good = 0.
                for (a,k), f in sorted(pair_force.items()):
                    if a not in own or k in own or f <= .001:
                        continue
                    target = self.owner.get(int(m.geom_bodyid[k]), 'unbound')
                    role = self.roles[a]; allowed = False
                    if wheel:
                        allowed = target == FLOOR and role in ('wheel','stand')
                    elif e == STOCK:
                        allowed = target == FLOOR or (target == RACK and self.rack_beam(k))
                    elif e == TIMBER:
                        allowed = target == CART or (target == TIMBER and self.root_of(int(m.geom_bodyid[k]), roots) != b)
                    else:
                        allowed = target == (DOCK if e == CRATE else FLOOR)
                    total += f
                    if allowed:
                        good += f
                        # Combine compound tire colliders with a common wheel center.
                        center = self.initial_geom[a]
                        slot = (role, *np.round(center[:2],1))
                        channels[slot] += f
                    contacts.append(dict(loaded=self.geom[a], support=self.geom[k], target=target,
                                         median_vertical_N=f, allowed=bool(allowed),
                                         observed_fraction=mean([s.get((a,k),0.) > .001 for s in samples])))
                weight = float(m.body_subtreemass[b]*abs(m.opt.gravity[2]))
                fraction = good/max(1e-9,total)
                valid = good >= .85*weight and fraction >= .95 and weight > 0
                wheels = sum(slot[0]=='wheel' and f >= .001*weight for slot,f in channels.items())
                stands = sum(slot[0]=='stand' and f >= .001*weight for slot,f in channels.items())
                coverage = 1.
                if wheel:
                    required_stand = 'trailer' in e
                    coverage = (min(wheels,WHEELS[e]) + int(required_stand and stands>0))/(WHEELS[e]+int(required_stand))
                rows.append(dict(body=self.body[b], weight_N=weight, upward_N=total, allowed_N=good,
                                 allowed_fraction=fraction, loaded_wheels=wheels, loaded_stands=stands,
                                 normalized=coverage * float(valid), contacts=contacts))
            if e == TIMBER:
                # Every accepted intra-bundle edge must have a path to the cart.
                reached = {r['body'] for r in rows if any(c['target']==CART and c['allowed'] for c in r['contacts'])}
                for _ in rows:
                    for r in rows:
                        for c in r['contacts']:
                            if c['target'] == TIMBER and c['allowed']:
                                g = self.geom.index(c['support']); support = self.root_of(int(m.geom_bodyid[g]), roots)
                                if support is not None and self.body[support] in reached:
                                    reached.add(r['body'])
                for r in rows:
                    if r['body'] not in reached:
                        r['normalized'] = 0.
            score = sum(r['normalized'] for r in rows)/max(MINIMUM[e],len(rows))
            if e == STOCK and not any(c['target']==RACK and c['allowed'] for r in rows for c in r['contacts']):
                score = 0.
            groups[e] = score; detail[e] = rows
        return dict(normalized=mean(list(groups.values())), groups=groups, bodies=detail,
                    sample_count=len(samples), sample_window_s=[2.5,3.0],
                    evidence=f'{sum(v==1 for v in groups.values())}/{len(groups)} entity groups fully supported. '
                    'Median upward contact force over the final 0.5 s; require 85% of weight and 95% on allowed paths. '
                    'Each required wheel or stand must carry at least 0.1% of assembly weight.')

    def rack_beam(self, g):
        m = self.m
        dims = np.abs(self.d.geom_xmat[g].reshape(3,3)) @ m.geom_aabb[g,3:]
        return max(dims[:2]) > 2*max(.001,dims[2]) and min(dims[:2]) < .6*max(dims[:2])

    def root_of(self, b, roots):
        while b and b not in roots:
            b = int(self.m.body_parentid[b])
        return b or None

    def simulate(self):
        m,d = self.m,self.d
        bodies = np.flatnonzero(m.body_dofnum)
        # Use the body-local bounding box of its attached rigid collision geoms,
        # including welded children. Corners are material points fixed at t=0.
        self.initial_geom = d.geom_xpos.copy()
        corners = []; missing = []; gs = np.flatnonzero(self.collision)
        for b in bodies:
            cloud = []
            for g in gs[m.body_weldid[m.geom_bodyid[gs]] == b]:
                local = m.geom_aabb[g,:3] + SIGNS*m.geom_aabb[g,3:]
                world = local @ d.geom_xmat[g].reshape(3,3).T + d.geom_xpos[g]
                cloud.extend((world-d.xpos[b]) @ d.xmat[b].reshape(3,3))
            if not cloud:
                missing.append(self.body[b]); cloud = [np.zeros(3)]
            corners.append(np.where(SIGNS>0,np.max(cloud,axis=0),np.min(cloud,axis=0)))
        corners = np.array(corners).reshape(-1,8,3)
        def world_corners():
            return corners @ d.xmat[bodies].reshape(-1,3,3).transpose(0,2,1) + d.xpos[bodies,None,:]
        initial_corners = world_corners(); initial_com = d.xipos[bodies].copy(); initial_origin = d.xpos[bodies].copy()
        overlaps = sorted((dict(depth_m=float(-c.dist), geoms=[self.geom[c.geom1],self.geom[c.geom2]])
                           for c in d.contact if c.dist < 0), key=lambda x:-x['depth_m'])
        peaks = np.zeros((len(bodies),3)); times = peaks.copy(); samples = []
        dt = float(m.opt.timestep); n = math.ceil(3/dt-1e-10); next_sample = 2.5
        for i in range(n):
            if i == n-1:
                m.opt.timestep = 3-i*dt
            mj.mj_step(m,d); mj.mj_forward(m,d)
            now = float(d.time)
            if not np.isfinite(d.qpos).all() or abs(now-min(3,(i+1)*dt))>1e-6:
                raise ValueError('Simulation diverged or restarted')
            distances = np.column_stack((np.linalg.norm(d.xipos[bodies]-initial_com,axis=1),
                                         np.linalg.norm(world_corners()-initial_corners,axis=2).max(axis=1),
                                         np.linalg.norm(d.xpos[bodies]-initial_origin,axis=1)))
            times[distances>peaks] = now; peaks = np.maximum(peaks,distances)
            if now+1e-9 >= next_sample:
                samples.append(self.contact_forces()); next_sample += .05
        m.opt.timestep = dt
        depth = overlaps[0]['depth_m'] if overlaps else 0.
        largest = float(np.max(peaks,initial=0.)); valid_gravity = bool(np.linalg.norm(m.opt.gravity-[0,0,-9.81]) < .5 and
            not (m.opt.disableflags & (mj.mjtDisableBit.mjDSBL_GRAVITY | mj.mjtDisableBit.mjDSBL_CONTACT)))
        ok = bool(len(bodies) and largest < .005 and depth <= 1e-8 and not missing and valid_gravity)
        rows = {self.body[b]: dict(zip(('max_com_m','max_corner_m','max_origin_m'),p.tolist()),
                                   peak_times_s=t.tolist()) for b,p,t in zip(bodies,peaks,times)}
        settling = dict(normalized=float(ok), steps=n, duration_s=float(d.time), timestep_s=dt, gravity=m.opt.gravity.tolist(),
                        bodies=rows, missing_geometry=missing, peak_m=largest, initial_max_penetration_m=depth,
                        initial_penetrating_contacts=overlaps, penetration_numeric_tolerance_m=1e-8,
                        evidence=f'All {len(bodies)} DOF bodies tracked every step over {d.time:.6f} s. '
                        f'Peak COM/origin/corner drift {1000*largest:.5f} mm; initial contact penetration {1000*depth:.7f} mm.')
        return self.support(samples), settling


def evaluate(submission):
    s = Scene(submission)
    checks = dict(mobility=s.mobility(), wheel_hinges=s.hinges())
    checks['load_paths'], checks['settling'] = s.simulate()
    for (key,row), weight in zip(checks.items(),(3,1,6,5)):
        row['weight'] = weight
        row['points'] = row['normalized'] * weight
    return dict(checks=checks, total_points=sum(v['points'] for v in checks.values()), max_points=15,
                mujoco_version=mj.__version__, input_sha256={f: hashlib.sha256((submission/f).read_bytes()).hexdigest()
                for f in ('scene_manifest.json','simulation/scene.xml')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    text = json.dumps(evaluate(args.submission.resolve()), indent=2, allow_nan=False) + '\n'
    args.output.write_text(text)
