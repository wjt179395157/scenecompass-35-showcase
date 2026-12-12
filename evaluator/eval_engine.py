#!/usr/bin/env python3
"""
SceneCompass Canonical Parameterized Evaluation Engine (Unified 3D & 4D)
========================================================================
- Unified Dimensions:
    G0 : Deliverable Validity Gate (0-pt multiplicative prerequisite gate)
    D1 : Spatial Layout & Geometry (3D & 4D)
    D2 : Instruction & Reference Alignment (3D & 4D)
    D3 : Physical Plausibility & Contact (3D & 4D)
    D4 : Causal Interaction (3D optional & 4D)
    D5 : Camera & Shot Framing (3D optional & 4D)
    D6 : Motion & Action Naturalness (4D only)
- Hybrid Checklist Scoring (ProxyGenBench + PrevisWorld Synthesis):
    * Code · Blender 3D/BVH Probes -> continuous [0, 1] via physical tolerance ramps
    * Code · Visual SSIM Probes    -> continuous [0, 1] via similarity ramps
    * VLM · Internal KLink Video Judge (`gemini-3.8-flash`, temperature=0.0):
        - `binary` ({0.0, 1.0}) ONLY for pure atomic existence/removal/persistence facts
        - `anchored_0_4` ({0.00, 0.25, 0.50, 0.75, 1.00}) via Two-Stage Defect-First
          Observation -> 5-Level Anchored Deduction for quality, physical causality,
          fluid/deformation realism, grasp articulation, camera continuity, and kinematics
- Unified 4-Stage Structure-Aware Score Aggregation:
    1) Every Code Probe & Internal-API VLM Probe -> normalized s_i in [0, 1]
    2) Checklist -> Rubric:
         let s_bar = mean(s_i for i in r), s_crit_min = min(s_i for critical i in r, default=1.0)
         if s_crit_min <= 0.0: R_r = 0.0
         elif s_crit_min < 0.5: R_r = s_bar * (s_crit_min / 0.5)
         else: R_r = s_bar
    3) Rubric -> Dimension:  D_k = mean(R_r for r in D_k)
    4) Dimension -> Total:   S_total = G0 * sum(W_k * D_k)   (where sum(W_k) == 100)
"""
from __future__ import annotations

from replay_guard import check_cli, revision_command

if __name__ == "__main__":
    check_cli()

import inspect
import engine_3d

import argparse
import base64
import io
import json
import os
import re
import subprocess
import tempfile
import inspect as motion_inspect
import engine_motion
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from openai import OpenAI
from PIL import Image

DIMENSION_META = {
    "D1": "Spatial Layout & Geometry",
    "D2": "Instruction & Reference Alignment",
    "D3": "Physical Plausibility & Contact",
    "D4": "Causal Interaction",
    "D5": "Camera & Shot Framing",
    "D6": "Motion & Action Naturalness",
}

DEFAULT_ANCHORS_0_4 = {
    "4": "Flawless execution (1.00): All required details, physical causality, contact wrapping, and natural acceleration/weight transfer hold cleanly with ZERO mechanical keyframe stiffness, ZERO fake rigid-disc/block physics shortcuts, and ZERO clipping or framing defects.",
    "3": "Good with minor programmatic flaws (0.75): Core requirement and causal sequence clearly succeed, but 1-2 minor local flaws appear (e.g., slightly uniform keyframe interpolation, simplified symmetric puddle/fluid spread, or simplified finger wrap without hovering or clipping).",
    "2": "Partial / noticeably mechanical or simplified (0.50): Macro event occurs, but relies on obvious programmatic shortcuts (e.g., stiff mannequin-like torso/limb motion without weight transfer, flat rigid disc uniformly scaling as liquid, paddle/mitten hand contact without wrapping, or transient framing/occlusion awkwardness).",
    "1": "Major defect / severely flawed (0.25): Core interaction, geometry, or physical causality is largely broken, detached/telekinetic, visibly interpenetrating, or out of causal order, with only partial elements recognizable.",
    "0": "Absent or contradicted (0.00): Required event, structural property, or physical outcome is missing, inverted, or completely fails.",
}


def load_internal_klink_client() -> tuple[OpenAI, str]:
    """Load internal KLink multimodal VLM API credentials on server (zero local heuristics)."""
    base_url = os.environ.get("KLINK_BASE_URL", "http://klink.internal/v1").strip()
    api_key = os.environ.get("KLINK_API_KEY", "").strip()
    vlm_model = os.environ.get("SCENECOMPASS_VLM_MODEL", "gemini-3.8-flash").strip()

    env_file = Path("/m2v_intern/wujiangtao03/.env")
    if env_file.is_file() and not api_key:
        for ln in env_file.read_text(encoding="utf-8").splitlines():
            m_env = re.match(r'^\s*(?:export\s+)?KLINK_API_KEY\s*=\s*["\']?([^"\'\s]+)["\']?', ln)
            if m_env:
                api_key = m_env.group(1).strip()

    cfg_toml = Path("/root/.codex/config.toml")
    if cfg_toml.is_file():
        txt = cfg_toml.read_text(encoding="utf-8")
        m_url = re.search(r'^\s*base_url\s*=\s*"([^"]+)"', txt, re.M)
        if m_url:
            base_url = m_url.group(1).strip()
        m_key = re.search(r'Bearer\s+(sk-[A-Za-z0-9._-]+)', txt)
        if m_key and not api_key:
            api_key = m_key.group(1).strip()
    if not api_key:
        raise RuntimeError("Internal KLink API key missing; configure KLINK_API_KEY or /root/.codex/config.toml")
    return OpenAI(base_url=base_url, api_key=api_key, timeout=240.0, max_retries=4), vlm_model


def ramp_higher_better(value: float, tau_floor: float, tau_ceil: float) -> float:
    if tau_ceil <= tau_floor:
        return 1.0 if value >= tau_ceil else 0.0
    return float(max(0.0, min(1.0, (value - tau_floor) / (tau_ceil - tau_floor))))


def ramp_lower_better(error: float, eps_tol: float, eps_max: float) -> float:
    if eps_max <= eps_tol:
        return 1.0 if error <= eps_tol else 0.0
    return float(max(0.0, min(1.0, (eps_max - error) / (eps_max - eps_tol))))


def normalize_scene_manifest(raw: dict[str, Any]) -> dict[str, Any]:
    """
    Canonicalize agent-authored scene_manifest.json before running probes:
      - Coerces entity bindings (str | list | dict) into {"object_names": [str, ...]}
      - Coerces frame indices to 1-based integers and orders start_frame <= contact_frame <= end_frame
    """
    if not isinstance(raw, dict):
        return {}
    out = dict(raw)

    norm_ents: dict[str, dict[str, list[str]]] = {}
    raw_ents = raw.get("entities")
    if isinstance(raw_ents, dict):
        for eid, spec in raw_ents.items():
            names: list[str] = []
            if isinstance(spec, str) and spec.strip():
                names = [spec.strip()]
            elif isinstance(spec, list):
                names = [str(x).strip() for x in spec if str(x).strip()]
            elif isinstance(spec, dict):
                if isinstance(spec.get("object_names"), list):
                    names.extend(str(x).strip() for x in spec["object_names"] if str(x).strip())
                elif isinstance(spec.get("object_names"), str) and spec["object_names"].strip():
                    names.append(spec["object_names"].strip())
                for k in ("object_name", "mesh_object", "armature_name"):
                    v = spec.get(k)
                    if isinstance(v, str) and v.strip():
                        names.append(v.strip())
            dedup = list(dict.fromkeys(names))
            norm_ents[str(eid)] = {"object_names": dedup}
    if norm_ents:
        out["entities"] = norm_ents

    for sec_key in ("shots", "events"):
        sec = raw.get(sec_key)
        if isinstance(sec, dict):
            norm_sec: dict[str, dict[str, Any]] = {}
            for k, item in sec.items():
                if not isinstance(item, dict):
                    continue
                d = dict(item)
                for fk in ("start_frame", "end_frame", "contact_frame"):
                    if fk in d and d[fk] is not None:
                        try:
                            d[fk] = max(1, int(round(float(d[fk]))))
                        except Exception:
                            pass
                if isinstance(d.get("start_frame"), int) and isinstance(d.get("end_frame"), int):
                    if d["start_frame"] > d["end_frame"]:
                        d["start_frame"], d["end_frame"] = d["end_frame"], d["start_frame"]
                    if isinstance(d.get("contact_frame"), int):
                        d["contact_frame"] = max(d["start_frame"], min(d["end_frame"], d["contact_frame"]))
                norm_sec[str(k)] = d
            out[sec_key] = norm_sec
    return out


def _channel_ssim(ch_a: np.ndarray, ch_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    ga = ch_a.astype(np.float64)
    gb = ch_b.astype(np.float64)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    mu1 = cv2.GaussianBlur(ga, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gb, (11, 11), 1.5)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2
    sigma1_sq = cv2.GaussianBlur(ga * ga, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gb * gb, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(ga * gb, (11, 11), 1.5) - mu1_mu2
    ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))
    if mask is not None:
        m = mask > 0
        if np.any(m):
            return float(np.mean(ssim_map[m]))
    return float(np.mean(ssim_map))


def compute_rgb_ssim(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean per-channel Structural Similarity (Wang et al., 2004) across R, G, B with optional ROI mask."""
    if img_a.shape[:2] != img_b.shape[:2]:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)
    if img_a.ndim == 2 or img_b.ndim == 2:
        ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a
        gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b
        return _channel_ssim(ga, gb, mask=mask)
    return float(np.mean([_channel_ssim(img_a[:, :, c], img_b[:, :, c], mask=mask) for c in range(3)]))


def compute_edge_ssim(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray | None = None) -> float:
    # Downsample to 320x180 and smooth fine photo texture grain before Sobel so untextured
    # white-model silhouettes align cleanly against real-photo structural boundaries.
    tw, th = 320, 180
    ia = cv2.resize(img_a, (tw, th), interpolation=cv2.INTER_AREA)
    ib = cv2.resize(img_b, (tw, th), interpolation=cv2.INTER_AREA)
    m_small = cv2.resize(mask, (tw, th), interpolation=cv2.INTER_NEAREST) if mask is not None else None
    ga = cv2.GaussianBlur(cv2.cvtColor(ia, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    gb = cv2.GaussianBlur(cv2.cvtColor(ib, cv2.cvtColor(ib, cv2.COLOR_BGR2GRAY) if False else cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    ea = cv2.Sobel(ga, cv2.CV_64F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ga, cv2.CV_64F, 0, 1, ksize=3) ** 2
    eb = cv2.Sobel(gb, cv2.CV_64F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gb, cv2.CV_64F, 0, 1, ksize=3) ** 2
    ea = np.clip(np.sqrt(ea), 0, 255).astype(np.uint8)
    eb = np.clip(np.sqrt(eb), 0, 255).astype(np.uint8)
    return _channel_ssim(ea, eb, mask=m_small)


BLENDER_PROBE_HARNESS = r'''
import bpy, json, math, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:]
cfg_path, out_path = argv[0], argv[1]
cfg = json.loads(open(cfg_path, encoding="utf-8").read())

scene = bpy.context.scene
fps = float(scene.render.fps) / max(1.0, float(scene.render.fps_base))
manifest = cfg.get("manifest") or {}
ent_map = manifest.get("entities") or {}
shot_map = manifest.get("shots") or {}
evt_map = manifest.get("events") or {}

def resolve_objs(entity_id):
    spec = ent_map.get(entity_id)
    names = []
    if isinstance(spec, str):
        names = [spec]
    elif isinstance(spec, list):
        names = [x for x in spec if isinstance(x, str)]
    elif isinstance(spec, dict):
        if isinstance(spec.get("object_names"), list):
            names.extend(spec["object_names"])
        for k in ("object_name", "mesh_object", "armature_name"):
            if isinstance(spec.get(k), str):
                names.append(spec[k])
    objs = [bpy.data.objects[n] for n in names if n in bpy.data.objects]
    other_explicit = set()
    for other_id, other_spec in ent_map.items():
        if other_id == entity_id:
            continue
        if isinstance(other_spec, dict) and isinstance(other_spec.get("object_names"), list):
            other_explicit.update(other_spec["object_names"])
    expanded = []
    for o in objs:
        expanded.append(o)
        if o.type in ("ARMATURE", "EMPTY"):
            expanded.extend([
                ch for ch in o.children_recursive
                if ch.type == "MESH" and ch.name not in other_explicit
            ])
    seen, uniq = set(), []
    for o in expanded:
        if o.name not in seen:
            seen.add(o.name)
            uniq.append(o)
    return uniq

def build_world_bvh(objs, dg, inset_m=0.0):
    verts, polys, sample_pts = [], [], []
    offset = 0
    for o in objs:
        if o.type != "MESH" or o.hide_render:
            continue
        eo = o.evaluated_get(dg)
        me = eo.to_mesh()
        if not me.vertices:
            eo.to_mesh_clear()
            continue
        mw = eo.matrix_world
        sc = mw.to_scale()
        xs_l = [v.co.x for v in me.vertices]
        ys_l = [v.co.y for v in me.vertices]
        zs_l = [v.co.z for v in me.vertices]
        min_dim = min(
            abs(sc.x) * (max(xs_l) - min(xs_l)),
            abs(sc.y) * (max(ys_l) - min(ys_l)),
            abs(sc.z) * (max(zs_l) - min(zs_l)),
        )
        eff_inset = min(inset_m, 0.22 * min_dim) if inset_m > 0.0 else 0.0
        nmat = mw.to_3x3().inverted_safe().transposed()
        local_v = []
        for v in me.vertices:
            wv = mw @ v.co
            if eff_inset > 0.0:
                wn = (nmat @ v.normal).normalized()
                wv = wv - wn * eff_inset
            verts.append(wv)
            local_v.append(wv)
            sample_pts.append(wv)
        me.calc_loop_triangles()
        for tri in me.loop_triangles:
            i0, i1, i2 = tri.vertices[0], tri.vertices[1], tri.vertices[2]
            polys.append((i0 + offset, i1 + offset, i2 + offset))
            if len(local_v) < 256:
                v0, v1, v2 = local_v[i0], local_v[i1], local_v[i2]
                sample_pts.append((v0 + v1 + v2) / 3.0)
                sample_pts.append((v0 + v1) * 0.5)
        offset += len(me.vertices)
        eo.to_mesh_clear()
    if not verts or not polys:
        return None, [], [], 0
    return BVHTree.FromPolygons(verts, polys), verts, sample_pts, len(polys)

def min_surface_distance(pts_a, bvh_b, pts_b, bvh_a):
    if bvh_a.overlap(bvh_b):
        return 0.0
    best = 1e9
    for v in pts_a[::max(1, len(pts_a) // 500)]:
        _, _, _, dist = bvh_b.find_nearest(v)
        if dist is not None and dist < best:
            best = dist
    for v in pts_b[::max(1, len(pts_b) // 500)]:
        _, _, _, dist = bvh_a.find_nearest(v)
        if dist is not None and dist < best:
            best = dist
    return best

def resolve_window(params):
    if "frame_range" in params:
        return int(params["frame_range"][0]), int(params["frame_range"][1])
    eid = params.get("event_id")
    if eid and eid in evt_map:
        ev = evt_map[eid]
        sf = int(ev.get("start_frame", scene.frame_start))
        ef = int(ev.get("end_frame", sf))
        if params.get("use_contact_frame") and "contact_frame" in ev:
            cf = int(ev["contact_frame"])
            pad = int(params.get("contact_pad_frames", 2))
            return max(scene.frame_start, cf - pad), min(scene.frame_end, cf + pad)
        return sf, ef
    return scene.frame_start, scene.frame_end

def shot_window(params, shots):
    sid = params['shot_id']
    order = params.get('shot_order', [sid])
    previous = 0
    for name in order:
        row = shots.get(name) or {}
        start, end = row.get('start_frame'), row.get('end_frame')
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError(f'{name}: missing or invalid shot interval {start}..{end}')
        if 'shot_order' in params and start != previous + 1:
            raise ValueError(f'{name}: expected contiguous start at {previous + 1}')
        previous = end
    if 'total_frames' in params and previous != params['total_frames']:
        raise ValueError('Last shot does not reach the required final frame')
    bounds = shots[sid]['start_frame'], shots[sid]['end_frame']
    for actual, required in zip(bounds, params.get('expected_frames', params.get('default_window', ()))):
        if required and actual != required:
            raise ValueError(f'{sid}: submitted interval {bounds} differs from storyboard')
    return bounds


def pool_metrics(view, north, east, delta, looks, rights):
    """Axes and displacement are scene-relative; no Blender world-axis convention."""
    from math import hypot

    def dot(a, b):
        return sum(x*y for x, y in zip(a,b))

    along = dot(delta, north)
    distance = {1: max(0, along), 2: hypot(max(0, -along), delta[2]),
                3: None, 4: max(0, -along)}[view]
    good = 0
    for look, right in zip(looks, rights):
        if view < 3:
            ok = dot(look, north) > abs(dot(look, east)) and dot(right, east) > 0
        else:
            ok = dot(look, east) > 0 and dot(right, north) < 0
            if view == 3:
                ok = ok and dot(look, north) > 0
        good += int(ok)
    return distance, good / max(1, len(looks))


def relay_progress(view, north, starts, ends):
    # Positive motion along the race axis is required for each visible lane.
    sign = 1 if view == 1 else -1
    return sum(a is not None and b is not None and
               sign * sum((y-x)*n for x,y,n in zip(a,b,north)) > 0
               for a,b in zip(starts,ends)) / len(starts)


def storyboard_camera(p):
    # Globals here are supplied by the Blender harness at integration time.
    sid = p['shot_id']
    sf, ef = shot_window(p, shot_map)
    name = shot_map[sid].get('camera_object')
    if not name or name == p.get('exclude_camera') or p.get('require_camera', name) != name:
        raise ValueError(f'{sid}: wrong or missing camera {name!r}')
    frames = sorted({*range(sf, ef+1, max(1,p.get('stride',4))), ef})
    if not (scene.frame_start <= sf <= ef <= scene.frame_end):
        raise ValueError(f'{sid}: shot outside scene timeline')
    for marker in scene.timeline_markers:
        if marker.camera and sf <= marker.frame <= ef and marker.camera.name != name:
            raise ValueError(f'{sid}: {marker.camera.name} active at {marker.frame}')
    targets = p['must_frame_entities']
    meshes = {tid: resolve_objs(tid) for tid in targets}
    def geometry(tid, dg):
        _, vs, _, _ = build_world_bvh(meshes.get(tid) or resolve_objs(tid), dg)
        return vs
    def center(vertices):
        return sum(vertices, Vector((0,0,0))) / len(vertices)
    margin = p.get('ndc_margin', .02)
    positions, looks, rights = [], [], []
    hits = 0
    view = p.get('pool_view')
    endpoints = []
    for f in frames:
        scene.frame_set(f)
        if not scene.camera or scene.camera.name != name or scene.camera.type != 'CAMERA':
            raise ValueError(f'{sid}: declared camera {name} inactive at {f}')
        dg = bpy.context.evaluated_depsgraph_get()
        cam = scene.camera.evaluated_get(dg)
        transform = cam.matrix_world
        positions.append(transform.translation.copy())
        if view:
            if f == sf:
                def landmark(tid):
                    vs = geometry(tid, dg)
                    if not vs:
                        raise ValueError(f'{sid}: unresolved pool landmark {tid}')
                    return Vector(tuple((min(v[i] for v in vs)+max(v[i] for v in vs))/2 for i in range(3)))
                north = landmark('bulkhead_touch_pads') - landmark('pool_water_surface')
                north.z = 0
                if north.length < .01:
                    raise ValueError(f'{sid}: pool longitudinal axis undefined')
                north.normalize()
                east = north.cross(Vector((0,0,1)))
            rotation = transform.to_quaternion()
            looks.append(rotation @ Vector((0,0,-1)))
            rights.append(rotation @ Vector((1,0,0)))
        if view in (1,4) and f in (sf,ef):
            suffix = 'in' if view == 1 else 'out'
            swimmers = [geometry(f's{lane}_{suffix}', dg) for lane in range(2,6)]
            endpoints.append([center(vs) if vs else None for vs in swimmers])
        for tid in targets:
            vs = geometry(tid, dg)
            if not vs:
                continue
            mid, top = [world_to_camera_view(scene, cam, v) for v in (center(vs),max(vs,key=lambda v:v.z))]
            hits += int(mid.z > 0 and top.z > 0 and margin <= mid.x <= 1-margin and margin <= mid.y <= 1-margin and 0 <= top.x <= 1 and margin <= top.y <= 1-margin)
    vis = hits / (len(frames)*len(targets))
    travel = sum((b-a).length for a,b in zip(positions,positions[1:]))
    metres = scene.unit_settings.scale_length or 1
    travel *= metres
    signed, facing = None, 1.0
    if view:
        signed, facing = pool_metrics(view, north, east, (positions[-1]-positions[0])*metres, looks, rights)
    race = relay_progress(view, north, *endpoints) if view in (1,4) else 1.0
    credited = travel if signed is None else signed
    minimum = p.get('min_camera_travel_m',0)
    fraction = min(1, credited/minimum) if minimum else 1
    return dict(raw_value=vis*fraction*facing*race, vis_rate=vis, camera_travel_m=travel,
                evidence=f'{sid} [{sf},{ef}] {name}: framing={vis:.3f}, path={travel:.2f}m, credited travel={credited:.2f}/{minimum:g}m, viewing direction={facing:.3f}, race direction={race:.3f}')


# final35 probefix: planted sole slip
def foot_parts(objects, side):
    """Prefer a distinct sole mesh, then foot mesh, then foot-weighted skin vertices."""
    import re

    def rank(name):
        name = re.sub(r'([a-z])([A-Z])', r'\1 \2', name)
        words = set(re.findall(r'[a-z]+', name.lower()))
        if not words.intersection((side, side[0])):
            return 0
        if 'sole' in words:
            return 3
        return 2 if words.intersection(('foot', 'shoe', 'boot')) else 0

    candidates = []
    for obj in objects:
        if obj.type != 'MESH' or obj.hide_render:
            continue
        priority = rank(obj.name)
        if priority:
            candidates.append((priority, obj, None))
        groups = {g.index for g in obj.vertex_groups if rank(g.name)}
        if groups:
            candidates.append((1, obj, groups))
    best = max((r for r, _, _ in candidates), default=0)
    return [(o, g) for r, o, g in candidates if r == best]


def sole_contact(parts, dg, floor, ray_z, margin):
    # Track corresponding evaluated vertices across frames, so rocking onto a toe
    # does not create a fictitious displacement from a changing contact centroid.
    contacts = {}
    min_gap = None
    for obj, groups in parts:
        eo = obj.evaluated_get(dg)
        if eo.hide_render:
            continue
        for v in eo.data.vertices:
            if groups and not any(g.group in groups and g.weight >= 0.5 for g in v.groups):
                continue
            pt = eo.matrix_world @ v.co
            hit = floor.ray_cast((pt.x, pt.y, ray_z), (0, 0, -1))[0]
            if hit is None:
                continue
            gap = pt.z - hit.z
            min_gap = gap if min_gap is None else min(min_gap, gap)
            if abs(gap) <= margin:
                contacts[obj.name, v.index] = (pt.x, pt.y)
    return contacts if min_gap is not None and min_gap >= -margin else {}


def planted_sole_slip(p):
    from statistics import median

    sf, ef = resolve_window(p)
    frames = sorted({*range(sf, ef + 1, p['stride']), ef})
    actors = p['actor_ids']
    feet = {(a, side): foot_parts(resolve_objs(a), side) for a in actors for side in ('left', 'right')}
    floor_objects = resolve_objs(p['floor_entity'])
    scale = scene.unit_settings.scale_length or 1.0
    margin = p['stance_margin_m'] / scale
    bindings = {f'{a}/{s}': [o.name for o, _ in parts] for (a, s), parts in feet.items()}
    evidence = {'window': [sf, ef], 'foot_meshes': bindings}
    if not all(feet.values()) or not floor_objects or sf < scene.frame_start or ef > scene.frame_end or ef <= sf:
        return dict(evidence='Missing foot/floor bindings or invalid frame window', raw_value=1e9, **evidence)
    previous = {}
    samples = {a: [] for a in actors}
    for i, frame in enumerate(frames):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        floor, verts, _, _ = build_world_bvh(floor_objects, dg)
        if floor is None:
            return dict(evidence=f'Missing floor surface at frame {frame}', raw_value=1e9, **evidence)
        ray_z = max(v.z for v in verts) + 1.0
        speeds = {a: [] for a in actors}
        for foot, parts in feet.items():
            current = sole_contact(parts, dg, floor, ray_z, margin)
            last = previous.get(foot, {})
            shared = current.keys() & last.keys()
            if shared:
                distance = median(math.dist(current[k], last[k]) for k in shared)
                speeds[foot[0]].append(distance * scale * fps / (frame - frames[i-1]))
            previous[foot] = current
        for actor in actors:
            if speeds[actor]:
                samples[actor].append(max(speeds[actor]))
    # At least one supporting foot per actor over half of the sampled intervals.
    # Use the worse actor; a stable partner cannot hide an unsupported/sliding lifter.
    counts = {a: len(v) for a, v in samples.items()}
    intervals = len(frames) - 1
    vals = [sorted(v)[int(.75 * (len(v)-1))] if len(v)*2 >= intervals else 1e9
            for v in samples.values()]
    val = max(vals)
    return dict(raw_value=val, supported_intervals=counts, intervals=intervals,
                evidence=f'Planted sole slip, m/s per actor {dict(zip(actors, vals))}; '
                         f'supported intervals {counts}/{intervals}; bound feet {bindings}', **evidence)


results = {}
for probe in cfg.get("blender_probes", []):
    pid = probe["id"]
    ptype = probe["probe_type"]
    p = probe.get("params") or {}
    try:
        if ptype == "entity_presence_and_bounds":
            req_ids = p.get("entity_ids", [])
            missing, resolved_mesh_sets = [], []
            for eid in req_ids:
                objs = [o for o in resolve_objs(eid) if o.type == "MESH"]
                if not objs:
                    missing.append(eid)
                else:
                    resolved_mesh_sets.append((eid, set(o.name for o in objs)))
            merged_pairs = []
            for i in range(len(resolved_mesh_sets)):
                for j in range(i + 1, len(resolved_mesh_sets)):
                    if resolved_mesh_sets[i][1] == resolved_mesh_sets[j][1]:
                        merged_pairs.append(f"{resolved_mesh_sets[i][0]}=={resolved_mesh_sets[j][0]}")
            ratio = (len(req_ids) - len(missing)) / max(1, len(req_ids))
            if merged_pairs:
                ratio *= 0.5
            results[pid] = {
                "raw_value": ratio,
                "missing": missing,
                "merged_pairs": merged_pairs,
                "evidence": f"Resolved {len(req_ids)-len(missing)}/{len(req_ids)} required entities; merged_pairs={merged_pairs}"
            }

        elif ptype == "named_camera_inventory":
            missing = [name for name in p['cameras'] if name not in scene.objects or scene.objects[name].type != 'CAMERA' or scene.objects[name].hide_render]
            results[pid] = dict(raw_value=1-len(missing)/len(p['cameras']), evidence=f'Missing or hidden calibrated cameras: {missing}')

        elif ptype == "stair_mesh_measure":
            scene.frame_set(1)
            results[pid] = stair_measure(resolve_objs(p['entity']), bpy.context.evaluated_depsgraph_get(), p['metric'], p['minimum'])

        elif ptype == "object_removed_check":
            forbidden = [s.lower() for s in p.get("forbidden_name_substrings", [])]
            remaining = [
                o.name for o in scene.objects
                if o.type in ("MESH", "CURVE") and not o.hide_render and any(sub in o.name.lower() for sub in forbidden)
            ]
            results[pid] = {
                "raw_value": 1.0 if not remaining else 0.0,
                "remaining": remaining,
                "evidence": f"Remaining forbidden visible objects: {remaining}"
            }

        elif ptype == "vessel_fill_and_depletion":
            sf = int(p.get("start_frame", scene.frame_start))
            ef = int(p.get("end_frame", scene.frame_end))

            def eval_fill(vessel_id, liq_id, f_idx):
                scene.frame_set(f_idx)
                dg = bpy.context.evaluated_depsgraph_get()
                _, v_verts, _, _ = build_world_bvh(resolve_objs(vessel_id), dg)
                _, l_verts, _, _ = build_world_bvh(resolve_objs(liq_id), dg)
                if not v_verts:
                    return None
                z0 = min(v.z for v in v_verts)
                z1 = max(v.z for v in v_verts)
                hv = max(1e-4, z1 - z0)
                if not l_verts:
                    return 0.0
                zl = max(v.z for v in l_verts)
                if zl <= z0 + 0.004:
                    return 0.0
                return max(0.0, min(1.2, (zl - z0) / hv))

            f1_s = eval_fill(p["glass_1"], p["glass_1_liquid"], sf)
            f2_s = eval_fill(p["glass_2"], p["glass_2_liquid"], sf)
            f1_e = eval_fill(p["glass_1"], p["glass_1_liquid"], ef)
            f2_e = eval_fill(p["glass_2"], p["glass_2_liquid"], ef)
            fp_s = eval_fill(p["source_pitcher"], p["source_liquid"], sf)
            fp_e = eval_fill(p["source_pitcher"], p["source_liquid"], ef)

            if None in (f1_s, f2_s, f1_e, f2_e, fp_s, fp_e):
                results[pid] = {"raw_value": 0.0, "evidence": "Missing bound vessel or liquid mesh"}
            else:
                min_f, max_f = float(p.get("min_fill", 0.35)), float(p.get("max_fill", 0.85))
                max_diff = float(p.get("max_level_diff", 0.12))
                min_drop = float(p.get("min_source_drop_ratio", 0.30))

                s_empty = 1.0 if (f1_s <= 0.10 and f2_s <= 0.10) else 0.0
                s_g1 = 1.0 if (min_f <= f1_e <= max_f) else max(0.0, 1.0 - min(abs(f1_e - min_f), abs(f1_e - max_f)) / 0.20)
                s_g2 = 1.0 if (min_f <= f2_e <= max_f) else max(0.0, 1.0 - min(abs(f2_e - min_f), abs(f2_e - max_f)) / 0.20)
                diff = abs(f1_e - f2_e)
                s_sym = 1.0 if diff <= max_diff else max(0.0, 1.0 - (diff - max_diff) / 0.18)
                drop = (fp_s - fp_e) / max(1e-4, fp_s)
                s_drop = min(1.0, max(0.0, drop / max(1e-4, min_drop)))
                val = 0.20 * s_empty + 0.30 * (0.5 * (s_g1 + s_g2)) + 0.20 * s_sym + 0.30 * s_drop
                results[pid] = {
                    "raw_value": float(val),
                    "evidence": f"Glass1 {f1_s:.2f}->{f1_e:.2f}, Glass2 {f2_s:.2f}->{f2_e:.2f} (|diff|={diff:.2f}), Pitcher {fp_s:.2f}->{fp_e:.2f} (drop={drop:.1%})"
                }

        elif ptype == "surface_contact_distance":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 1)))
            mode = p.get("agg", "min")
            a_list = p.get("multi_entity_a") or [p["entity_a"]]
            ent_b = p["entity_b"]
            dists = []
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                bvh_b, _, pb, _ = build_world_bvh(resolve_objs(ent_b), dg)
                if not bvh_b:
                    continue
                frame_gaps = []
                for aid in a_list:
                    bvh_a, _, pa, _ = build_world_bvh(resolve_objs(aid), dg)
                    if bvh_a:
                        frame_gaps.append(min_surface_distance(pa, bvh_b, pb, bvh_a))
                    else:
                        frame_gaps.append(9.99)
                if frame_gaps:
                    dists.append(max(frame_gaps))
            if not dists:
                val = 9.99
            elif mode == "min":
                val = float(min(dists))
            elif mode == "max":
                val = float(max(dists))
            elif mode == "p75":
                val = float(sorted(dists)[int(0.75 * (len(dists) - 1))])
            elif mode == "p90":
                val = float(sorted(dists)[int(0.90 * (len(dists) - 1))])
            else:
                val = float(sum(dists) / len(dists))
            label_a = "+".join(a_list)
            results[pid] = {
                "raw_value": val,
                "window": [sf, ef],
                "evidence": f"{mode} surface gap({label_a} <-> {ent_b}) over frames [{sf},{ef}] = {val*1000:.1f} mm (min={min(dists)*1000:.1f}mm, max={max(dists)*1000:.1f}mm)" if dists else f"Missing geometry for {label_a} or {ent_b}"
            }

        elif ptype == "sustained_contact_frames":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 1)))
            thresh_m = float(p.get("contact_thresh_m", 0.015))
            a_list = p.get("multi_entity_a") or [p["entity_a"]]
            ent_b = p["entity_b"]
            dists = []
            held_frames = 0
            cur_streak, best_streak = 0, 0
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                bvh_b, _, pb, _ = build_world_bvh(resolve_objs(ent_b), dg)
                if not bvh_b:
                    continue
                frame_gaps = []
                for aid in a_list:
                    bvh_a, _, pa, _ = build_world_bvh(resolve_objs(aid), dg)
                    if bvh_a:
                        frame_gaps.append(min_surface_distance(pa, bvh_b, pb, bvh_a))
                    else:
                        frame_gaps.append(9.99)
                if frame_gaps:
                    wg = max(frame_gaps)
                    dists.append(wg)
                    if wg <= thresh_m:
                        held_frames += stride
                        cur_streak += stride
                        if cur_streak > best_streak:
                            best_streak = cur_streak
                    else:
                        cur_streak = 0
            label_a = "+".join(a_list)
            min_g = min(dists) * 1000.0 if dists else 9990.0
            results[pid] = {
                "raw_value": float(held_frames),
                "window": [sf, ef],
                "evidence": (
                    f"Sustained contact (<={thresh_m*1000:.0f}mm) for ({label_a} <-> {ent_b}) over [{sf},{ef}]: "
                    f"held={held_frames} frames (longest_streak={best_streak}f, min_gap={min_g:.1f}mm)"
                ),
            }

        elif ptype == "bvh_interpenetration":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 3)))
            skin_m = float(p.get("contact_skin_m", 0.0025))
            pair_specs = p.get("pairs") or [[p["entity_a"], p["entity_b"]]]
            worst = 0.0
            worst_pair = ""
            worst_frame = sf
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                cache = {}
                for ea, eb in pair_specs:
                    if ea not in cache:
                        cache[ea] = build_world_bvh(resolve_objs(ea), dg, inset_m=skin_m)
                    if eb not in cache:
                        cache[eb] = build_world_bvh(resolve_objs(eb), dg, inset_m=skin_m)
                    bvh_a, _, _, npoly_a = cache[ea]
                    bvh_b, _, _, npoly_b = cache[eb]
                    if bvh_a and bvh_b:
                        ov = bvh_a.overlap(bvh_b)
                        if ov:
                            hit_a = len(set(pair[0] for pair in ov)) / max(1, npoly_a)
                            hit_b = len(set(pair[1] for pair in ov)) / max(1, npoly_b)
                            r = min(1.0, max(hit_a, hit_b))
                        else:
                            r = 0.0
                        if r >= worst:
                            worst = float(r)
                            worst_pair = f"{ea}<->{eb}"
                            worst_frame = f
            results[pid] = {
                "raw_value": worst,
                "evidence": f"Peak normal-inset ({skin_m*1000:.1f}mm) BVH triangle-overlap fraction across {len(pair_specs)} pair(s) over [{sf},{ef}] = {worst:.4f} (worst: {worst_pair or 'none'} @ frame {worst_frame})"
            }

        elif ptype == "fluid_puddle_dynamics":
            ev = evt_map.get(p.get("event_id", "")) or {}
            cf = int(ev.get("contact_frame", ev.get("start_frame", 390)))
            ef = int(p.get("end_frame", max(cf + 45, int(ev.get("end_frame", cf + 45)))))
            pre_f = max(scene.frame_start, int(ev.get("start_frame", cf)) - 15)
            fluid_id = p["fluid_entity"]
            surf_id = p["surface_entity"]
            vessel_id = p["vessel_entity"]

            scene.frame_set(pre_f)
            dg0 = bpy.context.evaluated_depsgraph_get()
            _, surf_v0, _, _ = build_world_bvh(resolve_objs(surf_id), dg0)
            desk_top_z = max((v.z for v in surf_v0), default=0.75)

            def puddle_stats(f_idx):
                scene.frame_set(f_idx)
                dg = bpy.context.evaluated_depsgraph_get()
                _, fv, _, _ = build_world_bvh(resolve_objs(fluid_id), dg)
                vis = [v for v in fv if v.z >= desk_top_z - 0.003]
                if len(vis) < 4:
                    return 0.0, 0.0, None, 0
                xs = [v.x for v in vis]
                ys = [v.y for v in vis]
                zs = [v.z for v in vis]
                dx, dy = max(xs) - min(xs), max(ys) - min(ys)
                area_bb = dx * dy
                cx, cy = 0.5 * (max(xs) + min(xs)), 0.5 * (max(ys) + min(ys))
                radii = [math.hypot(v.x - cx, v.y - cy) for v in vis]
                r_outer = sorted(radii)[int(0.85 * (len(radii) - 1))] if radii else 0.0
                outer_r = [r for r in radii if r >= 0.70 * max(1e-5, r_outer)]
                r_mean = sum(outer_r) / max(1, len(outer_r))
                r_cv = (math.sqrt(sum((r - r_mean) ** 2 for r in outer_r) / max(1, len(outer_r))) / max(1e-5, r_mean))
                hover_gap = max(0.0, min(zs) - desk_top_z)
                return area_bb, r_cv, (Vector((cx, cy, desk_top_z)), hover_gap), len(vis)

            pre_area, _, _, _ = puddle_stats(pre_f)
            mid_area, _, mid_meta, _ = puddle_stats(min(scene.frame_end, cf + 10))
            end_area, end_cv, end_meta, n_verts = puddle_stats(min(scene.frame_end, ef))

            scene.frame_set(min(scene.frame_end, cf + 8))
            dg_c = bpy.context.evaluated_depsgraph_get()
            _, vv, _, _ = build_world_bvh(resolve_objs(vessel_id), dg_c)
            rim_gap = 0.0
            if vv and mid_meta is not None:
                p_ctr = mid_meta[0]
                rim_gap = min(math.hypot(v.x - p_ctr.x, v.y - p_ctr.y) for v in vv)

            s_pre = 1.0 if pre_area <= 0.0004 else max(0.0, 1.0 - pre_area / 0.01)
            s_grow = 1.0 if (end_area >= 0.012 and end_area > mid_area * 1.08) else (0.5 if end_area >= 0.004 else 0.0)
            s_flush = 1.0 if (end_meta and end_meta[1] <= 0.004) else 0.4
            s_rim = 1.0 if rim_gap <= 0.08 else max(0.0, 1.0 - (rim_gap - 0.08) / 0.20)
            s_organic = min(1.0, (end_cv / 0.12)) * (1.0 if n_verts >= 32 else 0.6)
            raw_val = 0.25 * s_pre + 0.25 * s_grow + 0.20 * s_rim + 0.10 * s_flush + 0.20 * s_organic
            results[pid] = {
                "raw_value": float(raw_val),
                "evidence": (
                    f"pre_area@{pre_f}={pre_area*1e4:.1f}cm2, spread={mid_area*1e4:.1f}->{end_area*1e4:.1f}cm2, "
                    f"vessel_xy_gap={rim_gap*1000:.1f}mm, contour_irregularity_cv={end_cv:.3f} (verts={n_verts})"
                ),
            }

        elif ptype == "static_landmark_world_lock":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 8)))
            eids = p.get("entity_ids") or [p["entity_a"]]
            worst_drift = 0.0
            worst_id = ""
            for eid in eids:
                centers = []
                for f in range(sf, ef + 1, stride):
                    scene.frame_set(f)
                    dg = bpy.context.evaluated_depsgraph_get()
                    _, av, _, _ = build_world_bvh(resolve_objs(eid), dg)
                    if av:
                        centers.append(sum(av, Vector((0, 0, 0))) / len(av))
                if len(centers) < 2:
                    worst_drift = max(worst_drift, 9.99)
                    worst_id = f"{eid}:missing"
                else:
                    c0 = centers[0]
                    d = max((c - c0).length for c in centers)
                    if d >= worst_drift:
                        worst_drift = float(d)
                        worst_id = eid
            results[pid] = {
                "raw_value": worst_drift,
                "evidence": f"Max 3D world drift across static landmarks {eids} over [{sf},{ef}] = {worst_drift*1000:.1f} mm (worst: {worst_id})",
            }

        elif ptype == "entity_off_camera_at_frame":
            f_chk = int(p.get("frame", 1))
            shot_id = p.get("shot_id", "")
            cam_name = (shot_map.get(shot_id) or {}).get("camera_object", "")
            cam_obj = bpy.data.objects.get(cam_name) if cam_name else scene.camera
            eids = p.get("entity_ids") or [p["entity_a"]]
            scene.frame_set(f_chk)
            dg = bpy.context.evaluated_depsgraph_get()
            if cam_obj is None or cam_obj.type != "CAMERA":
                results[pid] = {"raw_value": 1.0, "evidence": f"Missing camera for {shot_id} at frame {f_chk}"}
            else:
                in_view_frac = 0.0
                for eid in eids:
                    _, av, _, _ = build_world_bvh(resolve_objs(eid), dg)
                    if not av:
                        in_view_frac = max(in_view_frac, 1.0)
                    else:
                        step_v = max(1, len(av) // 120)
                        pts = av[::step_v]
                        vis = 0
                        for pt in pts:
                            ndc = world_to_camera_view(scene, cam_obj, pt)
                            if ndc.z > 0.0 and 0.0 <= ndc.x <= 1.0 and 0.0 <= ndc.y <= 1.0:
                                vis += 1
                        in_view_frac = max(in_view_frac, vis / max(1, len(pts)))
                results[pid] = {
                    "raw_value": float(in_view_frac),
                    "evidence": f"In-frustum vertex fraction of off-camera entities {eids} at frame {f_chk} = {in_view_frac:.4f} (0.0000 = strictly off-camera)",
                }

        elif ptype == "continuous_rehearsal_travel":
            results[pid] = rehearsal_travel(scene, resolve_objs, p)

        elif ptype == "entity_displacement_range":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 4)))
            targets = p.get("targets") or [{"entity_id": p["entity_a"], "min_travel_m": float(p.get("min_travel_m", 1.0))}]
            sub_scores, notes = [], []
            for t in targets:
                eid = t["entity_id"]
                req_m = float(t.get("min_travel_m", 1.0))
                min_net_m = float(t.get("min_net_displacement_m", 0.5 * req_m))
                centers = []
                for f in range(sf, ef + 1, stride):
                    scene.frame_set(f)
                    dg = bpy.context.evaluated_depsgraph_get()
                    _, av, _, _ = build_world_bvh(resolve_objs(eid), dg)
                    if av:
                        centers.append(sum(av, Vector((0, 0, 0))) / len(av))
                if len(centers) < 2:
                    sub_scores.append(0.0)
                    notes.append(f"{eid}:missing")
                    continue
                path_m = sum((centers[i] - centers[i - 1]).length for i in range(1, len(centers)))
                net_m = (centers[-1] - centers[0]).length
                s_path = min(1.0, path_m / max(1e-4, req_m))
                s_net = min(1.0, net_m / max(1e-4, min_net_m))
                sub_scores.append(0.5 * (s_path + s_net))
                notes.append(f"{eid}:path={path_m:.2f}m/net={net_m:.2f}m(req>={req_m:.1f}m)")
            val = float(sum(sub_scores) / max(1, len(sub_scores)))
            results[pid] = {
                "raw_value": val,
                "evidence": f"3D trajectory travel over [{sf},{ef}]: " + ", ".join(notes),
            }

        elif ptype == "planted_sole_slip_speed":
            results[pid] = planted_sole_slip(p)

        elif ptype == "foot_skating_speed":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 2)))
            actor_ids = p.get("actor_ids") or [p["entity_a"]]
            floor_id = p.get("floor_entity")
            stance_margin = float(p.get("stance_margin_m", 0.035))
            scene.frame_set(sf)
            dg0 = bpy.context.evaluated_depsgraph_get()
            floor_z = 0.0
            if floor_id:
                _, fl_v, _, _ = build_world_bvh(resolve_objs(floor_id), dg0)
                if fl_v:
                    floor_z = max(v.z for v in fl_v)
            slip_speeds = []
            for aid in actor_ids:
                prev_pt = None
                for f in range(sf, ef + 1, stride):
                    scene.frame_set(f)
                    dg = bpy.context.evaluated_depsgraph_get()
                    _, av, _, _ = build_world_bvh(resolve_objs(aid), dg)
                    low = [v for v in av if v.z <= floor_z + stance_margin]
                    if len(low) >= 3:
                        low_sorted = sorted(low, key=lambda v: v.z)[:max(3, len(low) // 5)]
                        cur_pt = sum(low_sorted, Vector((0, 0, 0))) / len(low_sorted)
                        if prev_pt is not None:
                            dt = stride / max(1.0, fps)
                            spd = math.hypot(cur_pt.x - prev_pt.x, cur_pt.y - prev_pt.y) / dt
                            slip_speeds.append(spd)
                        prev_pt = cur_pt
                    else:
                        prev_pt = None
            val = float(sorted(slip_speeds)[int(0.75 * (len(slip_speeds) - 1))]) if slip_speeds else 0.0
            results[pid] = {
                "raw_value": val,
                "evidence": f"p75 planted-foot horizontal slip speed over [{sf},{ef}] = {val:.3f} m/s ({len(slip_speeds)} stance samples)"
            }

        elif ptype == "storyboard_camera":
            results[pid] = storyboard_camera(p)

        elif ptype == "camera_shot_and_frustum":
            sid = p.get("shot_id")
            sh = shot_map.get(sid) or {}
            sf = int(sh.get("start_frame", p.get("default_start", scene.frame_start)))
            ef = int(sh.get("end_frame", p.get("default_end", scene.frame_end)))
            cam_name = sh.get("camera_object")
            cam_obj = bpy.data.objects.get(cam_name) if cam_name else None
            stride = max(1, int(p.get("stride", 4)))
            if 'required_camera' in p:
                if (cam_name != p['required_camera'] or cam_obj is None or cam_obj.type != 'CAMERA'
                        or cam_obj.name not in scene.objects or cam_obj.hide_render
                        or sf != p['required_frame'] or ef != p['required_frame']):
                    results[pid] = dict(raw_value=0.0, evidence=f'Invalid camera or frame binding for {sid}: {cam_name!r} [{sf},{ef}]')
                    continue
            target_ids = p.get("must_frame_entities", [])
            margin = float(p.get("ndc_margin", 0.02))

            in_frame_hits, total_checks = 0, 0
            cam_positions = []
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                active_cam = cam_obj or scene.camera
                if not active_cam or active_cam.type != "CAMERA":
                    continue
                cam_positions.append(active_cam.evaluated_get(dg).matrix_world.translation.copy())
                for tid in target_ids:
                    _, verts, _, _ = build_world_bvh(resolve_objs(tid), dg)
                    if not verts:
                        total_checks += 1
                        continue
                    center = sum(verts, Vector((0, 0, 0))) / len(verts)
                    top_pt = max(verts, key=lambda v: v.z)
                    ndc_c = world_to_camera_view(scene, active_cam, center)
                    ndc_t = world_to_camera_view(scene, active_cam, top_pt)
                    ok_c = (margin <= ndc_c.x <= 1.0 - margin) and (margin <= ndc_c.y <= 1.0 - margin) and (ndc_c.z > 0)
                    ok_t = (0.0 <= ndc_t.x <= 1.0) and (margin <= ndc_t.y <= 1.0 - margin) and (ndc_t.z > 0)
                    in_frame_hits += int(ok_c and ok_t)
                    total_checks += 1
            travel_m = sum((cam_positions[i] - cam_positions[i-1]).length for i in range(1, len(cam_positions)))
            vis_rate = in_frame_hits / max(1, total_checks)
            min_travel = float(p.get("min_camera_travel_m", 0.0))
            travel_factor = 1.0 if min_travel <= 0 else min(1.0, travel_m / min_travel)
            results[pid] = {
                "raw_value": vis_rate * travel_factor,
                "vis_rate": vis_rate,
                "camera_travel_m": travel_m,
                "evidence": f"Shot {sid} [{sf},{ef}] cam={cam_name or (scene.camera.name if scene.camera else None)}: framing_rate={vis_rate:.2%}, cam_travel={travel_m:.2f}m (req>={min_travel:.2f}m)"
            }
    except Exception as exc:
        results[pid] = {"raw_value": 0.0, "error": str(exc), "error_type": type(exc).__name__, "evidence": f"Probe error: {exc}"}

open(out_path, "w", encoding="utf-8").write(json.dumps(results, indent=2, ensure_ascii=False))
'''


BLENDER_PROBE_HARNESS = (motion_inspect.getsource(engine_motion.grade_track) + '\n' +
                         motion_inspect.getsource(engine_motion.rehearsal_travel) + '\n' + BLENDER_PROBE_HARNESS)


def extract_mp4_clip_data_url(video_path: Path, start_frame: int, end_frame: int, pad_frames: int = 24) -> tuple[str, int, int]:
    """Slice an H.264 MP4 clip covering [start_frame - pad_frames, end_frame + pad_frames] for direct VLM video inspection."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()

    sf = max(1, start_frame - pad_frames)
    ef = min(total_f, end_frame + pad_frames)
    t_start = max(0.0, (sf - 1) / fps)
    duration = max(0.5, (ef - sf + 1) / fps)

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        clip_path = Path(tmp.name)
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-ss", f"{t_start:.3f}", "-i", str(video_path),
                "-t", f"{duration:.3f}", "-vf", "scale='min(960,iw)':-2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "24", "-an",
                str(clip_path),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        b64 = base64.b64encode(clip_path.read_bytes()).decode("ascii")
        return f"data:video/mp4;base64,{b64}", sf, ef
    finally:
        clip_path.unlink(missing_ok=True)


def build_timestamped_mosaic(video_path: Path, frame_indices: list[int], title: str) -> str:
    """Extract exact native frames with burned-in Frame # / timestamp labels as frame-accurate evidence anchors."""
    cap = cv2.VideoCapture(str(video_path))
    total_f = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720

    cols = min(4, max(1, len(frame_indices)))
    rows = (len(frame_indices) + cols - 1) // cols
    tw = 420
    th = int(round(tw * h / max(1, w)))
    canvas = np.zeros((rows * th + 32, cols * tw, 3), dtype=np.uint8)
    canvas[:] = (22, 22, 26)
    cv2.putText(canvas, title[:96], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 225, 255), 1, cv2.LINE_AA)

    for idx, f_num in enumerate(frame_indices):
        f0 = max(0, min(total_f - 1, f_num - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ok, frame = cap.read()
        tile = cv2.resize(frame, (tw, th)) if (ok and frame is not None) else np.zeros((th, tw, 3), dtype=np.uint8)
        cv2.rectangle(tile, (0, 0), (210, 24), (12, 12, 16), -1)
        cv2.putText(tile, f"Frame {f0+1} ({f0/fps:.2f}s)", (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 130), 1, cv2.LINE_AA)
        r, c = divmod(idx, cols)
        canvas[32 + r * th : 32 + (r + 1) * th, c * tw : (c + 1) * tw] = tile
    cap.release()

    pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_im.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_static_views_mosaic(image_paths: list[Path], title: str, preserve_aspect=False) -> str:
    """Arrange rendered 3D multi-view inspection PNGs into a labeled 2xN mosaic for VLM evaluation."""
    cols = min(3, max(1, len(image_paths)))
    rows = (len(image_paths) + cols - 1) // cols
    tw, th = 480, 270
    canvas = np.zeros((rows * th + 32, cols * tw, 3), dtype=np.uint8)
    canvas[:] = (22, 22, 26)
    cv2.putText(canvas, title[:96], (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 225, 255), 1, cv2.LINE_AA)
    for idx, pth in enumerate(image_paths):
        im = cv2.imread(str(pth))
        if preserve_aspect and im is not None:
            scale = min(tw / im.shape[1], th / im.shape[0])
            width, height = max(1, round(im.shape[1]*scale)), max(1, round(im.shape[0]*scale))
            left, top = (tw-width)//2, (th-height)//2
            tile = np.zeros((th, tw, 3), dtype=np.uint8)
            tile[top:top+height, left:left+width] = cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
        else:
            tile = cv2.resize(im, (tw, th)) if im is not None else np.zeros((th, tw, 3), dtype=np.uint8)
        cv2.rectangle(tile, (0, 0), (260, 24), (12, 12, 16), -1)
        cv2.putText(tile, pth.stem[:32], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 235, 130), 1, cv2.LINE_AA)
        r, c = divmod(idx, cols)
        canvas[32 + r * th : 32 + (r + 1) * th, c * tw : (c + 1) * tw] = tile
    pil_im = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    pil_im.save(buf, format="JPEG", quality=86)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


BLENDER_3D_MULTIVIEW_HARNESS = r'''
import bpy, math, os, sys
from pathlib import Path
from mathutils import Vector

out_dir = Path(sys.argv[sys.argv.index("--") + 1])
out_dir.mkdir(parents=True, exist_ok=True)
scene = bpy.context.scene
scene.frame_set(scene.frame_start)

def configure_cycles_cpu():
    scene.render.engine = "CYCLES"
    if hasattr(scene, "cycles"):
        scene.cycles.device = "CPU"
        scene.cycles.samples = 12
        scene.cycles.use_denoising = False
        scene.cycles.max_bounces = 3
        scene.cycles.transparent_max_bounces = 6

# Headless Linux without X11/Wayland cannot initialize OpenGL for EEVEE/Workbench; use Cycles CPU directly
if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    configure_cycles_cpu()
else:
    for eng in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE", "CYCLES"):
        try:
            if eng == "CYCLES":
                configure_cycles_cpu()
            else:
                scene.render.engine = eng
            break
        except Exception:
            continue

def render_still(out_path: Path):
    scene.render.filepath = str(out_path)
    try:
        bpy.ops.render.render(write_still=True)
    except Exception:
        pass
    if not out_path.is_file() and scene.render.engine != "CYCLES":
        configure_cycles_cpu()
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"

# 1) Render up to 8 native/calibrated cameras evenly distributed across all scene cameras
all_cams = sorted([o for o in scene.objects if o.type == "CAMERA" and not o.hide_render], key=lambda o: o.name)
if len(all_cams) <= 8:
    cams = all_cams
else:
    pick = sorted(set(
        [int(round(i * (len(all_cams) - 1) / 7.0)) for i in range(8)]
        + [i for i, o in enumerate(all_cams) if "0005" in o.name or "wide" in o.name.lower()]
    ))[:8]
    cams = [all_cams[i] for i in pick]
for c in cams:
    scene.camera = c
    safe = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in c.name)
    render_still(out_dir / f"cam_{safe}.png")

# 2) Render 4 diagnostic quadrant oblique views covering the scene bounding box
dg = bpy.context.evaluated_depsgraph_get()
pts = []
for o in scene.objects:
    if o.type == "MESH" and not o.hide_render:
        eo = o.evaluated_get(dg)
        for corner in eo.bound_box:
            pts.append(eo.matrix_world @ Vector(corner))
if pts:
    xs, ys, zs = [p.x for p in pts], [p.y for p in pts], [p.z for p in pts]
    center = Vector((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.45 * (min(zs) + max(zs))))
    span = max(2.5, min(35.0, math.hypot(max(xs) - min(xs), max(ys) - min(ys))))
    cam_data = bpy.data.cameras.new("_EvalDiagCam")
    cam_data.lens = 30.0
    cam_obj = bpy.data.objects.new("_EvalDiagCam", cam_data)
    scene.collection.objects.link(cam_obj)
    for tag, (dx, dy, dz) in [("quad_SE", (0.85, -0.85, 0.52)), ("quad_SW", (-0.85, -0.85, 0.52)), ("quad_NE", (0.85, 0.85, 0.52)), ("quad_NW", (-0.85, 0.85, 0.52))]:
        cam_obj.location = center + Vector((dx * span, dy * span, dz * span))
        direction = center - cam_obj.location
        cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.camera = cam_obj
        render_still(out_dir / f"{tag}.png")
'''


# final35 native camera and contour checks v3
def optical_error(scene, camera, record):
    """Measure a custom lens by rendering nine asymmetric targets through its camera data."""
    import bpy
    import math
    import numpy as np
    import os

    w, h = scene.render.resolution_x, scene.render.resolution_y
    nw, nh = record['image']['width_px'], record['image']['height_px']
    k = record['intrinsics']['K']
    grid = bpy.data.scenes.new('_imagefix_projection')
    mesh = bpy.data.meshes.new('_imagefix_marks')
    mat = bpy.data.materials.new('_imagefix_emission')
    lens = bpy.data.objects.new('_imagefix_lens', camera.evaluated_get(bpy.context.evaluated_depsgraph_get()).data.copy())
    lens_data = lens.data
    marks = bpy.data.objects.new('_imagefix_marks', mesh)
    fd = os.memfd_create('projection.png')
    path = f'/proc/self/fd/{fd}'
    image = None
    try:
        grid.collection.objects.link(lens)
        grid.collection.objects.link(marks)
        grid.camera = lens
        grid.render.engine = 'CYCLES'
        grid.cycles.device = 'CPU'
        grid.cycles.shading_system = True
        grid.cycles.samples = 4
        grid.cycles.use_denoising = False
        grid.render.film_transparent = True
        grid.render.resolution_percentage = 100
        grid.render.resolution_x, grid.render.resolution_y = w, h
        grid.render.pixel_aspect_x = scene.render.pixel_aspect_x
        grid.render.pixel_aspect_y = scene.render.pixel_aspect_y
        grid.render.image_settings.color_mode = 'RGBA'
        grid.render.image_settings.file_format = 'PNG'
        grid.render.threads_mode = 'FIXED'
        grid.render.threads = 2
        mat.use_nodes = True
        nodes = mat.node_tree.nodes
        mat.node_tree.links.new(nodes.new('ShaderNodeEmission').outputs[0], nodes.get('Material Output').inputs['Surface'])
        mesh.materials.append(mat)
        positions = [(0.11,.14),(.47,.10),(.87,.17),(.16,.49),(.53,.52),(.90,.45),(.09,.87),(.44,.81),(.84,.91)]
        vertices = []
        for x, y in positions:
            for dx, dy in [(-5,-5),(-5,5),(5,5),(5,-5)]:
                u, v = (x+dx/w)*nw, (y+dy/h)*nh
                vertices.append(((u-k[0][2])/k[0][0], -(v-k[1][2])/k[1][1], -1))
        mesh.from_pydata(vertices, [], [list(range(i,i+4)) for i in range(0,len(vertices),4)])
        bpy.ops.render.render(scene=grid.name)
        bpy.data.images['Render Result'].save_render(path, scene=grid)
        image = bpy.data.images.load(path, check_existing=False)
        values = np.empty(w*h*4, dtype=np.float32)
        image.pixels.foreach_get(values)
        alpha = values.reshape(h,w,4)[::-1,:,3]
        errors = []
        for x,y in positions:
            cx,cy = x*w,y*h
            left,top = int(cx)-22,int(cy)-22
            ys,xs = np.where(alpha[top:top+45,left:left+45] > .5)
            if len(xs) < 45:
                return float(math.hypot(w,h))
            errors.append(math.hypot(left+xs.mean()+.5-cx,top+ys.mean()+.5-cy))
        return float(max(errors))
    finally:
        if image is not None:
            bpy.data.images.remove(image)
        os.close(fd)
        bpy.data.scenes.remove(grid)
        bpy.data.objects.remove(marks,do_unlink=True)
        bpy.data.objects.remove(lens,do_unlink=True)
        bpy.data.cameras.remove(lens_data)
        bpy.data.meshes.remove(mesh)
        bpy.data.materials.remove(mat)


def projection_error(scene, camera, record):
    import bpy
    import math
    from mathutils import Vector

    if camera.data.type == 'CUSTOM':
        return optical_error(scene, camera, record)
    if camera.data.type != 'PERSP':
        return None
    native = record['image']
    width, height = native['width_px'], native['height_px']
    k = record['intrinsics']['K']
    render = scene.render
    w, h = render.resolution_x, render.resolution_y
    dg = bpy.context.evaluated_depsgraph_get()
    evaluated = camera.evaluated_get(dg)
    matrix = evaluated.calc_matrix_camera(dg, x=w, y=h, scale_x=render.pixel_aspect_x,
                                          scale_y=render.pixel_aspect_y)
    residuals = []
    for x in (0.1, 0.5, 0.9):
        for y in (0.1, 0.5, 0.9):
            ray_x = (x * width - k[0][2]) / k[0][0]
            ray_y = (y * height - k[1][2]) / k[1][1]
            clip = matrix @ Vector((ray_x, -ray_y, -1, 1))
            u, v = (1 + clip.x / clip.w) / 2, (1 - clip.y / clip.w) / 2
            residuals.append(math.hypot((u-x)*w, (v-y)*h))
    return max(residuals)


def render_calibrated(scene, camera, record, target, render_still):
    import json
    render = scene.render
    w, h = record['image']['width_px'], record['image']['height_px']
    previous = (render.resolution_x, render.resolution_y, render.use_border, render.use_crop_to_border)
    try:
        render.resolution_x = min(1280, w)
        render.resolution_y = round(render.resolution_x * h / w)
        render.use_border = render.use_crop_to_border = False
        error = projection_error(scene, camera, record)
        target.parent.mkdir(exist_ok=True)
        # Two pixels on the inspection raster allow rounding and small Blender K approximations.
        valid = error is not None and error <= 2.0
        target.with_suffix('.json').write_text(json.dumps({'max_error_px': error, 'valid': valid,
            'raster': [render.resolution_x, render.resolution_y]}))
        render_still(target)
        if not target.is_file():
            raise RuntimeError(f'Calibrated render failed: {target}')
    finally:
        render.resolution_x, render.resolution_y, render.use_border, render.use_crop_to_border = previous


def calibration_records(task_dir, spec):
    import json
    from pathlib import PurePosixPath
    records = {}
    refs = {}
    for rubric in spec['rubrics']:
        for row in rubric['checkpoints']:
            p = row['params']
            if 'calibration_file' in p:
                refs[p['candidate_camera']] = p['ref_image']
            if p.get('calibrated_pairs'):
                images = p['reference_images']
                if [PurePosixPath(img).stem for img in images] != p['candidate_cameras']:
                    raise ValueError(f"Camera/reference pairing mismatch in {row['id']}")
                refs.update(zip(p['candidate_cameras'], images))
    for camera, image in refs.items():
        path = task_dir / 'cameras' / (camera+'.json')
        record = json.loads(path.read_text())
        intr = record['intrinsics']
        k = intr['K']
        if (intr['model'] != 'PINHOLE' or intr['distortion']['model'] != 'none'
                or k[0][1] or k[1][0] or k[2] != [0, 0, 1] or min(k[0][0], k[1][1]) <= 0
                or record['image']['path'] != image
                or (intr['calibration_width_px'], intr['calibration_height_px']) !=
                   (record['image']['width_px'], record['image']['height_px'])):
            raise ValueError(f"Unsupported calibration in {path}")
        records[camera] = record
    return records


def boundary_f1(reference, candidate):
    """Symmetric contour precision/recall with one pixel of alignment tolerance."""
    import cv2
    import numpy as np

    def edges(image):
        small = cv2.resize(image, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (3, 3), 0.8)
        return cv2.Canny(gray, 35, 85, L2gradient=True) > 0

    a, b = edges(reference), edges(candidate)
    if not a.any() or not b.any():
        return 0.0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    def covered(points, other):
        near = cv2.dilate(other.astype(np.uint8), kernel)
        return float(near[points].mean())

    precision, recall = covered(b, a), covered(a, b)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def render_case_cameras(blend_path, spec, out_dir, task_dir):
    # Use a fresh evaluator-owned directory; submitted or stale PNGs cannot satisfy a pair.
    preamble = BLENDER_3D_MULTIVIEW_HARNESS.split('# 1) Render up to 8')[0]
    plan = spec['inspection_cameras']
    script = preamble + inspect.getsource(engine_3d.render_name) + f"\nscene.frame_set({spec['inspection_frame']!r})\n"
    records = calibration_records(task_dir, spec)
    script += inspect.getsource(optical_error) + "\n" + inspect.getsource(projection_error) + "\n" + inspect.getsource(render_calibrated)
    script += f"\nrecords = {records!r}\n"
    script += f"for name in {plan!r}:\n" + """    camera = scene.objects.get(name)
    if camera is None or camera.type != 'CAMERA' or camera.hide_render:
        continue
    scene.camera = camera
    target = out_dir / render_name(name)
    if name in records:
        render_calibrated(scene, camera, records[name], target, render_still)
    else:
        render_still(target)
    if not target.is_file():
        raise RuntimeError(f'Inspection render failed for {name}')
"""
    script += BLENDER_3D_MULTIVIEW_HARNESS[BLENDER_3D_MULTIVIEW_HARNESS.index('# 2) Render 4'):]
    path = out_dir / 'inspection.py'
    path.write_text(script, encoding='utf8')
    subprocess.run(['blender', '-b', str(blend_path), '--python-exit-code', '1', '--python', str(path), '--', str(out_dir)], timeout=2400, check=True)
    return sorted(out_dir.glob('*.png'))


def ensure_3d_inspection_renders(blend_path: Path, submission_dir: Path) -> list[Path]:
    """Render deterministic native-camera + 4-quadrant inspection PNGs for 3D_Track submissions."""
    render_dir = submission_dir / "_eval_renders"
    existing = sorted(render_dir.glob("*.png")) if render_dir.is_dir() else []
    if len(existing) >= 4:
        return existing
    if not blend_path.is_file():
        return []
    with tempfile.NamedTemporaryFile(suffix=".py", mode="w", encoding="utf-8", delete=False) as tf:
        tf.write(BLENDER_3D_MULTIVIEW_HARNESS)
        script_p = Path(tf.name)
    try:
        subprocess.run(
            ["blender", "-b", str(blend_path), "--python", str(script_p), "--", str(render_dir)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=900,
            check=False,
        )
    except Exception:
        pass
    finally:
        script_p.unlink(missing_ok=True)
    return sorted(render_dir.glob("*.png")) if render_dir.is_dir() else []


def run_mujoco_probes(submission_dir: Path, mujoco_probes: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Deterministic MuJoCo 4.x passive gravity-settling & actuator-sweep physics probes for 3D_Track."""
    out: dict[str, dict[str, Any]] = {}
    xml_path = submission_dir / "simulation" / "scene.xml"
    if not xml_path.is_file():
        for cp in mujoco_probes:
            out[cp["id"]] = {"raw_value": 9.99 if (cp.get("norm", {}).get("kind") == "lower_better") else 0.0, "evidence": "Missing submission/simulation/scene.xml"}
        return out
    try:
        import mujoco
    except ImportError:
        raise
    try:
        model = mujoco.MjModel.from_xml_path(str(xml_path))
    except Exception as exc:
        for cp in mujoco_probes:
            out[cp["id"]] = {"raw_value": 9.99 if (cp.get("norm", {}).get("kind") == "lower_better") else 0.0, "evidence": f"MuJoCo XML load error: {exc}"}
        return out

    for cp in mujoco_probes:
        pid = cp["id"]
        ptype = cp.get("probe_type", "mujoco_gravity_settling")
        p = cp.get("params") or {}
        try:
            if ptype == "mujoco_gravity_settling":
                data = mujoco.MjData(model)
                mujoco.mj_forward(model, data)
                # Identify non-world bodies that possess degrees of freedom (free or articulated)
                movable_bids = [b for b in range(1, model.nbody) if model.body_dofnum[b] > 0]
                min_movable = int(p.get("min_movable_bodies", 3))
                if len(movable_bids) < min_movable:
                    out[pid] = {
                        "raw_value": 9.99,
                        "evidence": f"Only {len(movable_bids)} movable MuJoCo bodies with DOFs found (req>={min_movable}; movable props must not be welded static)",
                    }
                    continue
                init_pos = {b: data.xpos[b].copy() for b in movable_bids}
                init_pen = max([0.0] + [max(0.0, -float(data.contact[i].dist)) for i in range(data.ncon)])
                sim_sec = float(p.get("settle_seconds", 2.5))
                n_steps = max(100, min(5000, int(round(sim_sec / max(1e-4, model.opt.timestep)))))
                for _ in range(n_steps):
                    mujoco.mj_step(model, data)
                drifts = [float(np.linalg.norm(data.xpos[b] - init_pos[b])) for b in movable_bids]
                max_drift = max(drifts) if drifts else 0.0
                worst_err = max(max_drift, init_pen * 2.0)
                out[pid] = {
                    "raw_value": worst_err,
                    "evidence": f"MuJoCo gravity settle ({sim_sec:.1f}s across {len(movable_bids)} DOF bodies): max_drift={max_drift*1000:.2f}mm, max_init_pen={init_pen*1000:.2f}mm",
                }
            elif ptype == 'articulated_joint_inventory':
                types = (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                count = sum(int(j) in types for j in model.jnt_type)
                out[pid] = dict(raw_value=min(1, count/p['minimum']), evidence=f'{count} hinge/slide joints; required {p["minimum"]}')
            elif ptype == "mujoco_actuator_sweep":
                req_acts = p.get("actuator_names") or []
                min_joints = int(p.get("min_articulated_joints", max(1, len(req_acts))))
                hinge_slide_jnts = [
                    j for j in range(model.njnt)
                    if int(model.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))
                ]
                if len(hinge_slide_jnts) < min_joints:
                    out[pid] = {"raw_value": 0.0, "evidence": f"Found {len(hinge_slide_jnts)} hinge/slide joints (req>={min_joints})"}
                    continue
                passed_sweeps, notes = 0, []
                sweep_steps = max(600, min(4000, int(round(2.0 / max(1e-4, model.opt.timestep)))))
                targets = req_acts if req_acts else [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j) or f"jnt_{j}" for j in hinge_slide_jnts[:4]]
                for tgt in targets:
                    data = mujoco.MjData(model)
                    mujoco.mj_forward(model, data)
                    aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, tgt)
                    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, tgt.replace("_motor", ""))
                    if p.get('require_named_actuator'):
                        if aid < 0:
                            notes.append(f'{tgt}:missing actuator')
                            continue
                        if int(model.actuator_trntype[aid]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                            notes.append(f'{tgt}:expected joint transmission')
                            continue
                        actual = int(model.actuator_trnid[aid, 0])
                        expected = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, p['required_joint'])
                        if actual not in hinge_slide_jnts or actual != expected:
                            notes.append(f'{tgt}:incorrect joint binding')
                            continue
                        jid = actual
                    if aid >= 0:
                        jid = int(model.actuator_trnid[aid, 0]) if jid < 0 else jid
                        qadr = int(model.jnt_qposadr[jid])
                        q0 = float(data.qpos[qadr])
                        cr = model.actuator_ctrlrange[aid]
                        hi = float(cr[1]) if abs(cr[1] - q0) >= abs(cr[0] - q0) else float(cr[0])
                        data.ctrl[aid] = hi
                        for _ in range(sweep_steps):
                            mujoco.mj_step(model, data)
                        travel = abs(float(data.qpos[qadr]) - q0)
                    elif jid >= 0:
                        qadr, dadr = int(model.jnt_qposadr[jid]), int(model.jnt_dofadr[jid])
                        q0 = float(data.qpos[qadr])
                        data.qfrc_applied[dadr] = 15.0
                        for _ in range(400):
                            mujoco.mj_step(model, data)
                        travel = abs(float(data.qpos[qadr]) - q0)
                    else:
                        notes.append(f"{tgt}:missing")
                        continue
                    ok = (not np.any(np.isnan(data.qpos))) and travel >= float(p.get("min_travel_rad_or_m", 0.25))
                    passed_sweeps += int(ok)
                    notes.append(f"{tgt}:travel={travel:.3f}({'ok' if ok else 'short'})")
                ratio = passed_sweeps / max(1, len(targets))
                out[pid] = {"raw_value": float(ratio), "evidence": "MuJoCo sweep: " + ", ".join(notes)}
        except Exception as exc:
            out[pid] = {"raw_value": 0.0, "evidence": f"MuJoCo probe error: {exc}"}
    return out


def shot_window(params, shots):
    sid = params['shot_id']
    order = params.get('shot_order', [sid])
    previous = 0
    for name in order:
        row = shots.get(name) or {}
        start, end = row.get('start_frame'), row.get('end_frame')
        if type(start) is not int or type(end) is not int or not 1 <= start <= end:
            raise ValueError(f'{name}: missing or invalid shot interval {start}..{end}')
        if 'shot_order' in params and start != previous + 1:
            raise ValueError(f'{name}: expected contiguous start at {previous + 1}')
        previous = end
    if 'total_frames' in params and previous != params['total_frames']:
        raise ValueError('Last shot does not reach the required final frame')
    bounds = shots[sid]['start_frame'], shots[sid]['end_frame']
    for actual, required in zip(bounds, params.get('expected_frames', params.get('default_window', ()))):
        if required and actual != required:
            raise ValueError(f'{sid}: submitted interval {bounds} differs from storyboard')
    return bounds


def run_vlm_checkpoint(
    client: OpenAI,
    vlm_model: str,
    cp_spec: dict[str, Any],
    video_path: Path | None,
    task_dir: Path,
    manifest: dict[str, Any],
    static_renders: list[Path] | None = None,
) -> dict[str, Any]:
    """
    Query internal KLink VLM API (`gemini-3.8-flash`) at temperature=0 using continuous MP4 video clip
    + timestamped frame anchors. Supports:
      - `scoring_mode == "binary"`: {0.0, 1.0} ONLY for pure atomic existence/removal/persistence facts
      - `scoring_mode == "anchored_0_4"` (default): Two-Stage Defect-First Observation -> 0..4 integer
        anchored deduction normalized to {0.00, 0.25, 0.50, 0.75, 1.00}.
    """
    p = cp_spec.get("params") or {}
    scoring_mode = p.get("scoring_mode", "anchored_0_4")
    if p.get('candidate_cameras'):
        video_path = None
        all_views = static_renders or []
        static_renders = engine_3d.select_renders(all_views, p['candidate_cameras'])
        if p.get('include_quadrants'):
            static_renders.extend(r for r in all_views if r.stem.startswith('quad_'))
        if not static_renders:
            return dict(score=0.0, evidence=f"Required camera evidence absent: {p['candidate_cameras']}", scoring_mode=scoring_mode)
        for name in p.get('reference_images', []) + ([p['ref_video']] if 'ref_video' in p else []):
            if not (task_dir / name).is_file():
                raise FileNotFoundError(task_dir / name)
    evt_map = manifest.get("events") or {}
    if p.get('motion_windows'):
        frames = engine_motion.motion_frames(p, manifest)
        sf, ef = frames[0], frames[-1]
    elif p.get('shot_id') and 'default_window' in p:
        try:
            sf, ef = shot_window(p, manifest.get('shots') or {})
        except ValueError as exc:
            return {'score': 0.0, 'evidence': str(exc), 'scoring_mode': 'invalid_shot'}
        count = min(ef-sf+1, int(p.get('num_frames',8)))
        frames = [sf+round(i*(ef-sf)/max(1,count-1)) for i in range(count)]
    elif "frames" in p:
        frames = [int(x) for x in p["frames"]]
        sf, ef = min(frames), max(frames)
    elif p.get("event_id") in evt_map:
        ev = evt_map[p["event_id"]]
        sf, ef = int(ev.get("start_frame", 1)), int(ev.get("end_frame", 60))
        n_samples = int(p.get("num_frames", 8))
        frames = [int(round(sf + i * (ef - sf) / max(1, n_samples - 1))) for i in range(n_samples)]
    else:
        sf, ef = int(p.get("default_window", [1, 120])[0]), int(p.get("default_window", [1, 120])[1])
        n_samples = int(p.get("num_frames", 8))
        frames = [int(round(sf + i * (ef - sf) / max(1, n_samples - 1))) for i in range(n_samples)]

    base_content: list[dict[str, Any]] = []
    for ref_rel in p.get("reference_images", []):
        rfp = task_dir / ref_rel
        if rfp.is_file():
            im = Image.open(rfp).convert("RGB")
            im.thumbnail((1024, 1024))
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            base_content.append({"type": "text", "text": f"Reference image `{ref_rel}`:"})
            base_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})

    if "ref_video" in p:
        ref_vp = task_dir / p["ref_video"]
        if ref_vp.is_file():
            ref_frames = p.get('ref_frames', frames)
            ref_mosaic = build_timestamped_mosaic(ref_vp, ref_frames, f"Baseline Reference `{p['ref_video']}` - Frames {ref_frames[0]}..{ref_frames[-1]}")
            base_content.append({"type": "text", "text": f"Baseline scene reference `{p['ref_video']}` over frames {ref_frames}:"})
            base_content.append({"type": "image_url", "image_url": {"url": ref_mosaic}})

    video_part: list[dict[str, Any]] = []
    mosaic_part: list[dict[str, Any]] = []
    if video_path and video_path.is_file():
        pad_f = int(p.get("clip_pad_frames", 24))
        clip_url, clip_sf, clip_ef = extract_mp4_clip_data_url(video_path, sf, ef, pad_frames=pad_f)
        video_part = [
            {"type": "text", "text": f"Candidate rendered video clip (`submission/output.mp4`, Frames {clip_sf}..{clip_ef}):"},
            {"type": "image_url", "image_url": {"url": clip_url}},
        ]
        mosaic_url = build_timestamped_mosaic(video_path, frames, f"{cp_spec['id']} - Frames {frames[0]}..{frames[-1]}")
        mosaic_part = [
            {"type": "text", "text": f"Timestamped frame-index anchor strip ({frames}):"},
            {"type": "image_url", "image_url": {"url": mosaic_url}},
        ]
    elif static_renders:
        mosaic_url = build_static_views_mosaic(static_renders[:10], f"{cp_spec['id']} - 3D Multi-View Inspection Renders", preserve_aspect=p.get("calibrated_pairs", False))
        mosaic_part = [
            {"type": "text", "text": f"Candidate 3D scene multi-view renders (`submission/scene.blend`, {[r.stem for r in static_renders[:10]]}):"},
            {"type": "image_url", "image_url": {"url": mosaic_url}},
        ]

    DIMENSION_VLM_SCOPE = {
        "D1": (
            "DIMENSION D1 SCOPE LOCK (Spatial Layout & 3D White-Model Geometry ONLY): "
            "Audit ONLY 3D object completeness, spatial proportions, structural topology (e.g., hollow cavities, open rungs, handles, strike bands, architectural enclosure), "
            "and fidelity to the target white-model granularity & flat/solid shading style (`granularity_reference.png` or `baseline.mp4`). "
            "STRICT EXCLUSION: Do NOT log or deduct points in D1 for animation stiffness, foot skating, motion trajectories (those belong exclusively to D6), or camera cuts (D5). "
            "If the target white-model granularity uses block/mitten hand proxies, do NOT penalize hands for lacking five-finger curl."
        ),
        "D2": (
            "DIMENSION D2 SCOPE LOCK (Reference & Instruction Alignment ONLY): "
            "Audit ONLY spatial/pose/camera seam fidelity to the reference image/video anchor on the specified anchor frames, "
            "requested object additions/removals, and preservation of unedited background regions. "
            "STRICT EXCLUSION: Do NOT deduct points in D2 for later-phase motion stiffness (D6) or for block-figure proxy styling required by `granularity_reference.png`."
        ),
        "D3": (
            "DIMENSION D3 SCOPE LOCK (Physical Contact, Support & Non-Penetration ONLY): "
            "Audit ONLY physical contact closure (zero mid-air floating, zero mesh interpenetration, grounded support equilibrium, "
            "and hand-to-prop contact seating appropriate to the proxy's hand geometry—never require five-finger wrapping on block-hand proxies)."
        ),
        "D4": (
            "DIMENSION D4 SCOPE LOCK (Physical Causality & Multi-Entity Event Logic ONLY): "
            "Audit ONLY physical cause-and-effect chains: zero-gap collision impulse directions, momentum/spin transfer, fluid/volume conservation, "
            "fake-physics shortcuts (such as uniform flat-disc scaling instead of directional liquid spread, or non-contact rebounds), and multi-agent event ordering."
        ),
        "D5": (
            "DIMENSION D5 SCOPE LOCK (Camera Cinematography & Shot Framing ONLY): "
            "Audit ONLY shot cut boundaries, 3D camera trajectory smoothness, 180-degree spatial axis preservation across cuts, "
            "subject framing inside the frustum, and unobstructed sightlines onto key interactions. Do NOT deduct for character limb stiffness (D6)."
        ),
        "D6": (
            "DIMENSION D6 SCOPE LOCK (Motion Trajectories & Biomechanical Action Naturalness ONLY): "
            "Audit rigorously for programmatic 3D animation artifacts: robotic/linear limb or torso keyframe interpolation lacking weight transfer, anticipation, or follow-through; "
            "foot skating/sliding on planted steps; unnatural wrist/joint stiffness during tool use; and abrupt linear keyframe stops instead of smooth friction/gravity curves."
        ),
    }

    if cp_spec.get("_static"):
        DIMENSION_VLM_SCOPE = {
            "D1": "Inspect the specified structural geometry, proportions, cavities and material requirements in the named views.",
            "D2": "Inspect the specified spatial and appearance correspondence, including prescribed material and lighting cues.",
            "D3": "Inspect visible contact, support and clearances for the named objects.",
            "D4": "Inspect the specified mechanism, coupling and visible evidence of its functional state.",
            "D5": "Inspect camera registration, projection, occlusion and sightlines in the named views.",
            "D6": "Inspect only the task-specific functional evidence requested by this checkpoint.",
        }

    if scoring_mode == "binary":
        sys_prompt = (
            "You are a strict, evidence-grounded multimodal benchmark judge for SceneCompass. "
            "Watch the rendered video clip and inspect the timestamped frame-anchor strip & reference assets to verify ONLY the atomic factual checkpoint below. "
            "Return strict JSON: {\"passed\": true|false, \"checked_frames\": \"Frame X..Y\", \"evidence\": \"...\"}."
        )
        user_q = (
            f"Checkpoint ID: {cp_spec['id']} (Mode: binary atomic check)\n"
            f"Question: {p['question']}\n"
            f"Pass Criteria (ALL must hold): {p['pass_criteria']}\n"
            f"Fail Triggers: {p.get('fail_triggers', 'Missing requirement, residual artifact, or contradiction.')}"
        )
    else:
        dim_id = str(cp_spec.get("_dimension", "")).upper()
        dim_scope = DIMENSION_VLM_SCOPE.get(
            dim_id,
            "Audit strictly within the scope of the Evaluation Question below without cross-penalizing unrelated dimensions.",
        )
        anchors = p.get("anchors") or DEFAULT_ANCHORS_0_4
        anchor_lines = "\n".join(f"  Level {lvl} ({int(lvl)/4.0:.2f}): {anchors[str(lvl)]}" for lvl in (4, 3, 2, 1, 0))
        deduction_focus = p.get("deduction_focus", dim_scope)
        sys_prompt = (
            "You are an unforgiving, dimension-orthogonal studio technical auditor for SceneCompass. "
            "You MUST execute a strict TWO-STAGE protocol strictly confined to the assigned Dimension Scope:\n"
            f"  Assigned Scope: {dim_scope}\n"
            "  Stage 1 (`observed_defects`): Before scoring, inspect the video clip, timestamped frame anchors, and reference assets to list EVERY visible defect THAT BELONGS TO THIS ASSIGNED DIMENSION SCOPE with the visible frame range or static camera/view name. Accept all simplifications permitted by the task visual target.\n"
            "  Stage 2 (`level` in {0, 1, 2, 3, 4}): Assign an integer level from 0 to 4 strictly matching the anchors below.\n"
            "CALIBRATION RULE: Level 4 (1.00) is reserved EXCLUSIVELY for execution meeting the specified task target on THIS checkpoint with ZERO in-scope defects in `observed_defects`. "
            "If ANY in-scope defect is observed, `level` MUST NOT exceed 3 (and MUST be 2 or lower whenever in-scope flaws are clearly noticeable).\n"
            "Return strict JSON: {\"checked_frames\": \"Frame X..Y\", \"observed_defects\": [\"Frame ...: ...\"], \"level\": 0|1|2|3|4, \"justification\": \"...\"}."
        )
        user_q = (
            f"Checkpoint ID: {cp_spec['id']} (Dimension: {dim_id} | Mode: anchored_0_4 -> normalized 0.00 / 0.25 / 0.50 / 0.75 / 1.00)\n"
            f"Dimension Scope Lock: {dim_scope}\n"
            f"Evaluation Question: {p['question']}\n"
            f"Full-Credit Target Requirement: {p['pass_criteria']}\n"
            f"In-Scope Defect Audit Checklist: {deduction_focus}\n"
            f"Anchored 0-4 Grading Scale:\n{anchor_lines}"
        )

    target = cp_spec.get("_visual_target")
    if target:
        sys_prompt += (
            "\nTask visual target: " + target
            + "\nUse this target to interpret the checkpoint. Award full credit for a permitted "
            "simplification when the requested observable outcome is met. Deduct only for "
            "a visible failure of this checkpoint and identify its frame or camera view."
        )

    try:
        resp = client.chat.completions.create(
            model=vlm_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": base_content + video_part + mosaic_part + [{"type": "text", "text": user_q}]},
            ],
        )
    except Exception:
        resp = client.chat.completions.create(
            model=vlm_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": base_content + video_part + mosaic_part + [{"type": "text", "text": user_q}]},
            ],
        )

    parsed = json.loads(resp.choices[0].message.content)
    if scoring_mode == "binary":
        if type(parsed.get("passed")) is not bool:
            raise ValueError("Missing binary judge verdict")
        passed = parsed["passed"]
        ev = f"[Binary | {parsed.get('checked_frames', '')}] {parsed.get('evidence', '')}".strip()
        return {
            "score": 1.0 if passed else 0.0,
            "passed": passed,
            "scoring_mode": "binary",
            "evidence": ev,
        }

    raw_lvl = parsed.get("level")
    if type(raw_lvl) is not int or not 0 <= raw_lvl <= 4:
        raise ValueError("Invalid anchored judge verdict")
    defects = parsed.get("observed_defects") or []
    if isinstance(defects, str):
        defects = [defects] if defects.strip() else []
    if defects and raw_lvl == 4:
        raw_lvl = 3
    norm_score = raw_lvl / 4.0
    defect_str = "; ".join(str(d) for d in defects) if defects else "None"
    ev = (
        f"[Level {raw_lvl}/4 ({norm_score:.2f}) | {parsed.get('checked_frames', '')}] "
        f"{parsed.get('justification', '').strip()} | Observed Defects: {defect_str}"
    )
    return {
        "score": norm_score,
        "raw_level": raw_lvl,
        "observed_defects": defects,
        "passed": norm_score >= 0.5,
        "scoring_mode": "anchored_0_4",
        "evidence": ev,
    }


def aggregate_unified_scores(eval_spec: dict[str, Any], cp_outcomes: dict[str, dict[str, Any]], g0_passed: bool) -> dict[str, Any]:
    """Unified 4-stage structure-aware score aggregator shared identically across 3D_Track and 4D_Track."""
    weights: dict[str, float] = eval_spec["dimension_weights"]
    assert abs(sum(weights.values()) - 100.0) < 1e-5, f"Dimension weights must sum to 100, got {sum(weights.values())}"

    dim_records = []
    checkpoint_rows = []
    total_score = 0.0

    for dim_id, w_k in weights.items():
        if w_k <= 0:
            continue
        rubrics = [r for r in eval_spec["rubrics"] if r["dimension"] == dim_id]
        rubric_scores = []
        independent_points = 0.0
        allocated_points = 0.0
        for rub in rubrics:
            cps = rub["checkpoints"]
            crit_scores = []
            s_vals = []
            for cp in cps:
                out = cp_outcomes[cp["id"]]
                s_i = float(out["score"])
                if cp.get("critical", False):
                    crit_scores.append(s_i)
                s_vals.append(s_i)
                row = {
                    "id": cp["id"],
                    "dimension": dim_id,
                    "rubric_id": rub["id"],
                    "item": f"[{dim_id}] {cp['title']}",
                    "probe_source": cp["source"],
                    "scoring_mode": out.get("scoring_mode", "continuous_ramp"),
                    "score": round(s_i, 3),
                    "passed": s_i >= 0.5,
                    "evidence": out.get("evidence", ""),
                }
                if "raw_level" in out:
                    row["raw_level"] = out["raw_level"]
                if "observed_defects" in out:
                    row["observed_defects"] = out["observed_defects"]
                if eval_spec.get("aggregation_revision") == "independent-v1":
                    points = cp["max_points"]
                    allocated_points += points
                    independent_points += points * s_i
                    row["max_points"] = points
                    row["earned_points"] = round(points * s_i, 4)
                checkpoint_rows.append(row)

            s_bar = sum(s_vals) / max(1, len(s_vals))
            s_crit_min = min(crit_scores) if crit_scores else 1.0
            if s_crit_min <= 0.0:
                r_score = 0.0
            elif s_crit_min < 0.5:
                r_score = s_bar * (s_crit_min / 0.5)
            else:
                r_score = s_bar
            rubric_scores.append(r_score)

        d_k = (sum(rubric_scores) / max(1, len(rubric_scores))) if rubrics else 0.0
        if eval_spec.get("aggregation_revision") == "independent-v1":
            if abs(allocated_points - w_k) > 1e-6:
                raise ValueError(f"Checkpoint points for {dim_id} sum to {allocated_points}, expected {w_k}")
            d_k = independent_points / w_k
        weighted_pts = (1.0 if g0_passed else 0.0) * w_k * d_k
        total_score += weighted_pts
        dim_records.append({
            "id": dim_id,
            "name": f"{dim_id} - {DIMENSION_META[dim_id]}",
            "normalized": round(d_k, 4),
            "score": round(weighted_pts, 2),
            "max_score": w_k,
        })

    return {
        "g0_passed": g0_passed,
        "total_score": round(total_score, 2),
        "dimensions": dim_records,
        "checkpoints": checkpoint_rows,
    }


def evaluate_submission(task_dir: Path, submission_dir: Path, eval_spec_path: Path, model_label: str) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as render_dir:
        return _evaluate_submission(task_dir, submission_dir, eval_spec_path, model_label, Path(render_dir))


def _evaluate_submission(task_dir, submission_dir, eval_spec_path, model_label, render_dir):
    eval_spec = json.loads(eval_spec_path.read_text(encoding="utf-8"))
    command = revision_command(eval_spec, task_dir, submission_dir, "replay-output")
    if command:
        raise ValueError("Revision requires replay. Run:\n" + command)
    manifest_path = submission_dir / "scene_manifest.json"
    blend_path = submission_dir / "scene.blend"
    video_path = submission_dir / "output.mp4"

    # Stage 0: G0 Deliverable Validity Gate
    g0_reasons = []
    if not blend_path.is_file():
        g0_reasons.append("Missing submission/scene.blend")
    if not manifest_path.is_file():
        g0_reasons.append("Missing submission/scene_manifest.json")
    if eval_spec.get("require_video", True):
        if not video_path.is_file():
            g0_reasons.append("Missing submission/output.mp4")
        else:
            cap_chk = cv2.VideoCapture(str(video_path))
            fc = int(cap_chk.get(cv2.CAP_PROP_FRAME_COUNT))
            vw = int(cap_chk.get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = int(cap_chk.get(cv2.CAP_PROP_FRAME_HEIGHT))
            decoded = 0
            try:
                while cap_chk.read()[0]:
                    decoded += 1
            finally:
                cap_chk.release()
            if fc <= 0 or vw <= 0 or vh <= 0 or decoded < fc:
                g0_reasons.append("Unreadable or empty submission/output.mp4")

    manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest = normalize_scene_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))
        except Exception as exc:
            g0_reasons.append(f"Invalid JSON in submission/scene_manifest.json: {exc}")
    for req_key in eval_spec.get("required_manifest_top_keys", ["entities"]):
        if req_key not in manifest:
            g0_reasons.append(f"scene_manifest.json missing required top key '{req_key}'")

    blender_probes, mujoco_probes, vlm_probes, image_probes = [], [], [], []
    for rub in eval_spec["rubrics"]:
        for cp in rub["checkpoints"]:
            cp_tagged = dict(cp, _dimension=rub.get("dimension", ""), _visual_target=eval_spec.get("visual_target"), _static=not eval_spec.get("require_video", True))
            if cp["source"] == "code_blender":
                blender_probes.append(cp_tagged)
            elif cp["source"] == "code_mujoco":
                mujoco_probes.append(cp_tagged)
            elif cp["source"] == "code_image":
                image_probes.append(cp_tagged)
            elif cp["source"] == "vlm_api":
                vlm_probes.append(cp_tagged)

    static_renders: list[Path] = []
    if not eval_spec.get("require_video", True) and blend_path.is_file():
        if eval_spec.get('inspection_cameras'):
            static_renders = render_case_cameras(blend_path, eval_spec, render_dir, task_dir)
        else:
            static_renders = ensure_3d_inspection_renders(blend_path, submission_dir)

    cp_outcomes: dict[str, dict[str, Any]] = {}

    # 1) Run headless Blender deterministic geometric/physical probes
    if not g0_reasons and blend_path.is_file() and blender_probes:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg_f = td_p / "probe_cfg.json"
            out_f = td_p / "probe_out.json"
            script_f = td_p / "run_probes.py"
            cfg_f.write_text(json.dumps({"manifest": manifest, "blender_probes": blender_probes}), encoding="utf-8")
            script_f.write_text(inspect.getsource(engine_3d.stair_measure) + "\n" + BLENDER_PROBE_HARNESS, encoding="utf-8")
            proc = subprocess.run(
                ["blender", "-b", str(blend_path), "--python", str(script_f), "--", str(cfg_f), str(out_f)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0 or not out_f.is_file():
                g0_reasons.append("Blender failed to open or evaluate submission/scene.blend")
                raw_b = {}
            else:
                raw_b = json.loads(out_f.read_text(encoding="utf-8"))
        for cp in blender_probes:
            ro = raw_b.get(cp["id"], {"raw_value": 0.0, "evidence": "Not evaluated"})
            if not g0_reasons and (cp["id"] not in raw_b or (ro.get("error") and ro.get("error_type") != "ValueError")):
                raise RuntimeError(f"Blender checkpoint {cp['id']}: {ro}")
            rv = float(ro.get("raw_value", 0.0))
            norm = cp.get("norm") or {"kind": "identity"}
            if norm["kind"] == "higher_better":
                s = ramp_higher_better(rv, norm["tau_floor"], norm["tau_ceil"])
            elif norm["kind"] == "lower_better":
                s = ramp_lower_better(rv, norm["eps_tol"], norm["eps_max"])
            else:
                s = max(0.0, min(1.0, rv))
            cp_outcomes[cp["id"]] = {
                "score": s,
                "scoring_mode": "continuous_ramp",
                "evidence": ro.get("evidence", f"raw={rv:.4f}") + f" -> norm={s:.2f}",
            }
    else:
        for cp in blender_probes:
            cp_outcomes[cp["id"]] = {"score": 0.0, "scoring_mode": "skipped", "evidence": "Skipped due to G0 gate failure"}

    g0_passed = len(g0_reasons) == 0

    # 1b) Run deterministic MuJoCo 4.x physics probes when present (3D_Track)
    if not g0_passed:
        for cp in mujoco_probes:
            cp_outcomes[cp['id']] = {"score": 0.0, "scoring_mode": "skipped", "evidence": "Skipped due to G0 gate failure"}
    elif mujoco_probes:
        raw_mj = run_mujoco_probes(submission_dir, mujoco_probes)
        for cp in mujoco_probes:
            ro = raw_mj.get(cp["id"], {"raw_value": 0.0, "evidence": "Not evaluated"})
            rv = float(ro.get("raw_value", 0.0))
            norm = cp.get("norm") or {"kind": "identity"}
            if norm["kind"] == "higher_better":
                s = ramp_higher_better(rv, norm["tau_floor"], norm["tau_ceil"])
            elif norm["kind"] == "lower_better":
                s = ramp_lower_better(rv, norm["eps_tol"], norm["eps_max"])
            else:
                s = max(0.0, min(1.0, rv))
            cp_outcomes[cp["id"]] = {
                "score": s,
                "scoring_mode": "continuous_ramp",
                "evidence": ro.get("evidence", f"raw={rv:.4f}") + f" -> norm={s:.2f}",
            }

    # 2) Run deterministic visual similarity probes (RGB-SSIM / Edge-SSIM on unedited / boundary / calibrated views)
    for cp in image_probes:
        if not g0_passed:
            cp_outcomes[cp["id"]] = {"score": 0.0, "scoring_mode": "skipped", "evidence": "Skipped due to G0 gate failure"}
            continue
        p = cp.get("params") or {}
        mode = p.get("metric", "rgb_ssim")
        ref_video = task_dir / p["ref_video"] if "ref_video" in p else None
        ref_image = task_dir / p["ref_image"] if "ref_image" in p else None
        cand_image_glob = p.get("cand_render_substr")
        if p.get('candidate_camera'):
            if not ref_image or not ref_image.is_file():
                raise FileNotFoundError(ref_image)
            if not engine_3d.select_renders(static_renders, [p['candidate_camera']]):
                cp_outcomes[cp['id']] = dict(score=0.0, scoring_mode='continuous_ramp', evidence='Missing '+p['candidate_camera'])
                continue
        calibration_note = ""
        score_vals = []
        if ref_image and ref_image.is_file() and cand_image_glob and static_renders:
            im_r = cv2.imread(str(ref_image))
            matched = [r for r in static_renders if cand_image_glob.lower() in r.stem.lower()]
            if p.get('candidate_camera'):
                matched = engine_3d.select_renders(static_renders, [p['candidate_camera']])
            if p.get('calibration_file'):
                target = render_dir / engine_3d.render_name(p['candidate_camera'])
                check = json.loads(target.with_suffix('.json').read_text())
                calibration_note = f"; K max error {check['max_error_px']} px at {check['raster']}"
                if not check['valid']:
                    cp_outcomes[cp['id']] = dict(score=0.0, scoring_mode='continuous_ramp', evidence='Camera calibration mismatch' + calibration_note)
                    continue
                matched = [target]
            if matched and im_r is not None:
                im_c = cv2.imread(str(matched[0]))
                if im_c is not None:
                    mask = None
                    if "roi_xywh_norm" in p:
                        h, w = im_r.shape[:2]
                        rx, ry, rw, rh = p["roi_xywh_norm"]
                        mask = np.zeros((h, w), dtype=np.uint8)
                        mask[int(ry*h):int((ry+rh)*h), int(rx*w):int((rx+rw)*w)] = 255
                    v = compute_edge_ssim(im_r, im_c, mask=mask) if mode == "edge_ssim" else compute_rgb_ssim(im_r, im_c, mask=mask)
                    score_vals.append(v)
        elif ref_image and ref_image.is_file() and video_path.is_file():
            im_r = cv2.imread(str(ref_image))
            cap_c = cv2.VideoCapture(str(video_path))
            target_frame = int(p.get("frame", 1))
            cap_c.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 1))
            ok2, im_c = cap_c.read()
            cap_c.release()
            if im_r is not None and ok2 and im_c is not None:
                mask = None
                if "roi_xywh_norm" in p:
                    h, w = im_r.shape[:2]
                    rx, ry, rw, rh = p["roi_xywh_norm"]
                    mask = np.zeros((h, w), dtype=np.uint8)
                    mask[int(ry*h):int((ry+rh)*h), int(rx*w):int((rx+rw)*w)] = 255
                v = compute_edge_ssim(im_r, im_c, mask=mask) if mode == "edge_ssim" else compute_rgb_ssim(im_r, im_c, mask=mask)
                score_vals.append(v)
        elif ref_video and ref_video.is_file() and video_path.is_file():
            cap_r = cv2.VideoCapture(str(ref_video))
            cap_c = cv2.VideoCapture(str(video_path))
            ref_fs = p.get("frames", [1])
            cand_fs = p.get("cand_frames", ref_fs)
            for idx_f, f_num in enumerate(ref_fs):
                cf_num = cand_fs[min(idx_f, len(cand_fs) - 1)]
                cap_r.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_num - 1))
                cap_c.set(cv2.CAP_PROP_POS_FRAMES, max(0, cf_num - 1))
                ok1, im_r = cap_r.read()
                ok2, im_c = cap_c.read()
                if ok1 and ok2:
                    mask = None
                    if "roi_xywh_norm" in p:
                        h, w = im_r.shape[:2]
                        rx, ry, rw, rh = p["roi_xywh_norm"]
                        mask = np.zeros((h, w), dtype=np.uint8)
                        mask[int(ry*h):int((ry+rh)*h), int(rx*w):int((rx+rw)*w)] = 255
                    if mode == "boundary_f1":
                        v = boundary_f1(im_r, im_c)
                    else:
                        v = compute_edge_ssim(im_r, im_c, mask=mask) if mode == "edge_ssim" else compute_rgb_ssim(im_r, im_c, mask=mask)
                    score_vals.append(v)
            cap_r.release()
            cap_c.release()
        expected = len(p.get("frames", [1])) if ref_video else 1
        if not score_vals or len(score_vals) != expected:
            raise RuntimeError(f"{cp['id']}: incomplete SSIM evidence ({len(score_vals)}/{expected})")
        raw_sim = float(np.mean(score_vals))
        norm = cp.get("norm") or {"tau_floor": 0.55, "tau_ceil": 0.92}
        s = ramp_higher_better(raw_sim, norm["tau_floor"], norm["tau_ceil"])
        ev = f"{mode.upper()}={raw_sim:.4f} (floor={norm['tau_floor']}, ceil={norm['tau_ceil']} -> norm={s:.2f})" + calibration_note
        cp_outcomes[cp["id"]] = {"score": s, "scoring_mode": "continuous_ramp", "evidence": ev}

    # 3) Run Internal KLink API VLM probes (continuous MP4 video clip or 3D multi-view renders)
    if vlm_probes and g0_passed:
        client, vlm_model = load_internal_klink_client()
        def judge_one(cp):
            cache_dir = os.environ.get('SCENECOMPASS_CASE_CACHE')
            cache_file = Path(cache_dir) / (cp['id'] + '.json') if cache_dir else None
            if cache_file and cache_file.is_file():
                cp_outcomes[cp['id']] = json.loads(cache_file.read_text())
                return
            value = run_vlm_checkpoint(client, vlm_model, cp, video_path, task_dir, manifest, static_renders=static_renders)
            cp_outcomes[cp['id']] = value
            if cache_file:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                temp = cache_file.with_suffix('.pending')
                temp.write_text(json.dumps(value, ensure_ascii=False))
                temp.replace(cache_file)
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(judge_one, vlm_probes))
    else:
        for cp in vlm_probes:
            cp_outcomes[cp["id"]] = {"score": 0.0, "scoring_mode": "skipped", "evidence": "Skipped due to G0 gate failure"}

    agg = aggregate_unified_scores(eval_spec, cp_outcomes, g0_passed=g0_passed)
    if "aggregation_revision" in eval_spec:
        agg["aggregation_revision"] = eval_spec["aggregation_revision"]
    if "judge_revision" in eval_spec:
        agg["judge_revision"] = eval_spec["judge_revision"]
    agg["model_name"] = model_label
    agg["g0_reasons"] = g0_reasons
    agg["takeaway"] = (
        f"G0 Validity Gate {'PASSED' if g0_passed else 'FAILED (' + '; '.join(g0_reasons) + ')'}; "
        f"Hybrid Checklist -> Structure-Aware Rubric score = {agg['total_score']} / 100."
    )
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", type=Path, required=True)
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--eval-spec", type=Path, required=True)
    ap.add_argument("--model-label", default="Codex - gpt-6.2-sol (max)")
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    res = evaluate_submission(args.task_dir, args.submission_dir, args.eval_spec, args.model_label)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EVAL_DONE] {args.task_dir.name} -> {res['total_score']} / 100 ({args.output_json})")


if __name__ == "__main__":
    main()
