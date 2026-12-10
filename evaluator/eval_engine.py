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
- Unified 4-Stage Score Aggregation:
    1) Every Code Probe & Internal-API VLM Probe -> normalized s_i in [0, 1] + critical flag + evidence
    2) Checklist -> Rubric:  R_r = (1 if all critical CPs > 0 else 0) * mean(s_i for i in r)
    3) Rubric -> Dimension:  D_k = mean(R_r for r in D_k)
    4) Dimension -> Total:   S_total = G0 * sum(W_k * D_k)   (where sum(W_k) == 100)
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import subprocess
import tempfile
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
    if img_a.shape[:2] != img_b.shape[:2]:
        img_b = cv2.resize(img_b, (img_a.shape[1], img_a.shape[0]), interpolation=cv2.INTER_AREA)
    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY)
    ea = cv2.Sobel(ga, cv2.CV_64F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ga, cv2.CV_64F, 0, 1, ksize=3) ** 2
    eb = cv2.Sobel(gb, cv2.CV_64F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gb, cv2.CV_64F, 0, 1, ksize=3) ** 2
    ea = np.clip(np.sqrt(ea), 0, 255).astype(np.uint8)
    eb = np.clip(np.sqrt(eb), 0, 255).astype(np.uint8)
    return _channel_ssim(ea, eb, mask=mask)


BLENDER_PROBE_HARNESS = r'''
import bpy, json, sys
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from bpy_extras.object_utils import world_to_camera_view

argv = sys.argv[sys.argv.index("--") + 1:]
cfg_path, out_path = argv[0], argv[1]
cfg = json.loads(open(cfg_path, encoding="utf-8").read())

scene = bpy.context.scene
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
        mw = eo.matrix_world
        nmat = mw.to_3x3().inverted_safe().transposed()
        local_v = []
        for v in me.vertices:
            wv = mw @ v.co
            if inset_m > 0.0:
                wn = (nmat @ v.normal).normalized()
                wv = wv - wn * inset_m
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
        return None, [], []
    return BVHTree.FromPolygons(verts, polys), verts, sample_pts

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
                _, v_verts, _ = build_world_bvh(resolve_objs(vessel_id), dg)
                _, l_verts, _ = build_world_bvh(resolve_objs(liq_id), dg)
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
            dists = []
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                bvh_a, _, pa = build_world_bvh(resolve_objs(p["entity_a"]), dg)
                bvh_b, _, pb = build_world_bvh(resolve_objs(p["entity_b"]), dg)
                if bvh_a and bvh_b:
                    dists.append(min_surface_distance(pa, bvh_b, pb, bvh_a))
            if not dists:
                val = 9.99
            elif mode == "min":
                val = float(min(dists))
            elif mode == "p90":
                val = float(sorted(dists)[int(0.9 * (len(dists) - 1))])
            else:
                val = float(sum(dists) / len(dists))
            results[pid] = {
                "raw_value": val,
                "window": [sf, ef],
                "evidence": f"{mode} surface gap({p['entity_a']}, {p['entity_b']}) over frames [{sf},{ef}] = {val*1000:.1f} mm"
            }

        elif ptype == "bvh_interpenetration":
            sf, ef = resolve_window(p)
            stride = max(1, int(p.get("stride", 3)))
            skin_m = float(p.get("contact_skin_m", 0.0025))
            ratios = []
            for f in range(sf, ef + 1, stride):
                scene.frame_set(f)
                dg = bpy.context.evaluated_depsgraph_get()
                bvh_a, va, _ = build_world_bvh(resolve_objs(p["entity_a"]), dg, inset_m=skin_m)
                bvh_b, vb, _ = build_world_bvh(resolve_objs(p["entity_b"]), dg, inset_m=skin_m)
                if bvh_a and bvh_b:
                    ov = bvh_a.overlap(bvh_b)
                    ratios.append(len(ov) / max(1, min(len(va), len(vb))))
            worst = float(max(ratios)) if ratios else 0.0
            results[pid] = {
                "raw_value": worst,
                "evidence": f"Peak normal-inset ({skin_m*1000:.1f}mm) BVH overlap ratio({p['entity_a']}, {p['entity_b']}) over [{sf},{ef}] = {worst:.4f}"
            }

        elif ptype == "camera_shot_and_frustum":
            sid = p.get("shot_id")
            sh = shot_map.get(sid) or {}
            sf = int(sh.get("start_frame", p.get("default_start", scene.frame_start)))
            ef = int(sh.get("end_frame", p.get("default_end", scene.frame_end)))
            cam_name = sh.get("camera_object")
            cam_obj = bpy.data.objects.get(cam_name) if cam_name else None
            stride = max(1, int(p.get("stride", 4)))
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
                    _, verts, _ = build_world_bvh(resolve_objs(tid), dg)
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
        results[pid] = {"raw_value": 0.0, "error": str(exc), "evidence": f"Probe error: {exc}"}

open(out_path, "w", encoding="utf-8").write(json.dumps(results, indent=2, ensure_ascii=False))
'''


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


def run_vlm_checkpoint(
    client: OpenAI,
    vlm_model: str,
    cp_spec: dict[str, Any],
    video_path: Path | None,
    task_dir: Path,
    manifest: dict[str, Any],
) -> dict[str, Any]:
    """Query internal KLink VLM API at temperature=0 using continuous MP4 video clip + timestamped frame anchors."""
    p = cp_spec.get("params") or {}
    evt_map = manifest.get("events") or {}
    if "frames" in p:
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
            ref_mosaic = build_timestamped_mosaic(ref_vp, frames, f"Baseline Reference `{p['ref_video']}` · Frames {frames[0]}..{frames[-1]}")
            base_content.append({"type": "text", "text": f"Baseline scene reference `{p['ref_video']}` over frames {frames}:"})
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
        mosaic_url = build_timestamped_mosaic(video_path, frames, f"{cp_spec['id']} · Frames {frames[0]}..{frames[-1]}")
        mosaic_part = [
            {"type": "text", "text": f"Timestamped frame-index anchor strip ({frames}):"},
            {"type": "image_url", "image_url": {"url": mosaic_url}},
        ]

    sys_prompt = (
        "You are a strict, evidence-grounded multimodal benchmark judge for SceneCompass. "
        "Watch the rendered video clip (and inspect the timestamped frame-anchor strip & reference assets) to evaluate ONLY the binary checkpoint below. "
        "Return strict JSON: {\"passed\": true|false, \"checked_frames\": \"Frame X..Y\", \"evidence\": \"...\"}."
    )
    user_q = (
        f"Checkpoint ID: {cp_spec['id']}\n"
        f"Question: {p['question']}\n"
        f"Pass Criteria (ALL must hold): {p['pass_criteria']}\n"
        f"Fail Triggers: {p.get('fail_triggers', 'Missing action, interpenetration, floating, or wrong causal order.')}"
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
                {"role": "user", "content": base_content + mosaic_part + [{"type": "text", "text": user_q}]},
            ],
        )

    parsed = json.loads(resp.choices[0].message.content)
    passed = bool(parsed.get("passed", False))
    ev = f"[{parsed.get('checked_frames', '')}] {parsed.get('evidence', '')}".strip()
    return {
        "score": 1.0 if passed else 0.0,
        "passed": passed,
        "evidence": ev,
    }


def aggregate_unified_scores(eval_spec: dict[str, Any], cp_outcomes: dict[str, dict[str, Any]], g0_passed: bool) -> dict[str, Any]:
    """Unified 4-stage score aggregator shared identically across 3D_Track and 4D_Track."""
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
        for rub in rubrics:
            cps = rub["checkpoints"]
            crit_ok = True
            s_vals = []
            for cp in cps:
                out = cp_outcomes[cp["id"]]
                s_i = float(out["score"])
                if cp.get("critical", False) and s_i <= 0.0:
                    crit_ok = False
                s_vals.append(s_i)
                checkpoint_rows.append({
                    "id": cp["id"],
                    "dimension": dim_id,
                    "rubric_id": rub["id"],
                    "item": f"[{dim_id}] {cp['title']}",
                    "probe_source": cp["source"],
                    "score": round(s_i, 3),
                    "passed": s_i >= 0.5,
                    "evidence": out.get("evidence", ""),
                })
            r_score = (sum(s_vals) / max(1, len(s_vals))) if crit_ok else 0.0
            rubric_scores.append(r_score)

        d_k = (sum(rubric_scores) / max(1, len(rubric_scores))) if rubrics else 0.0
        weighted_pts = (1.0 if g0_passed else 0.0) * w_k * d_k
        total_score += weighted_pts
        dim_records.append({
            "id": dim_id,
            "name": f"{dim_id} · {DIMENSION_META[dim_id]}",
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
    eval_spec = json.loads(eval_spec_path.read_text(encoding="utf-8"))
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
            cap_chk.release()
            if fc <= 0 or vw <= 0 or vh <= 0:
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

    blender_probes, vlm_probes, image_probes = [], [], []
    for rub in eval_spec["rubrics"]:
        for cp in rub["checkpoints"]:
            if cp["source"] == "code_blender":
                blender_probes.append(cp)
            elif cp["source"] == "code_image":
                image_probes.append(cp)
            elif cp["source"] == "vlm_api":
                vlm_probes.append(cp)

    cp_outcomes: dict[str, dict[str, Any]] = {}

    # 1) Run headless Blender deterministic geometric/physical probes
    if blend_path.is_file() and blender_probes:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            cfg_f = td_p / "probe_cfg.json"
            out_f = td_p / "probe_out.json"
            script_f = td_p / "run_probes.py"
            cfg_f.write_text(json.dumps({"manifest": manifest, "blender_probes": blender_probes}), encoding="utf-8")
            script_f.write_text(BLENDER_PROBE_HARNESS, encoding="utf-8")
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
            rv = float(ro.get("raw_value", 0.0))
            norm = cp.get("norm") or {"kind": "identity"}
            if norm["kind"] == "higher_better":
                s = ramp_higher_better(rv, norm["tau_floor"], norm["tau_ceil"])
            elif norm["kind"] == "lower_better":
                s = ramp_lower_better(rv, norm["eps_tol"], norm["eps_max"])
            else:
                s = max(0.0, min(1.0, rv))
            cp_outcomes[cp["id"]] = {"score": s, "evidence": ro.get("evidence", f"raw={rv:.4f}")}
    else:
        for cp in blender_probes:
            cp_outcomes[cp["id"]] = {"score": 0.0, "evidence": "scene.blend missing"}

    g0_passed = len(g0_reasons) == 0

    # 2) Run deterministic visual similarity probes (RGB-SSIM / Edge-SSIM on unedited / boundary frames)
    for cp in image_probes:
        p = cp.get("params") or {}
        mode = p.get("metric", "rgb_ssim")
        ref_video = task_dir / p["ref_video"] if "ref_video" in p else None
        ref_image = task_dir / p["ref_image"] if "ref_image" in p else None
        score_vals = []
        if ref_image and ref_image.is_file() and video_path.is_file():
            im_r = cv2.imread(str(ref_image))
            cap_c = cv2.VideoCapture(str(video_path))
            target_frame = int(p.get("frame", 1))
            cap_c.set(cv2.CAP_PROP_POS_FRAMES, max(0, target_frame - 1))
            ok2, im_c = cap_c.read()
            cap_c.release()
            if im_r is not None and ok2 and im_c is not None:
                v = compute_edge_ssim(im_r, im_c) if mode == "edge_ssim" else compute_rgb_ssim(im_r, im_c)
                score_vals.append(v)
        elif ref_video and ref_video.is_file() and video_path.is_file():
            cap_r = cv2.VideoCapture(str(ref_video))
            cap_c = cv2.VideoCapture(str(video_path))
            for f_num in p.get("frames", [1]):
                cap_r.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_num - 1))
                cap_c.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_num - 1))
                ok1, im_r = cap_r.read()
                ok2, im_c = cap_c.read()
                if ok1 and ok2:
                    mask = None
                    if "roi_xywh_norm" in p:
                        h, w = im_r.shape[:2]
                        rx, ry, rw, rh = p["roi_xywh_norm"]
                        mask = np.zeros((h, w), dtype=np.uint8)
                        mask[int(ry*h):int((ry+rh)*h), int(rx*w):int((rx+rw)*w)] = 255
                    v = compute_edge_ssim(im_r, im_c, mask=mask) if mode == "edge_ssim" else compute_rgb_ssim(im_r, im_c, mask=mask)
                    score_vals.append(v)
            cap_r.release()
            cap_c.release()
        raw_sim = float(np.mean(score_vals)) if score_vals else 0.0
        norm = cp.get("norm") or {"tau_floor": 0.55, "tau_ceil": 0.92}
        s = ramp_higher_better(raw_sim, norm["tau_floor"], norm["tau_ceil"])
        ev = f"{mode.upper()}={raw_sim:.4f} (floor={norm['tau_floor']}, ceil={norm['tau_ceil']} -> norm={s:.2f})"
        cp_outcomes[cp["id"]] = {"score": s, "evidence": ev}

    # 3) Run Internal KLink API VLM probes (continuous MP4 video clip + timestamped frame anchors)
    if vlm_probes and g0_passed:
        client, vlm_model = load_internal_klink_client()
        for cp in vlm_probes:
            cp_outcomes[cp["id"]] = run_vlm_checkpoint(client, vlm_model, cp, video_path, task_dir, manifest)
    else:
        for cp in vlm_probes:
            cp_outcomes[cp["id"]] = {"score": 0.0, "evidence": "Skipped due to G0 gate failure"}

    agg = aggregate_unified_scores(eval_spec, cp_outcomes, g0_passed=g0_passed)
    agg["model_name"] = model_label
    agg["g0_reasons"] = g0_reasons
    agg["takeaway"] = (
        f"G0 Validity Gate {'PASSED' if g0_passed else 'FAILED (' + '; '.join(g0_reasons) + ')'}; "
        f"unified Checklist -> Rubric score = {agg['total_score']} / 100."
    )
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir", type=Path, required=True)
    ap.add_argument("--submission-dir", type=Path, required=True)
    ap.add_argument("--eval-spec", type=Path, required=True)
    ap.add_argument("--model-label", default="Codex · gpt-6.2-sol (max)")
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args()

    res = evaluate_submission(args.task_dir, args.submission_dir, args.eval_spec, args.model_label)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[EVAL_DONE] {args.task_dir.name} -> {res['total_score']} / 100 ({args.output_json})")


if __name__ == "__main__":
    main()
