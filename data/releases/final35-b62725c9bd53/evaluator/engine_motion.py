"""Runtime evidence helpers for the motion patch. Only the probe uses Blender."""


def motion_frames(params, manifest):
    frames = set()
    first, last = params['default_window']
    for token in params['motion_windows']:
        section = 'events' if token.startswith('@') else 'shots'
        interval = manifest.get(section, {}).get(token[1:], {})
        lo, hi = interval.get('start_frame', 0), interval.get('end_frame', 0)
        if not first <= lo <= hi <= last:
            # Retain visual evidence when the submitter omits a usable locator.
            lo, hi = first, last
        # Capture anticipation and release around short contact windows.
        start, end = max(first, lo - 8), min(last, hi + 8)
        frames.update(round(start + i * (end - start) / 15) for i in range(16))
        frames.update([lo, hi])
        contact = interval.get('contact_frame', 0)
        if lo <= contact <= hi:
            frames.update(range(max(first, contact - 1), min(last, contact + 1) + 1))
    return sorted(frames)


def grade_track(track, target, max_step_m, start):
    import math

    if len(track) < 2 or any(p is None or not all(map(math.isfinite, p)) for p in track):
        return 0.0, 'incomplete world coordinates'
    steps = [math.dist(a, b) for a, b in zip(track, track[1:])]
    path, net, largest = sum(steps), math.dist(track[0], track[-1]), max(steps)
    frame = start + steps.index(largest)
    evidence = f'path={path:.3f}m net={net:.3f}m max_step={largest:.3f}m @{frame}->{frame+1}'
    if largest > max_step_m:
        return 0.0, evidence + ' discontinuity'
    fractions = [min(1.0, path / target['min_travel_m'])]
    if target['min_net_displacement_m'] > 0:
        fractions.append(min(1.0, net / target['min_net_displacement_m']))
    return sum(fractions) / len(fractions), evidence


def rehearsal_travel(scene, resolve_objs, params):
    import bpy
    from mathutils import Vector

    start, end = params['frame_range']
    targets = params['targets']
    tracks = {t['entity_id']: [] for t in targets}
    meshes = {eid: [o for o in resolve_objs(eid) if o.type == 'MESH'] for eid in tracks}
    for frame in range(start, end + 1):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        for eid, objects in meshes.items():
            centers = []
            for obj in objects:
                eo = obj.evaluated_get(dg)
                if eo.hide_render or not eo.data.vertices:
                    continue
                centers.append(eo.matrix_world @ (sum((Vector(c) for c in eo.bound_box), Vector()) / 8))
            tracks[eid].append(tuple(sum(centers, Vector()) / len(centers)) if centers else None)
    results = [grade_track(tracks[t['entity_id']], t, params['max_step_m'], start) for t in targets]
    return {'raw_value': sum(s for s, _ in results) / len(targets),
            'evidence': ' | '.join(f"{t['entity_id']} {note} score={score:.3f}"
                                 for t, (score, note) in zip(targets, results))}
