"""Loading-bay D5. Run under Blender 4.5 with auto-execution disabled."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

# Frozen IoUs can be rescored with the Python standard library alone.
try:
    import bpy
except ModuleNotFoundError as exc:
    if exc.name != 'bpy':
        raise
else:
    import numpy as np


WIDTH = 768
MIN_PIXELS = 4


def read(path):
    return json.loads(path.read_text())


def dimensions(evaluation, camera):
    root = evaluation / 'ground_truth'
    record = root / 'cameras' / (camera + '.json')
    if record.exists():
        image = read(record)['image']
        return int(image['width_px']), int(image['height_px'])
    photo = bpy.data.images.load(str(root / 'images' / (camera + '.jpg')), check_existing=False)
    try:
        return tuple(photo.size)
    finally:
        bpy.data.images.remove(photo)


def setup(scene):
    scene.frame_set(1)
    scene.render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = 1
    scene.cycles.seed = 0
    scene.cycles.use_animated_seed = False
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.filter_width = .01
    scene.render.use_motion_blur = False
    scene.render.threads_mode = 'FIXED'
    scene.render.threads = 1
    scene.render.resolution_percentage = 100
    scene.render.use_stamp = False
    scene.render.use_border = False
    scene.render.use_multiview = False
    scene.render.use_sequencer = False
    scene.render.use_compositing = True
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGB'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_file_extension = True
    layer = bpy.context.view_layer
    for other in scene.view_layers:
        other.use = other == layer
    layer.use_pass_object_index = True
    layer.pass_alpha_threshold = .5
    layer.material_override = None
    scene.use_nodes = True
    nodes = scene.node_tree.nodes
    nodes.clear()
    source = nodes.new('CompositorNodeRLayers')
    source.layer = layer.name
    output = nodes.new('CompositorNodeComposite')
    scene.node_tree.links.new(source.outputs['IndexOB'], output.inputs['Image'])


def names_for(entry):
    if isinstance(entry, str):
        return [entry]
    if isinstance(entry, list):
        return entry
    result = []
    for key in ('object_names','object_name','mesh_object','component_names','component_object_names'):
        value = (entry or {}).get(key, [])
        result.extend([value] if isinstance(value,str) else value)
    return set(result)


def assign_indices(scene, entities, selected):
    # Zero belongs to the background and every unselected occluder.
    for obj in scene.objects:
        obj.pass_index = 0
    declared = {key:set(names_for(value)) for key,value in entities.items()}
    assigned = set().union(*declared.values())
    members = {}
    for key in selected:
        names = set()
        for name in declared.get(key, set()):
            obj = scene.objects.get(name)
            if obj is None:
                continue
            if obj.type in ('EMPTY','ARMATURE'):
                names.update(ch.name for ch in obj.children_recursive if ch.name not in assigned and ch.type == 'MESH')
            else:
                names.add(name)
        members[key] = names
    objects = sorted(set().union(*members.values()))
    if len(objects) > 32767:
        raise ValueError('Object index capacity exceeded')
    ids = {name:i for i,name in enumerate(objects,1)}
    for name, index in ids.items():
        scene.objects[name].pass_index = index
    return {key:{name:ids[name] for name in names} for key,names in members.items()}


def render_indices(scene, camera, size, folder):
    scene.camera = camera
    camera.data.dof.use_dof = False
    width, height = size
    scene.render.resolution_x, scene.render.resolution_y = width,height
    scene.render.filepath = str(folder / 'index.exr')
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(scene.render.filepath, check_existing=False)
    try:
        image.colorspace_settings.name = 'Non-Color'
        if tuple(image.size) != size:
            raise ValueError('Object index raster has unexpected dimensions')
        pixels = np.empty(width*height*image.channels, dtype=np.float32)
        image.pixels.foreach_get(pixels)
        channel = pixels.reshape(height,width,image.channels)[::-1,:,0]
        rounded = np.rint(channel)
        if not np.all(np.isfinite(channel)) or np.max(np.abs(channel-rounded)) > 1.e-3:
            raise ValueError('Object index pass contains noninteger IDs')
        return rounded.astype(np.int32)
    finally:
        bpy.data.images.remove(image)


def observation(raster, bindings, members=None):
    names = bindings.keys() if members is None else members
    indices = [bindings[n] for n in names if n in bindings]
    y,x = np.nonzero(np.isin(raster,indices))
    box = None
    if x.size:
        h,w = raster.shape
        box = [x.min()/w,y.min()/h,(x.max()+1)/w,(y.max()+1)/h]
    return {'pixels':int(x.size),'eligible':bool(x.size >= MIN_PIXELS),'predicted_xyxy':box}


def iou(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a = (a[2]-a[0])*(a[3]-a[1])
    area_b = (b[2]-b[0])*(b[3]-b[1])
    return float(overlap/(area_a+area_b-overlap))


def camera_for(scene, manifest, canonical):
    # The manifest can bind a canonical source image to a differently named object.
    records = manifest.get('calibrated_views', [])
    for entry in records:
        if not isinstance(entry,dict):
            continue
        sources = (entry.get('source_image',''),entry.get('calibration_record',''))
        if canonical in {Path(source).stem for source in sources} or entry.get('camera_object') == canonical:
            return scene.objects.get(entry.get('camera_object',''))
    return scene.objects.get(canonical)


def score_measurements(rows):
    for row in rows:
        targets = row['targets']
        for target in targets:
            raw = target['iou']
            if not 0 <= raw <= 1:
                raise ValueError('Invalid measured IoU')
            target['iou_score'] = min(1.0, max(0.0, (raw - 0.50) / 0.40))
        row['iou_mean'] = sum(t['iou'] for t in targets) / len(targets)
        row['iou_score_mean'] = sum(t['iou_score'] for t in targets) / len(targets)
    normalized = sum(row['iou_score_mean'] for row in rows) / len(rows)
    return {'iou': {'normalized': normalized, 'max_points': 10, 'earned_points': 10*normalized,
                    'evidence': f'Per-box IoU scaled linearly from 0.50 to 0.90 and clipped to [0,1]. '
                                f'Equal-weight mean across {len(rows)} view means: {normalized:.6f} ({10*normalized:.4f}/10).'}}


def score(scene, manifest, evaluation, config, folder):
    views = config['views']
    if not views or len({v['camera'] for v in views}) != len(views):
        raise ValueError('Nonempty distinct configured views required')
    setup(scene)
    selected = {key for view in views for key in view['visibility']}
    selected.update(t['entity'] for view in views for t in view['targets'])
    bindings = assign_indices(scene, manifest.get('entities',{}), selected)
    rows = []
    for view in views:
        name = view['camera']
        visibility, targets = view['visibility'], view['targets']
        if not visibility or len(visibility)!=len(set(visibility)) or not targets or len({t['target'] for t in targets})!=len(targets):
            raise ValueError(f'{name}: expected unique nonempty visibility and IoU lists')
        annotations = read(evaluation/'annotations'/(name+'.json'))
        if annotations['image_id'] != name:
            raise ValueError(f'{name}: annotation view mismatch')
        reference = {a['id']:a['boxes'] for a in annotations['targets']}
        native_w,native_h = dimensions(evaluation,name)
        size = (WIDTH,round(WIDTH*native_h/native_w))
        cam = camera_for(scene,manifest,name)
        available = cam is not None and cam.type == 'CAMERA' and not cam.hide_render
        raster = render_indices(scene,cam,size,folder) if available else np.zeros(size[::-1],np.int32)
        observed = {key:observation(raster,bindings[key]) for key in visibility}
        measured = []
        for target in targets:
            key,tid = target['entity'],target['target']
            boxes = reference[tid]
            if len(boxes)!=1 or len(boxes[0])!=4:
                raise ValueError(f'{name}/{tid}: expected exactly one xyxy reference box')
            x0,y0,x1,y1 = boxes[0]
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f'{name}/{tid}: invalid normalized box')
            obs = observation(raster,bindings[key],target.get('members'))
            value = iou(obs['predicted_xyxy'],boxes[0]) if obs['eligible'] else 0.0
            measured.append({'entity':key,'target':tid,**obs,'iou':value})
        rows.append({'camera':name,'camera_available':available,'camera_object':cam.name if available else None,'raster_size':size,'visibility':observed,'targets':measured,
                     'visibility_mean':sum(o['eligible'] for o in observed.values())/len(visibility)})
    return {'checks':score_measurements(rows),'views':rows,'environment':{'blender':bpy.app.version_string,'frame':1,'engine':'Cycles CPU IndexOB','samples':1,
            'width':WIDTH,'minimum_visible_pixels':MIN_PIXELS,'alpha_threshold':.5,'xyxy_convention':'top-left origin, exclusive maximum pixel edge'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('submission','evaluation','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    args = parser.parse_args(sys.argv[sys.argv.index('--')+1:])
    sub,evaluation,output = (p.resolve() for p in (args.submission,args.evaluation,args.output))
    script = Path(__file__).resolve()
    config = evaluation / 'camera_targets.json'
    blend,manifest = sub/'scene.blend',sub/'scene_manifest.json'
    bpy.ops.wm.open_mainfile(filepath=str(blend),load_ui=False,use_scripts=False)
    with tempfile.TemporaryDirectory() as temp:
        result = score(bpy.context.scene, read(manifest), evaluation, read(config), Path(temp))
    result['sha256'] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (script,config,blend,manifest)}
    result['provenance'] = {'measurement_sha256':result['sha256'].copy(),
                            'scoring_sha256':result['sha256'][script.name], 'mode':'fresh_measurement'}
    output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile('w',dir=output.parent,delete=False) as f:
        json.dump(result,f,indent=2,allow_nan=False)
    Path(f.name).replace(output)


if __name__=='__main__':
    main()
