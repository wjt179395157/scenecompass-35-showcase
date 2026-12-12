"""Blender helper invoked by evaluate.py. Verify the saved cameras and render from them."""
import bpy
import numpy as np
import json
import math
import sys
from pathlib import Path


def main():
    task, out, config = map(Path, sys.argv[sys.argv.index('--') + 1:])
    cfg = json.loads(config.read_text())
    sub = Path(bpy.data.filepath).parent
    transform = json.loads((sub / 'coordinate_transform.json').read_text())
    R = np.array(transform['rotation'])
    scale = float(transform['scale'])
    assert transform['direction'] == 'dataset_to_scene' and scale > 0
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-5) and abs(np.linalg.det(R)-1) < 1e-5
    scene = bpy.context.scene
    scene.frame_set(1)
    render = scene.render
    render.engine = 'CYCLES'
    scene.cycles.device = 'CPU'
    scene.cycles.samples = cfg['samples']
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.seed = cfg['seed']
    scene.cycles.use_denoising = True
    render.use_border = False
    render.use_sequencer = False
    render.film_transparent = False
    render.image_settings.file_format = 'PNG'
    render.image_settings.color_mode = 'RGB'
    render.image_settings.color_depth = '8'
    render.resolution_percentage = 100
    audit = {'blender': bpy.app.version_string, 'engine': render.engine, 'device': scene.cycles.device,
             'samples': scene.cycles.samples, 'seed': scene.cycles.seed, 'view_transform': scene.view_settings.view_transform,
             'exposure': scene.view_settings.exposure, 'look': scene.view_settings.look, 'views': {}}
    for entry in json.loads((task/'inputs.json').read_text()):
        key = entry['image_id']
        cal = json.loads((task / entry['camera']).read_text())
        cam = scene.objects[key]
        assert cam.type == 'CAMERA' and cam.data.type == 'PERSP' and not cam.hide_render
        scene.camera = cam
        src = cal['image']
        w = render.resolution_x = cfg['width']
        h = render.resolution_y = round(w * src['height_px'] / src['width_px'])
        expected_k = np.diag([w/src['width_px'], h/src['height_px'], 1]) @ cal['intrinsics']['K']
        assert cal['intrinsics']['distortion']['model'].lower() == 'none'
        dg = bpy.context.evaluated_depsgraph_get()
        evaluated = cam.evaluated_get(dg)
        p = np.asarray(evaluated.calc_matrix_camera(dg, x=w, y=h, scale_x=render.pixel_aspect_x, scale_y=render.pixel_aspect_y))
        actual_k = np.array([[w*p[0,0]/2, 0, w*(1-p[0,2])/2], [0, h*p[1,1]/2, h*(1+p[1,2])/2], [0,0,1]])
        c2w = np.array(cal['extrinsics']['camera_to_world'])
        center = scale * R @ c2w[:3,3] + transform['translation']
        rotation = R @ c2w[:3,:3] @ np.diag([1,-1,-1])
        actual = np.array(evaluated.matrix_world)
        actual_rot = np.array(evaluated.matrix_world.to_quaternion().to_matrix())
        ang = math.degrees(math.acos(np.clip((np.trace(rotation.T @ actual_rot)-1)/2,-1,1)))
        err = float(np.max(abs(actual_k-expected_k)))
        pos = float(np.linalg.norm(actual[:3,3]-center))
        audit['views'][key] = {'size':[w,h], 'actual_K':actual_k.tolist(), 'expected_K':expected_k.tolist(), 'max_K_error_px':err,'center_error_m':pos,'rotation_error_deg':ang}
        if err > cfg['max_k_error_px'] or pos > cfg['max_center_error_m'] or ang > cfg['max_rotation_error_deg']:
            raise ValueError(f'{key}: invalid calibration K={err} center={pos} rotation={ang}')
        render.filepath = str(out / (key+'.png'))
        bpy.ops.render.render(write_still=True)
    (out/'calibration.json').write_text(json.dumps(audit,indent=2))


main()
