"""CPU evaluator for 3d_001_rec_img. Blender and model packages are external dependencies."""
import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'
if hasattr(os, 'sched_setaffinity'):
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])

import cv2
import lpips
import numpy as np
import torch
from skimage.metrics import structural_similarity

HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def load_image(path):
    pixels = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if pixels is None:
        raise ValueError(f'Cannot read {path}')
    return pixels


def edges(image):
    gray = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1.2)
    x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.clip(cv2.magnitude(x, y), 0, 255).astype(np.uint8)


def tensor(image):
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1


def metric_pair(a, b, model):
    return {'edge': float(structural_similarity(edges(a), edges(b), data_range=255, gaussian_weights=True,
                                               sigma=1.5, use_sample_covariance=False)),
            'lpips': model(tensor(a), tensor(b)).item()}


def evaluate(sub, task, out):
    cfg = read(HERE/'config.json')
    manifest = read(task/'inputs.json')
    keys = [f'{i:04}_view_{i:02}' for i in range(1, 14)]
    if sorted(row['image_id'] for row in manifest) != keys:
        raise ValueError('Expected exactly the thirteen calibrated views')
    audit = read(out/'calibration.json')
    refs, views = {}, {}
    for entry in manifest:
        key = entry['image_id']
        calibration_path = task / entry['camera']
        ref = task / entry['image']
        meta = read(calibration_path)['image']
        pixels = load_image(ref)
        if digest(ref) != meta['sha256'] or meta['path'] != entry['image'] or pixels.shape[:2] != (meta['height_px'],meta['width_px']):
            raise ValueError(f'{key}: reference hash, pairing or native dimensions differ')
        size = tuple(audit['views'][key]['size'])
        refs[key] = cv2.resize(pixels, size, interpolation=cv2.INTER_AREA)
        views[key] = {'camera_sha256':digest(calibration_path), 'ref_sha256':meta['sha256'],
                      'render_sha256':digest(out/(key+'.png')), 'projection':audit['views'][key]}
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    model = lpips.LPIPS(net=cfg['lpips_backbone'], version=cfg['lpips_version'], verbose=False).eval().cpu()
    wrong = {k:[] for k in keys}
    for i, key in enumerate(keys):
        for other in keys[i+1:]:
            pair = metric_pair(refs[key], refs[other], model)
            wrong[key].append(pair)
            wrong[other].append(pair)
    for key in keys:
        ref = refs[key]
        render = load_image(out/(key+'.png'))
        if render.shape != ref.shape:
            raise ValueError(f'{key}: mismatched render shape')
        ok, compressed = cv2.imencode('.jpg', ref, [cv2.IMWRITE_JPEG_QUALITY, cfg['jpeg_quality']])
        assert ok
        dx = round(ref.shape[1]*cfg['shift_fraction'])
        shifted = cv2.warpAffine(ref, np.float32([[1,0,dx],[0,1,0]]), (ref.shape[1],ref.shape[0]), borderMode=cv2.BORDER_REFLECT_101)
        full = metric_pair(ref, cv2.imdecode(compressed,cv2.IMREAD_COLOR), model)
        zero = {m:float(np.median([p[m] for p in wrong[key]])) for m in full}
        if not (full['edge'] > zero['edge'] and full['lpips'] < zero['lpips']):
            raise ValueError(f'{key}: degenerate endpoints')
        raw = metric_pair(ref, render, model)
        views[key].update(raw=raw, normalized={m:float(np.clip((raw[m]-zero[m])/(full[m]-zero[m]),0,1)) for m in full},
                          controls={'full_jpeg':full, 'zero_wrong_view_median':zero,'identity':metric_pair(ref, ref, model),
                                    'translated':metric_pair(ref, shifted, model)})
    scores, groups = {}, {}
    for group, (weight, ids) in cfg['groups'].items():
        members = [keys[i-1] for i in ids]
        for key in members:
            views[key].update(group=group, weight=weight/len(ids))
        groups[group] = {m:float(np.mean([views[k]['normalized'][m] for k in members])) for m in ('edge','lpips')}
    for m in ('edge','lpips'):
        normalized = sum(views[k]['weight']*views[k]['normalized'][m] for k in keys)
        raw = sum(views[k]['weight']*views[k]['raw'][m] for k in keys)
        scores[m] = {'normalized':normalized, 'weighted_raw':raw, 'evidence':f'Across 13 independently rendered calibrated views, the six-region weighted mean {m} was {raw:.6f}. Per-view JPEG and wrong-camera reference anchors gave a weighted normalized score of {normalized:.6f}.'}
    weights = Path(torch.hub.get_dir())/'checkpoints/squeezenet1_1-b8a52dc0.pth'
    linear = Path(lpips.__file__).parent/'weights/v0.1/squeeze.pth'
    return {'task_id':'3d_001_rec_img', 'checks':scores,'groups_normalized':groups, 'views':views,'config':cfg,
            'environment':{'python':platform.python_version(),'system':platform.system(),'architecture':platform.machine(),
                           'cpu_limit':len(os.sched_getaffinity(0)), 'torch_threads':torch.get_num_threads(),
                           'packages':{p:importlib.metadata.version(p) for p in ('lpips','torch','torchvision','scikit-image','numpy','opencv-python-headless')},
                           'render':{k:v for k,v in audit.items() if k!='views'},'backbone_sha256':digest(weights),'lpips_linear_sha256':digest(linear)},
            'provenance':{'hashes':{p.name:digest(p) for p in [sub/'scene.blend',sub/'coordinate_transform.json',task/'inputs.json',HERE/'config.json',HERE/'render_views.py',HERE/'evaluate.py']}}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ['submission','task','output']:
        parser.add_argument('--'+option, type=Path, required=True)
    args = parser.parse_args()
    sub, task, target = (p.resolve() for p in (args.submission,args.task,args.output))
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(['blender','-b','-noaudio','-t','2','-Y',str(sub/'scene.blend'),'--python-exit-code','2','-P',str(HERE/'render_views.py'),'--',str(task),temp,str(HERE/'config.json')],check=True)
        with torch.inference_mode():
            result = evaluate(sub, task, Path(temp))
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent,mode='w',delete=False) as pending:
        json.dump(result, pending, indent=2, allow_nan=False)
    os.replace(pending.name, target)


if __name__ == '__main__':
    main()
