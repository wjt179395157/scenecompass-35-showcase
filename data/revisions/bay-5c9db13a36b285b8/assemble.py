"""Apply the loading-bay rubric to independently measured component results."""
import argparse
import copy
import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

TASK = '3d_001_rec_img'
PARENT = 'final35-b62725c9bd53'
REVISION = 'bay-20261212-r5'
PARENT_MESH = 'CP_D3_multizone_10pair_bvh_non_penetration'
MODULES = ('image', 'mesh', 'physics', 'clearance', 'interaction', 'camera')

# (result key, points, public English and Chinese titles)
NEW = {
    'camera': [
        ('iou', 10, 'Thresholded bounding-box IoU in the calibrated views', '标定视角下按阈值计分的边界框交并比'),
    ],
    'mesh': [('penetration', 6, 'Mesh penetration depth across ten parked-scene pairs', '停放场景十组网格的穿透深度')],
    'image': [
        ('edge', 7.33, 'Structural edge alignment across 13 calibrated views', '13 个标定视角的结构边缘对齐'),
        ('lpips', 7.33, 'Perceptual appearance across 13 calibrated views (LPIPS)', '13 个标定视角的彩色外观相似度（LPIPS）'),
    ],
    'physics': [
        ('mobility', 3, 'Independent degrees of freedom for the specified movable objects', '指定可动物件的独立自由度'),
        ('wheel_hinges', 1, 'Additional wheel hinges and articulated joint inventory', '额外车轮铰链与全场景关节数量'),
        ('load_paths', 6, 'Measured load-bearing contacts in the parked scene', '停放状态下实际传递载荷的支撑接触'),
        ('settling', 5, 'Initial penetration and peak origin/corner drift through three seconds', '初始穿透及三秒内刚体中心与角点的最大漂移'),
    ],
    'clearance': [
        ('skips', 1, 'Collision clearance inside the open skips', '料斗开口与内腔的碰撞净空'),
        ('rack', 1, 'Collision clearance inside open rack bays', '货架空档的碰撞净空'),
        ('undercarriage', 1, 'Collision clearance under vehicle chassis', '车辆底盘下方的碰撞净空'),
    ],
    'interaction': [
        ('wheel_l', 1.25, 'Left flatbed wheel sweep through 600 steps', '平板拖车左轮前 600 步的行程与沿途碰撞'),
        ('wheel_r', 1.25, 'Right flatbed wheel sweep through 600 steps', '平板拖车右轮前 600 步的行程与沿途碰撞'),
        ('gate', 1.25, 'Wire cage gate sweep through 600 steps', '铁丝笼门前 600 步的行程与沿途碰撞'),
        ('lid', 1.25, 'Compactor lid sweep through 600 steps', '压实机盖前 600 步的行程与沿途碰撞'),
        ('perturb', 2, 'Horizontal impulse and recovery on the original support', '水平冲量作用后货物与支撑物的恢复'),
        ('drop', 3, 'Lift, release, gravity-driven recontact and final support', '货物抬起、释放、重新接触与最终承重'),
    ],
}


def parameters(module, key):
    params = {'module':module, 'check':key}
    if module == 'camera':
        params.update(evaluation_input='camera_targets.json', zero_credit_iou=0.5, full_credit_iou=0.9,
                      aggregation='linear per box, then equal means within views and across views')
    elif module == 'image':
        params.update(config_file='image/config.json', calibrated_views=13,
                      aggregation='equal views within each group, then a weighted sum over six groups')
    elif module == 'interaction' and key in {'wheel_l','wheel_r','gate','lid'}:
        params.update(steps=600, minimum_travel_rad=0.35 if key.startswith('wheel_') else 0.30,
                      observation='peak displacement from parked angle and collision checks during the sweep')
    elif key == 'settling':
        params.update(duration_s=3.0, max_drift_m=0.005, observation='peak throughout simulation')
    elif module == 'clearance':
        params.update(geometry='collision shapes in reset pose', samples='relative to canonical entity visual bounds')
    return params


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def public_camera_results(bundle):
    # Camera diagnostics may contain private box coordinates, even in free text.
    def score(value, key):
        if type(value) not in (int, float) or not 0 <= value <= 1:
            raise ValueError(f'Invalid camera score for {key}')
        return value

    views = []
    if not isinstance(bundle['views'], list) or not bundle['views']:
        raise ValueError('Expected camera views list')
    for view in bundle['views']:
        name = view['camera']
        if not isinstance(name, str) or not re.fullmatch(r'[0-9]{4}_view_[0-9]{2}', name):
            raise ValueError('Invalid camera view identifier')
        if 'iou_score_mean' in view:
            normalized = score(view['iou_score_mean'], 'normalized view IoU')
        else:
            # Earlier private measurements retain individual box IoUs.
            targets = view.get('targets')
            if not isinstance(targets, list) or not targets:
                raise ValueError('Expected per-box IoUs or a normalized view score')
            values = [min(1., max(0., (score(t['iou'], 'box IoU') - .5) / .4)) for t in targets]
            normalized = sum(values) / len(values)
        views.append(dict(camera=name, visibility_mean=score(view['visibility_mean'], 'view visibility'),
                          iou_mean=score(view['iou_mean'], 'view IoU'), iou_score_mean=normalized))
    value = sum(v['iou_score_mean'] for v in views) / len(views)
    checks = {'iou': {'normalized':value, 'evidence':f'Mean thresholded box IoU score across {len(views)} views: {value:.6f}.'}}
    return {'checks':checks, 'views':views}


def build_spec(original):
    spec = copy.deepcopy(original)
    spec['judge_revision'] = REVISION
    spec['parent_release'] = PARENT
    spec['revision_runner'] = 'replay.py'
    spec['dimension_weights'].update(D1=18, D2=22, D3=40, D5=10)
    weights = [4, 4, 4, 2, 2, 2]
    mesh_pairs = None
    retained_d3 = iter(weights)
    old_rows = []
    for rubric in spec['rubrics']:
        dim = rubric['dimension']
        kept = []
        for cp in rubric['checkpoints']:
            if dim == 'D1':
                cp['max_points'] = float(Decimal(str(cp['max_points'])) * Decimal('0.9'))
            if dim == 'D2':
                if cp['source'] != 'vlm_api':
                    continue
                cp['max_points'] = 7.34
            if dim == 'D3':
                if cp['source'] == 'code_mujoco':
                    continue
                if cp['id'] == PARENT_MESH:
                    mesh_pairs = cp['params']['pairs']
                    continue
                cp['max_points'] = next(retained_d3)
                if cp['id'] == 'CP_D3_grounded_seating_and_support_closure_vlm':
                    cp['max_points'] = 2
            if dim not in ('D4', 'D5'):
                kept.append(cp)
        if kept:
            rubric['checkpoints'] = kept
            old_rows.append(rubric)
    assert next(retained_d3, None) is None
    if mesh_pairs is None or len(mesh_pairs) != 10 or len({tuple(pair) for pair in mesh_pairs}) != 10:
        raise ValueError('Expected ten distinct parent mesh pairs')
    spec['rubrics'] = old_rows
    for module, rows in NEW.items():
        dim = {'image':'D2','mesh':'D3','physics':'D3','clearance':'D3','interaction':'D4','camera':'D5'}[module]
        cps = []
        for key, points, title, title_zh in rows:
            cps.append({'id':f'CP_{dim}_{module}_{key}', 'title':title, 'title_zh':title_zh,
                        'source':{'image':'code_image','mesh':'code_blender','camera':'code_blender'}.get(module,'code_mujoco'),
                        'probe_type': f'bay_{module}_{key}', 'critical':False, 'max_points':points,
                        'source_file':f'{module}/evaluate.py', 'params':parameters(module, key)})
            if module == 'mesh':
                cps[-1]['params'].update(pairs=mesh_pairs, frame=1, full_credit_mm=2.5, zero_credit_mm=25,
                                         interpolation='linear per pair', mean_points=4, worst_points=2,
                                         missing_required_mesh='score each affected pair zero and include it in both the ten-pair mean and minimum')
        spec['rubrics'].append({'id': f'R_{dim}_{module}', 'dimension':dim,'checkpoints':cps})
    return spec


def aggregate(spec, original, evidence, root):
    original_rows = {c['id']:c for c in original['checkpoints']}
    dimensions = []
    checkpoints = []
    total = Decimal(0)
    for dim in original['dimensions']:
        did = dim['id']
        earned = Decimal(0)
        available = Decimal(0)
        for rubric in spec['rubrics']:
            if rubric['dimension'] != did:
                continue
            for cp in rubric['checkpoints']:
                points = Decimal(str(cp['max_points']))
                if 'source_file' in cp:
                    module, key = cp['params']['module'], cp['params']['check']
                    result = evidence[module]['checks'][key]
                    norm = Decimal(str(result['normalized']))
                    row = {'id':cp['id'],'dimension':did,'rubric_id':rubric['id'],
                           'item':f"[{did}] {cp['title']}", 'item_zh':f"[{did}] {cp['title_zh']}",
                           'probe_source':cp['source'], 'scoring_mode':'independent_measurement',
                           'evidence':result['evidence'], 'details_file':f'{module}/results.json'}
                else:
                    row = copy.deepcopy(original_rows[cp['id']]); row['evidence_release'] = PARENT
                    norm = Decimal(str(row['earned_points'])) / Decimal(str(row['max_points']))
                if not 0 <= norm <= 1 or not row['evidence']:
                    raise ValueError(cp['id'])
                value = points * norm
                row.update(max_points=float(points),score=round(float(norm),6),passed=norm>=Decimal('0.5'),earned_points=round(float(value),4))
                available += points
                earned += value
                checkpoints.append(row)
        if available != Decimal(str(spec['dimension_weights'][did])):
            raise ValueError(f'{did} allocates {available} points')
        if not original['g0_passed']:
            earned = Decimal(0)
        total += earned
        dimensions.append(dict(dim,max_score=float(available),normalized=round(float(earned/available),4),score=round(float(earned),2)))
    score = round(float(total),2)
    report = dict(original, total_score=score, checkpoints=checkpoints, dimensions=dimensions,
                  takeaway=f'Validity gate {"passed" if original["g0_passed"] else "failed"}. Revised score {score:.2f} / 100.',judge_revision=REVISION)
    prov = original['provenance']
    report['provenance'] = {k:prov[k] for k in ('task_id','source_run','submission_sha256') if k in prov}
    report['provenance'].update(release=REVISION,parent_release=PARENT,spec_sha256=digest(root/'spec.json'),
        measurement_files={f'{m}/results.json':digest(root/m/'results.json') for m in MODULES},
        evaluators={f'{m}/evaluate.py':digest(root/m/'evaluate.py') for m in MODULES},
        retained_evidence='Rows with evidence_release reuse observations for this same submission and unchanged checkpoint from the parent evaluation.')
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--base-report',type=Path,required=True)
    p.add_argument('--base-spec',type=Path,required=True)
    args=p.parse_args();root=args.root
    spec=build_spec(read(args.base_spec))
    evidence={m:read(root/m/'results.json') for m in MODULES}
    for m, bundle in evidence.items():
        if {r[0] for r in NEW[m]} != set(bundle['checks']):
            raise ValueError(f'Unexpected or missing module check: {m}')
    write(root/'spec.json',spec)
    write(root/'report.json',aggregate(spec,read(args.base_report),evidence,root))


if __name__=='__main__':
    main()
