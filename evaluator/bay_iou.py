"""Run with python3 bay_iou.py annotations [predictions]. Without predictions, run controls only.

Predictions mirror the 13 annotation filenames, with a targets array of
{id, status: found, box: [x1,y1,x2,y2]} in normalized coordinates, or
{id, status: absent} for confirmed absence. A missing camera must be explicitly
marked with {camera_missing: true, targets: []}. Unresolved cases block scoring.
"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean


COUNTS = (4, 37, 62, 85, 58, 47, 31, 33, 35, 30, 17, 32, 47)


def checked(box):
    if not isinstance(box, list) or len(box) != 4 or not all(
        type(x) in (float, int) and math.isfinite(x) for x in box
    ):
        raise ValueError('Expected four finite coordinates')
    if not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
        raise ValueError('Invalid normalized xyxy')
    return box


def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    return overlap / (area(a) + area(b) - overlap)


def score_view(truth, prediction):
    if prediction == {'camera_missing': True, 'targets': []}:
        return [0.0] * len(truth)
    rows = prediction['targets']
    by_id = {row['id']: row for row in rows}
    if prediction.get('camera_missing') or len(rows) != len(truth) or by_id.keys() != truth.keys():
        raise ValueError('Invalid camera state or incomplete, duplicate or unknown target IDs')
    scores = []
    for key, ref in truth.items():
        row = by_id[key]
        if row['status'] == 'absent' and row.get('box') is None:
            scores.append(0.0)
        elif row['status'] == 'found':
            overlap = iou(ref, checked(row['box']))
            scores.append(max(0.0, min(1.0, (overlap - 0.5) / 0.4)))
        else:
            raise ValueError(f'Unresolved or inconsistent prediction for {key}')
    return scores


def aggregate(views):
    if tuple(map(len, views)) != COUNTS:
        raise ValueError('Invalid view coverage')
    return dict(view_equal=10 * mean(map(mean, views)),
                box_equal=10 * mean(s for view in views for s in view),
                view_means=list(map(mean, views)), counts=COUNTS)


def run(annotations, predictions):
    views = []
    for i, count in enumerate(COUNTS, 1):
        name = f'{i:04}_view_{i:02}.json'
        rows = json.loads((annotations / name).read_text())['targets']
        truth = {}
        for row in rows:
            box, = row['boxes']
            truth[row['id']] = checked(box)
        if len(truth) != count or len(rows) != count:
            raise ValueError(f'{name}: unexpected reference count')
        if predictions:
            prediction = json.loads((predictions / name).read_text())
        else:
            prediction = {'targets': [dict(id=k, status='found', box=b) for k, b in truth.items()]}
        views.append(score_view(truth, prediction))
    if predictions:
        return aggregate(views)
    controls = {'identity': aggregate(views)}
    for index in (0, 3):
        copy = views.copy()
        copy[index] = [0.0] * COUNTS[index]
        controls[f'missing_view_{index+1}'] = aggregate(copy)
    return {'control_only': True, 'simulations': controls}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('annotations', type=Path)
    parser.add_argument('predictions', type=Path, nargs='?')
    args = parser.parse_args()
    print(json.dumps(run(args.annotations, args.predictions)))
