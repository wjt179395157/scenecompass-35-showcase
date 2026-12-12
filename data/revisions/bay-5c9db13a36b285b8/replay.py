"""Re-score the loading bay using a baseline report for the identical submission."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from assemble import MODULES, TASK, aggregate, public_camera_results, read, write


def blender_command(blender, submission, runner, output):
    return [blender, '--background', '--factory-startup', '--disable-autoexec',
            '--python-exit-code', '1', '--python', str(runner),
            '--', '--submission', str(submission), '--output', str(output)]


def evaluation_root(task, submission, explicit):
    task, submission = task.resolve(), submission.resolve()
    candidates = [explicit] if explicit is not None else [task/'evaluation', task.parent/'evaluation',
        submission.parent/'evaluation', submission.parent.parent/'evaluation', task]
    for path in candidates:
        if (path/'annotations').is_dir() and (path/'ground_truth').is_dir():
            return path.resolve()
    raise ValueError('Supply --evaluation pointing to the private evaluation root containing annotations/ and ground_truth.')


def check_submission(submission, baseline):
    prov = baseline['provenance']
    if prov['task_id'] != TASK or not baseline['g0_passed']:
        raise ValueError('This revision requires a valid loading-bay baseline evaluation.')
    for rel, expected in prov['submission_sha256'].items():
        target = submission / rel
        if not target.resolve().is_relative_to(submission.resolve()):
            raise ValueError(f'Invalid baseline path: {rel}')
        h = hashlib.sha256()
        with target.open('rb') as f:
            for data in iter(lambda: f.read(1<<20), b''):
                h.update(data)
        if h.hexdigest() != expected:
            raise ValueError(f'Baseline evidence is for different content: {rel}')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--submission',type=Path, required=True)
    p.add_argument('--task',type=Path, required=True)
    p.add_argument('--baseline-report',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True,help='New directory for the report and all module results')
    p.add_argument('--image-python',default=sys.executable)
    p.add_argument('--physics-python',default=sys.executable)
    p.add_argument('--blender', default='blender', help='Blender executable for mesh and camera checkpoints')
    p.add_argument('--evaluation',type=Path,help='Private camera evaluation root')
    args=p.parse_args(); root=Path(__file__).resolve().parent
    base=read(args.baseline_report);check_submission(args.submission,base)
    if args.output.exists():
        p.error('--output must name a new directory')
    try:
        evaluation = evaluation_root(args.task,args.submission,args.evaluation)
    except ValueError as exc:
        p.error(str(exc))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    spec=read(root/'spec.json')
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tempdir:
        work=Path(tempdir)/'results';work.mkdir();shutil.copy2(root/'spec.json',work/'spec.json')
        evidence={}
        for module in MODULES:
            dest=work/module;dest.mkdir()
            runner=root/module/'evaluate.py';shutil.copy2(runner,dest/'evaluate.py')
            cmd=[args.image_python if module=='image' else args.physics_python,str(runner),
                 '--submission', str(args.submission.resolve()), '--output', str((dest/'results.json').resolve())]
            if module=='image':
                cmd+=['--task',str(args.task.resolve())]
            elif module in ('mesh','camera'):
                cmd=blender_command(args.blender,args.submission.resolve(),runner,(dest/'results.json').resolve())
                if module=='camera':
                    cmd+=['--evaluation',str(evaluation)]
            subprocess.run(cmd, env=env,check=True)
            evidence[module]=read(dest/'results.json')
            if module=='camera':
                evidence[module]=public_camera_results(evidence[module])
                write(dest/'results.json', evidence[module])
        write(work/'report.json',aggregate(spec,base,evidence,work))
        work.rename(args.output)


if __name__=='__main__':
    main()
