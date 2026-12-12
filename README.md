# SceneCompass · 35 Exemplar Cases Renovation Hub

Interactive GitHub Pages portal for reviewing the **SceneCompass 35-Case Task Renovation Standard (`v1.0`)**, the **`3 × 3` Untextured White-Model Granularity × Color Calibration Matrix (`Pr0`–`Pr2` × `C1`–`C3`)**, and per-case **Original `v1` vs. Renovated `v3`** side-by-side prompt/input inspections.

## One-Command Per-Case Incremental Sync

Every time a single exemplar case finishes renovation and spatial verification, sync it directly to GitHub Pages:

```bash
python3 scripts/sync_case.py \
  --task-id <task_id> \
  --v1-dir /path/to/v1/<task_id> \
  --v3-dir /path/to/v3/<task_id> \
  --meta-json /path/to/<task_id>_meta.json \
  --push
```

Or rebuild the static data bundle locally without pushing:

```bash
python3 scripts/sync_case.py --rebuild-bundle
```


## 装卸湾修订评测

十组网格穿透由 Blender 后台运行 `mesh/evaluate.py`，脚本从提交目录打开 `scene.blend` 并读取 manifest。重放命令支持 `--blender /path/to/blender`，默认使用 `PATH` 中的 `blender`。逐组结果保存在重放输出目录的 `mesh/results.json`。

从站点根目录使用原有 CLI，传入本次任务和提交目录。

```sh
python3 evaluator/eval_engine.py --task-dir "$TASK_DIR" --submission-dir "$SUBMISSION_DIR" --eval-spec data/eval_specs/3d_001_rec_img.eval_spec.json --output-json report.json
```

遇到 `revision_runner` 时，CLI 以非零状态退出并打印可直接执行的重放命令。运行该命令后，读取新目录 `report.json.replay/report.json`；同目录包含各模块结果。输出目录必须尚未存在。命令使用与修订包配对的冻结报告，重放脚本逐项校验提交哈希。可向重放命令追加 `--image-python` 和 `--physics-python` 指定各模块的解释器。

r5 的 D5 按逐框 IoU 计 10 分：0.5 及以下得 0，0.9 及以上得 1，中间线性换算。先在视角内平均，再对视角等权平均。默认查找任务目录内或旁边的 `evaluation/`，以及提交目录旁或其上一级的 `evaluation/`。其他布局可在重放命令末尾追加 `--evaluation "$PRIVATE_EVALUATION_DIR"`。该路径指向含 `annotations/` 和 `ground_truth` 数据的私有评测根目录。相机评测器从 `--evaluation` 指定目录下的 `camera_targets.json` 读取私有配置。公开的相机结果列出各视角的平均可见性、原始平均 IoU 和归一化逐框得分均值。报告中 D3 和 D5 的 `max_score` 分别为 40 和 10，归一化分数等于本维度实得分除以对应满分。
