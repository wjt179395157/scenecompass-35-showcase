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
