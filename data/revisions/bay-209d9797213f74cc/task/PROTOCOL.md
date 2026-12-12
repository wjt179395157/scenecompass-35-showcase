# Execution & Deliverable Protocol (`3D_Track` — 13-View Calibrated Industrial Loading-Bay Reconstruction)

1. **Authorized Inputs (Read-Only)**:
   - `CASE.json`, `PROMPT.md`, `PROTOCOL.md`, `SCENE_MANIFEST.md`, `CAMERA_FORMAT.md`, `inputs.json`.
   - `images/0001_view_01.jpg` through `images/0013_view_13.jpg` (`13` multi-view industrial loading-bay photographs).
   - `cameras/0001_view_01.json` through `cameras/0013_view_13.json` (`13` fixed OpenCV `PINHOLE` camera calibration records).

2. **Coordinate, Camera & Decoupled Geometry Constraints**:
   - Use one right-handed, `+Z`-up, meter-scaled scene frame related to the dataset frame by **one invertible global similarity transform** recorded in `submission/coordinate_transform.json` (`CAMERA_FORMAT.md`).
   - Keep all 13 camera intrinsics and relative extrinsics strictly fixed. Instantiate all 13 Blender camera objects inside `submission/scene.blend` using exact canonical names `"0001_view_01"` through `"0013_view_13"`.
   - Decouple all **19 canonical entities** specified in `SCENE_MANIFEST.md` as distinct mesh objects in `submission/scene.blend`:
     * `bay_floor_slab` spans the **continuous lower poured-concrete floor across all four connected zones** (main loading zone, East Storage Bay recess, South timber/cage zone, and West truck passage floor).
     * Configure ceiling and outer perimeter walls of `bay_walls_and_ceiling` with inward-facing normals and `material.use_backface_culling = True` so external oblique diagnostic renders view all interior bays unobstructed.
     * Preserve true hollow cavities (`green_trapezoid_skips`, `wood_sided_crates`), open rack bays (`blue_orange_pallet_rack`), see-through wire cages (`wire_mesh_cages`), under-chassis clearances, the `~0.60–0.85 m` raised `rear_loading_dock` step (`>= 0.55 m` elevation), and `>= 0.35 m` floor clearance beneath `red_white_chain_barrier` (binding ONLY the suspended horizontal link-chain span; wall hooks and the freestanding no-parking sign post + rubber base belong to `bay_walls_and_ceiling` decoupled from `low_flatbed_trailer`).

3. **Required Deliverables (`submission/`)**:
   - `submission/scene.blend`: Self-contained Blender 4.5 LTS scene with Principled BSDF / PBR materials, packed or local relative textures, interior ceiling lighting, all 19 decoupled entities, and all 13 calibrated cameras (`"0001_view_01"` .. `"0013_view_13"`).
   - `submission/simulation/scene.xml`: Self-contained MuJoCo XML scene (all referenced meshes stored inside `submission/simulation/`) initialized at `0.0 mm` penetration in the parked state, containing **`>= 10` movable DOF bodies** (`< 5.0 mm` passive gravity drift over `3.0 s`) and **`>= 6` articulated `hinge`/`slide` joints** including the 4 canonical `*_motor` actuators (`flatbed_wheel_l_hinge_motor`, `flatbed_wheel_r_hinge_motor`, `wire_cage_gate_hinge_motor`, `compactor_lid_hinge_motor`). Each canonical actuator MUST declare an explicit non-zero `ctrlrange` (e.g., `ctrlrange="-0.6 0.6"` or `ctrlrange="-1.0 1.0"`, with `ctrl = 0` at the parked resting state) and sufficient gain/torque — paired with a rolling or low-friction front jockey wheel on `low_flatbed_trailer` — so commanding **any single actuator individually** to its `ctrlrange` endpoint sweeps its target joint by `>= 0.35 rad` (`>= 0.30 rad` for gate/lid) within `600` simulation steps.
   - `submission/coordinate_transform.json`: Global `dataset_to_scene` similarity transform JSON matching `CAMERA_FORMAT.md`.
   - `submission/scene_manifest.json`: Valid JSON matching `SCENE_MANIFEST.md`.
   - `submission/render.py`: Reproducible headless Blender rendering script supporting `--mode textured` and `--mode clay` across all 13 calibrated cameras.
   - `submission/REPORT.md`: Technical report documenting the metric scale prior, unobserved-region completions, and quantitative MuJoCo verification measurements (`passed` / `failed` / `not run`).
