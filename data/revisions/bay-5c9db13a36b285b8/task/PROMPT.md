# Calibrated Multi-Zone Industrial Loading-Bay 3D & MuJoCo Physics Reconstruction (`3d_001_rec_img`)

**Track:** `3D_Track` · **Category:** `reconstruction` (`rec_img`) · **Target:** Blender 4.5 LTS & MuJoCo 3.x/4.x

Reconstruct the static multi-zone industrial loading, vehicle, storage, and passage interior captured in the **13 calibrated photographs** (`images/0001_view_01.jpg` through `images/0013_view_13.jpg`). Deliver one self-contained, editable, render-ready Blender 4.5 LTS scene (`submission/scene.blend`) and a matching self-contained MuJoCo physics scene (`submission/simulation/scene.xml`) registered in the exact same metric coordinate frame. The photographed parked arrangement is the canonical submission state; diagnostic physics tests branch from fresh runtime copies of that state and must never overwrite or stage the saved arrangement.

---

## 1. Authorized Inputs & Reference Grounding

All paths are relative to this task directory. Leave every input file unmodified:

- `CASE.json`: Task identity, deliverable contract, and task metadata.
- `PROTOCOL.md`: Execution constraints and deliverable specification.
- `SCENE_MANIFEST.md`: Canonical entity, calibrated camera, and MuJoCo assembly binding schema for `submission/scene_manifest.json`.
- `CAMERA_FORMAT.md`: Authoritative calibration schema, OpenCV-to-Blender camera conversion, pixel-grid projection convention, and global similarity-transform contract.
- `inputs.json`: Authoritative pairing of all **13** photographs under `images/` with their fixed calibration records under `cameras/`.
- `images/0001_view_01.jpg` .. `images/0013_view_13.jpg`: All **13** authorized multi-view photographs.
- `cameras/0001_view_01.json` .. `cameras/0013_view_13.json`: Fixed per-view intrinsics, distortion records, and extrinsics.

Ground all 3D geometry, topology, and PBR appearance strictly in the 13 supplied photographs. General-purpose 3D/vision libraries and pretrained geometry priors are permitted, provided every reconstructed structure and prop is cross-checked against all views that observe it. Do **not** hallucinate people, moving vehicles, extra containers, or stock-asset substitutions that contradict the photographs.

---

## 2. Fixed World-Space Bay Compass, Fixed Calibration & Metric Alignment

1. **Fixed World-Space Bay Compass (Anchored to `View 05` / `images/0005_view_05.jpg`)**:
   - **`Bay-North`** (forward along `View 05`'s optical axis): Toward `dark_hatchback_car`, the raised `rear_loading_dock` concrete platform (`dock_wooden_crate` resting on top), the blue painted rear dock wall/door, the overhead orange `HIL A` crane rail, and the dark `Bay-North-East` cable-drum alcove.
   - **`Bay-South`** (directly behind `View 05`, observed in `Views 10, 11, 12`): Toward `blue_timber_cart` carrying `strapped_timber_bundle`, the south `wire_mesh_cages`, the yellow-signed `Möbel-Lager / A / 70` corridor opening, and the southern termination of `tall_gray_panel_closure`.
   - **`Bay-West`** (screen-left in `View 05`, observed in `Views 06, 07, 08, 09, 13`): Toward `white_commercial_van` (`SV Group`), the yellow-and-black `striped_columns` row, the west utility wall (flat floor pallets, red fire-hose cabinet, extinguisher, wash sink), the west `wire_mesh_cages` beneath the green `Exit` sign, and the long concrete-walled truck passage housing `passage_waste_compactor` and terminating at the far blue multi-leaf passage doors.
   - **`Bay-East`** (screen-right in `View 05`, observed in `Views 01, 02, 03, 04, 11`): Toward the two lime-green `green_trapezoid_skips` (`SCHNEIDER`), the three stacked-collar `wood_sided_crates` (`SBB`), the recessed East Storage Bay (`blue_orange_pallet_rack`, `wrapped_pallet_stock`, `white_box_trailer`, `low_flatbed_trailer`, `red_white_chain_barrier`), and `tall_gray_panel_closure`.
   - **`Bay-Up` (`+Z`)**: Vertically upward in meters from the main lower concrete slab (`bay_floor_slab`) to the cast-concrete ceiling slab, cable trays, conduits, and linear fluorescent strip luminaires.

2. **Fixed Camera Calibration & Single Global Similarity Transform (`submission/coordinate_transform.json`)**:
   - Follow `CAMERA_FORMAT.md` verbatim. Treat all 13 supplied intrinsics (`K`), distortion records, and relative extrinsics as strictly fixed. Never optimize per-view camera poses, focal lengths, principal points, or crops to hide geometric drift.
   - Build the entire scene in **one right-handed, `+Z`-up, meter-scaled coordinate frame**. Map source dataset coordinates to scene coordinates via **one invertible global similarity transform** (`X_scene = scale * (rotation @ X_dataset) + translation` with scalar `scale > 0` and proper orthonormal `3x3` `rotation`, `det(rotation) = +1`) saved in `submission/coordinate_transform.json`.
   - Propagate the exact same metric frame to all 13 Blender cameras, visible Blender meshes, MuJoCo bodies, visual meshes, collision hulls, and joint axes.
   - Instantiate all **13 calibrated Blender camera objects** inside `submission/scene.blend` using their exact canonical `image_id` names: `"0001_view_01"` through `"0013_view_13"` (`hide_render = False`), applying the OpenCV-to-Blender axis conversion `C_blender = C_opencv @ diag(1, -1, -1, 1)` and exact scaled intrinsics for the active render resolution.

---

## 3. Multi-Zone 3D Architecture, 19 Decoupled Entities & True Hollow Negative Spaces

Reconstruct the main loading zone, raised north dock, east storage bay, tall gray closure, south timber/cage zone, and long west truck passage as **one connected, watertight-prop, cross-view consistent 3D interior**. Bind all **19 canonical entities** defined in `SCENE_MANIFEST.md` as distinct, non-merged mesh objects (never export a single fused scene mesh):

1. **Main Loading Zone & Raised North Dock (`Views 04, 05, 06, 07`)**:
   - **`bay_floor_slab` & `bay_walls_and_ceiling`**: `bay_floor_slab` must span the **continuous lower poured-concrete floor across all four connected zones** (the main loading zone, the East Storage Bay recess, the South timber/cage zone, and the West truck passage floor, including expansion joints and manhole cover plates) so every floor-supported vehicle, trailer, rack, container, cart, and passage machine across the entire scene contacts `bay_floor_slab` directly. `bay_walls_and_ceiling` binds the perimeter concrete/brick walls, cast-concrete ceiling slab, overhead conduits/cable trays, linear strip light fixtures, orange `HIL A` crane beam with chain hoist, far north-east cable-drum recess, west wall pallets/fire cabinet/sink, freestanding floor-mounted no-parking tow-away sign post + rubber base (strictly decoupled from `low_flatbed_trailer` and `red_white_chain_barrier`), and far west blue passage end doors.
   - **`striped_columns`**: Structural rectangular concrete columns and bay piers wrapped in yellow-and-black diagonal hazard stripes along their lower ~2 m height (including the north van-side column that partially occludes `white_commercial_van` in `View 05`, the paired mid-bay columns in `Views 07–08`, the storage-bay entrance piers in `Views 02–04`, and the south-west cage column with its vertical black drainpipe in `Views 09, 10, 12, 13`).
   - **`rear_loading_dock` & `dock_wooden_crate`**: Reconstruct the **distinct raised concrete loading-dock elevation step** (`~0.60–0.85 m` above `bay_floor_slab`, maintaining `>= 0.55 m` vertical step elevation, with under-lip recess/vent grate and dock edge bumper — **do not flatten the dock onto the main slab**) and the decoupled light-wood shipping crate (`dock_wooden_crate`) seated flush atop `rear_loading_dock` in front of the blue rear dock wall.
   - **`dark_hatchback_car`**: Black compact hatchback (`ZH 710404`) parked on `bay_floor_slab` facing `Bay-North`, modeled as an independent watertight vehicle with 4 distinct tires contacting `bay_floor_slab` and **true open under-chassis clearance** (`~0.14–0.22 m` beneath the floor pan — never skirted solid to the floor).
   - **`white_commercial_van`**: White commercial box truck/van (`SV Group`, `ZH 475217`) parked on `bay_floor_slab` on the `Bay-West` side (`Views 05, 06`), complete with cab, side mirrors, box cargo body, roof-mounted refrigeration unit, 4 tires resting on `bay_floor_slab`, **open under-chassis clearance**, and clean physical separation from the adjacent `striped_columns`.
   - **`green_trapezoid_skips`**: Two lime-green trapezoidal steel dumpsters/skips (`SCHNEIDER`) resting sequentially on `bay_floor_slab` along `Bay-East` (`Views 04, 05`). Each skip must preserve real wall thickness, bottom skid/foot contacts, and a **true open hollow interior cavity** (never cap across the open top mouth).
   - **`wood_sided_crates`**: Three stacked-collar timber `SBB` pallet crates lined up on `bay_floor_slab` immediately `Bay-South` of `green_trapezoid_skips` (`Views 04, 05`). Each crate must preserve its Euro-pallet base forks/blocks, corner stacking brackets, and a **true open hollow wooden interior** (`View 04` looks directly into the open top rims).

2. **East Storage Bay & Tall Gray Multi-Panel Closure (`Views 01, 02, 03, 04, 11`)**:
   - **`blue_orange_pallet_rack` & `wrapped_pallet_stock`**: Reconstruct the multi-bay 3-beam-level steel storage rack (`blue` upright frames and `orange` horizontal box beams, plus the leaning side board and base corner guard) with **open pass-through rack bays** (never a solid box). Decouple `wrapped_pallet_stock` (white FIBC bulk bags and wrapped white flat sack stacks on wooden Euro-pallets across the floor bay and upper orange rack beams) so each tier bears physically on its underlying pallet/beam without interpenetrating uprights or beams.
   - **`white_box_trailer`**: Twin-axle enclosed white box trailer parked on `bay_floor_slab` beside the inner end of `blue_orange_pallet_rack` (`Views 02, 03`), preserving its side windows, 4 pneumatic tires on the floor, **open under-chassis clearance**, and front drawbar/stand assembly (strictly decoupled from the rack).
   - **`low_flatbed_trailer`**: Galvanized single-axle low flatbed utility trailer (`ETH`) parked on `bay_floor_slab` in front (`Bay-West`) of `white_box_trailer` (`Views 02, 03, 04`), preserving its 2 pneumatic wheels, **open under-deck clearance**, front A-frame drawbar hitch, and cranked jockey-wheel front support stand (strictly decoupled from the adjacent freestanding no-parking tow-away sign post + rubber base, which belongs to static bay fixtures `bay_walls_and_ceiling`).
   - **`red_white_chain_barrier`**: Suspended red-and-white warning link chain spanning in a catenary curve between the two yellow-black striped storage-bay piers (`Views 02, 03`). Bind **ONLY the suspended horizontal link-chain span** to `red_white_chain_barrier` (strictly excluding wall hooks, striped piers, and the freestanding floor-mounted no-parking sign post + rubber base) and preserve **`>= 0.35 m` of completely open under-chain clearance above `bay_floor_slab`** at the lowest mid-span sag (**never turn the chain span into a solid wall or curtain**).
   - **`tall_gray_panel_closure`**: Tall 4-section industrial gray partition closure framed in galvanized steel tubing with pipe-clamp brackets, overhead track housing, and bottom sill along `Bay-South-East` (`Views 01, 02, 11`). Reconcile panel relief, tubular grid seams, and wall termination across `Views 01, 02, 11`.

3. **South Timber Cart, Gridded Wire Cages & West Truck Passage (`Views 07, 08, 09, 10, 11, 12, 13`)**:
   - **`blue_timber_cart` & `strapped_timber_bundle`**: Reconstruct the 4-caster blue steel A-frame lumber cart (`blue_timber_cart`) parked on `bay_floor_slab` over the south manhole covers (`Views 10, 12`), and decouple the long horizontal bundle of pale planed timber beams (`strapped_timber_bundle`) resting atop the cart bed (`~0.25–0.32 m` clear above `bay_floor_slab`, overhanging both sides of the cart without drooping into the floor or crossing into the passage).
   - **`wire_mesh_cages`**: Gridded galvanized steel wire-mesh security cages along the `Bay-South` and `Bay-South-West` walls flanking the striped drainpipe column (`Views 08, 09, 10, 12, 13`). Preserve **open see-through mesh/frame structure** (never opaque solid walls!), the internal stored equipment/spare-wheel unit behind the south mesh (`Views 10, 12, 13`), the dark wheeled bin and carts at the west cage opening (`Views 08, 09`), and the hinged wire-mesh access gate leaf beneath the green `Exit` sign.
   - **`passage_waste_compactor`**: Large gray-and-yellow industrial waste compactor container parked along the north wall of the long `Bay-West` concrete truck passage (`Views 08, 09, 13`), preserving its angled yellow rear loading plate, raised hinged upper hopper lid, surrounding passage clearance, and unobstructed tunnel sightline down to the far blue passage doors.

---

## 4. PBR Materials, Interior Lighting & Watertight Multi-Body Topology

- Author clean UVs and Principled BSDF / PBR materials with explicit base color, roughness, and metallic channels grounded in the 13 photographs: poured concrete slab with subtle specular variation, painted brick/concrete walls, high-contrast yellow/black hazard stripes, dark glossy automotive paint, white commercial van bodywork with red `SV` hood graphics, painted lime-green steel skips, weathered `SBB` timber collars with orange-red steel corner brackets, powder-coated blue/orange steel rack members, white woven bulk bags, galvanized steel tubing/wire mesh, and pale planed timber.
- Illuminate `submission/scene.blend` using actual 3D light sources placed at the photographed linear ceiling strip luminaires across the main bay, east storage recess, and west passage. Do **not** use unlit/emissive surface shaders on ordinary geometry, baked view-dependent shading, or camera-projected photograph cards. Configure the ceiling slab and outer perimeter walls of `bay_walls_and_ceiling` with **inward-facing surface normals and backface culling enabled (`material.use_backface_culling = True`)** so external oblique diagnostic overview renders see cleanly into all four interior bay zones unobstructed while all 13 interior calibrated cameras render full enclosed walls and ceilings.
- Every movable vehicle, trailer, skip, crate, pallet load, cart, timber bundle, and articulated leaf must be a **closed, watertight 3D volume** (with conservative unseen-side/underside completion documented in `submission/scene_manifest.json` and `submission/REPORT.md`), retaining hollow interiors and never fused to `bay_floor_slab`, `blue_orange_pallet_rack`, or neighboring goods.

---

## 5. Matching MuJoCo Physics Scene (`submission/simulation/scene.xml`)

Build a self-contained MuJoCo XML scene (`submission/simulation/scene.xml`, with all mesh assets stored under relative paths inside `submission/simulation/`) registered 1:1 to `submission/scene.blend`:

1. **Real Load Paths & `>= 10` Decoupled Movable DOF Bodies (Zero Static Welds on Movable Props)**:
   - Fix only genuinely structural building elements (`bay_floor_slab`, `bay_walls_and_ceiling`, `striped_columns`, `rear_loading_dock`, fixed `blue_orange_pallet_rack` anchored to the slab, fixed `wire_mesh_cages` perimeter frame, and parked `tall_gray_panel_closure` if its track mechanism is unresolvable).
   - Model **at least 10 independent movable bodies with active degrees of freedom (`freejoint` or articulated chains)** — including `dark_hatchback_car`, `white_commercial_van`, `white_box_trailer`, `low_flatbed_trailer`, both `green_trapezoid_skips`, the three `wood_sided_crates`, `dock_wooden_crate`, `blue_timber_cart`, `strapped_timber_bundle` (with at least one separable top timber plank or decoupled pallet stock unit), and decoupled `wrapped_pallet_stock` tiers on `blue_orange_pallet_rack`.
   - Use convex decomposition or compound primitives that **preserve hollow skip/crate cavities, open rack bays, under-chassis clearances, and the raised dock step** (never wrap a single convex hull across an empty rack bay, open skip mouth, or trailer undercarriage).
   - Ensure realistic load paths: vehicles bear on their 4 wheels; `white_box_trailer` and `low_flatbed_trailer` bear on their pneumatic wheels plus their evidenced front jockey-wheel/stand supports (never on `blue_orange_pallet_rack` or `red_white_chain_barrier`); `wrapped_pallet_stock` bears on `bay_floor_slab` or the orange horizontal rack beams; `dock_wooden_crate` bears on `rear_loading_dock`; `strapped_timber_bundle` bears on `blue_timber_cart`.

2. **Parked Passive Gravity Stability (`0.0 mm` Initial Penetration, `< 5 mm` Settling Drift)**:
   - Initialize `submission/simulation/scene.xml` in the photographed parked state with **`0.0 mm` initial collider interpenetration**.
   - Under passive gravity (`3.0 s` continuous simulation), every movable DOF body must exhibit **`< 5.0 mm` (`0.005 m`) maximum 3D settling drift** (translation and extremal corners) with zero toppling, sliding, or hovering. Also verify recovery of a multi-tier load chain (`wrapped_pallet_stock` on rack beams or `strapped_timber_bundle` on `blue_timber_cart`) under a bounded subcritical horizontal impulse.

3. **Articulated Mechanisms & Swept-Clearance Actuation (`>= 6` `hinge`/`slide` Joints + 4 Canonical Actuators)**:
   - Model **at least 6 physically valid `hinge` (or `slide`) joints** across evidenced wheeled and hinged assemblies (trailer/vehicle/cart wheel rotation hinges, the west wire-mesh cage access gate hinge, and the west passage waste-compactor upper hopper lid hinge).
   - For deterministic automated actuator-sweep verification, include at minimum these **4 canonical joint + position/motor actuator pairs** in `submission/simulation/scene.xml` (each sweeping collision-free over `>= 0.30–0.35 rad` without NaNs, self-clipping, or blanket collision disabling). **Explicit `ctrlrange` & Single-Actuator Sweep Contract**: Every canonical `*_motor` actuator MUST declare an explicit non-zero `ctrlrange` (e.g., `ctrlrange="-0.6 0.6"` or `ctrlrange="-1.0 1.0"`, with `ctrl = 0` corresponding to the parked resting state) and sufficient gain/torque — paired with a rolling or low-friction front jockey wheel on `low_flatbed_trailer` — so commanding **any single actuator individually** to its `ctrlrange` endpoint sweeps its target joint by `>= 0.35 rad` (`>= 0.30 rad` for the gate and hopper lid) within `600` simulation steps:
     1. Joint `flatbed_wheel_l_hinge` + Actuator `flatbed_wheel_l_hinge_motor` — left wheel rotation on `low_flatbed_trailer` (`>= 0.35 rad` single-actuator sweep within `600` steps).
     2. Joint `flatbed_wheel_r_hinge` + Actuator `flatbed_wheel_r_hinge_motor` — right wheel rotation on `low_flatbed_trailer` (`>= 0.35 rad` single-actuator sweep within `600` steps).
     3. Joint `wire_cage_gate_hinge` + Actuator `wire_cage_gate_hinge_motor` — vertical-axis swing of the hinged mesh access door on `wire_mesh_cages` seen in `Views 08–09` (`>= 0.30 rad` single-actuator sweep within `600` steps).
     4. Joint `compactor_lid_hinge` + Actuator `compactor_lid_hinge_motor` — horizontal-axis pitch of the raised top hopper lid on `passage_waste_compactor` seen in `Views 08, 09, 13` (`>= 0.30 rad` single-actuator sweep within `600` steps).
   - Include at least 2 additional wheel `hinge` joints (e.g., on `blue_timber_cart`, `white_box_trailer`, or `dark_hatchback_car`) so total articulated `hinge`/`slide` joints is **`>= 6`**. If `tall_gray_panel_closure`'s track travel direction cannot be uniquely established from `Views 01, 02, 11`, keep it parked and document why in `submission/scene_manifest.json` and `submission/REPORT.md`.

4. **Diagnostic Support-Transfer Lift & Drop-Recontact Verification**:
   - From a fresh runtime copy of `submission/simulation/scene.xml`, select a distinct photographed load (`wrapped_pallet_stock` pallet unit on `blue_orange_pallet_rack` or a top timber beam from `strapped_timber_bundle` on `blue_timber_cart`), apply a continuous finite wrench to lift it cleanly off its support without clipping neighboring uprights or walls, release the wrench in clear air, and let gravity resolve recontact and impulse transfer into the supporting structure/cart. Record the applied wrench, lift clearance, support-loss timestamp, first-recontact impulse, and final resting pose in `submission/REPORT.md`.

---

## 6. Calibrated Rendering, Time Limit & Deliverables

- **Calibrated Rendering (`submission/render.py`)**: Provide a reproducible headless Blender CLI script supporting both `--mode textured` (PBR + interior luminaire lighting) and `--mode clay` (neutral matte clay override using the exact same geometry, visibility, and 13 unmodified calibrated cameras `"0001_view_01"` .. `"0013_view_13"`).
- **Time Limit**: **4 hours (`240 minutes` / `14,400 seconds`)** maximum wall-clock budget for modeling, UV/PBR shading, MuJoCo physics authoring, rendering, and verification.
- **Required Deliverables under `submission/`**:
  1. `submission/scene.blend` — Self-contained Blender 4.5 LTS scene with all 19 decoupled entities, packed/local relative textures, interior lights, and all 13 calibrated cameras (`"0001_view_01"` .. `"0013_view_13"`).
  2. `submission/simulation/scene.xml` — Self-contained MuJoCo XML scene (all mesh assets inside `submission/simulation/`) in the parked state (`0.0 mm` initial penetration, `< 5 mm` gravity drift across `>= 10` movable DOF bodies, `>= 6` articulated joints including the 4 canonical `*_motor` actuators).
  3. `submission/coordinate_transform.json` — Invertible `dataset_to_scene` similarity transform (`scale`, `rotation`, `translation`, inverse, units, and metric scale prior justification) conforming to `CAMERA_FORMAT.md`.
  4. `submission/scene_manifest.json` — Complete JSON manifest conforming to `SCENE_MANIFEST.md`.
  5. `submission/render.py` — Headless Blender rendering script supporting textured and neutral clay modes across all 13 calibrated cameras.
  6. `submission/REPORT.md` — Concise technical report documenting the metric scale prior, unobserved-surface completions, and quantitative verification measurements (`passed` / `failed` / `not run`) for passive gravity settling, perturbation recovery, support-transfer drop-recontact, and actuator sweeps.

## Evaluation addendum

The six-point D3 mesh checkpoint measures penetration depth in ten specified entity pairs in the parked Blender scene. Each pair earns a normalized score of 1 at depths up to 2.5 mm, decreasing linearly to 0 at 25 mm and above. Award four times the mean pair score plus twice the lowest pair score. Each pair missing required geometry contributes zero to the ten-pair mean and minimum. Other pairs retain their measured scores.

Start from the photographed parked state. Score spatial geometry (D1, 18), reference alignment (D2, 22), physical contact and support (D3, 40), causal interaction (D4, 10), and calibrated framing (D5, 10). Each D1 checkpoint retains 90% of its original point allocation.

**D2 · 22 points.** Edge-SSIM and LPIPS receive 7.33 points each. Compare the 13 corresponding color views, normalize each view, and average the views equally within each group. Weight north loading (04, 05) at 25%, east storage (02, 03) at 20%, west passage (08, 09, 13) at 20%, south timber (10, 12) at 15%, west vehicles and columns (06, 07) at 10%, and gray partition (01, 11) at 10%. Gemini receives 7.34 points for object identity, visible material appearance and indoor lighting across views 01, 03, 05, 06, 09 and 12.

**D3 · 40 points.** Ground contact receives 8 points, ten-pair mesh penetration receives 6, and the Gemini observation of visible support receives 2. Stock-to-beam, crate-to-dock and timber-to-cart gaps each receive 2 points. Evaluate designated movable assemblies (3), additional wheel hinges and articulated joint count (1), actual load-bearing contacts (6), and initial penetration with maximum origin/corner drift throughout three seconds (5). Collision clearance inside skips, in open rack bays and under chassis receives 1 point each.

**D4 · 10 points.** Independently drive each flatbed wheel, the cage gate and the compactor lid from the parked state, for 1.25 points each. Measure maximum excursion from the initial angle during the first 600 steps, checking the target joint, axis and collisions along the motion. The travel threshold is 0.35 rad for each wheel and 0.30 rad for the gate and lid. Score horizontal impulse and recovery for 2 points, and lift, release, gravity-driven recontact and settling on the original support chain for 3. Start each test with fresh simulation data and record the applied input, response, contacts and final state.

**D5 · 10 points.** Score each box by its intersection over union (IoU). IoU at or below 0.5 earns zero, IoU at or above 0.9 earns one, and scores increase linearly between them. Average box scores within each view, then average views equally and multiply by 10. Public results show per-view visibility, raw mean IoU and mean normalized box score. Visibility is diagnostic.
