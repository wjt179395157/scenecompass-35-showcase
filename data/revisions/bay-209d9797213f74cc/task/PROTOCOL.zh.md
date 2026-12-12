# 执行与交付协议（`3D_Track` —— 13 视角标定工业装卸湾三维几何与 MuJoCo 物理重建）

1. **授权只读输入**：
   - `CASE.json`、`PROMPT.md`、`PROTOCOL.md`、`SCENE_MANIFEST.md`、`CAMERA_FORMAT.md`、`inputs.json`。
   - `images/0001_view_01.jpg` 至 `images/0013_view_13.jpg`（`13` 张多视角工业装卸湾实拍图像）。
   - `cameras/0001_view_01.json` 至 `cameras/0013_view_13.json`（`13` 组固定 OpenCV `PINHOLE` 相机内外参标定文件）。

2. **坐标系、标定相机与多刚体水密解耦硬性约束**：
   - 全场景采用统一的右手系、`+Z` 向上、米制单位坐标系，仅通过**单一可逆全局相似变换**与源数据集坐标系对齐，并按 `CAMERA_FORMAT.md` 记录于 `submission/coordinate_transform.json`。
   - 严格锁定全部 13 台相机的内参与相对外参；在 `submission/scene.blend` 中以 `"0001_view_01"` 至 `"0013_view_13"` 精确命名全部 13 台标定相机对象。
   - 严格按 `SCENE_MANIFEST.md` 将全部 **19 个标准实体**解耦为独立网格对象：
     * `bay_floor_slab` 覆盖**横跨全部四个连通分区的连续下层现浇混凝土地坪**（主装卸区、东侧托盘仓储湾内凹地坪、南侧木料车与网笼区地坪、西向长货车通道地坪）。
     * `bay_walls_and_ceiling` 的顶板与外围封闭墙体须设置法线朝向室内并开启背面剔除（`material.use_backface_culling = True`），保证外部斜俯视诊断渲染无遮挡观察全室内分区。
     * 真实保留车底悬空净空、料斗与木箱敞口中空内腔、货架贯通格口、铁丝网笼通透结构、北侧约 `0.60–0.85 m` 抬升装卸月台台阶（净落差 `>= 0.55 m`），以及红白警示链 `red_white_chain_barrier` 底部 `>= 0.35 m` 悬空净空（该实体仅绑定横向悬空链条本体；墙面挂钩及独立落地的禁停标志立杆与橡胶底座归入 `bay_walls_and_ceiling`，并与 `low_flatbed_trailer` 严格解耦）。

3. **必需交付物（`submission/`）**：
   - `submission/scene.blend`：自包含 Blender 4.5 LTS 场景（含 PBR 材质、打包或相对路径贴图、室内顶灯真实照明、19 个独立解耦实体以及 `"0001_view_01"` .. `"0013_view_13"` 共 13 台标定相机）。
   - `submission/simulation/scene.xml`：自包含 MuJoCo XML 物理场景（所有引用网格均存放于 `submission/simulation/` 内），初始 `0.0 mm` 零穿插，包含 **`>= 10` 个拥有真实自由度的可动刚体**（`3.0 s` 被动重力沉降漂移 `< 5.0 mm`）及 **`>= 6` 个 `hinge`/`slide` 关节**（含 `flatbed_wheel_l_hinge_motor`、`flatbed_wheel_r_hinge_motor`、`wire_cage_gate_hinge_motor`、`compactor_lid_hinge_motor` 四组标准驱动器）。每组标准驱动器均须显式声明非零 `ctrlrange`（如 `ctrlrange="-0.6 0.6"` 或 `ctrlrange="-1.0 1.0"`，且 `ctrl = 0` 对应停泊静置态）并配置足够增益/力矩，配合 `low_flatbed_trailer` 可滚动或低摩擦前导向支轮，确保**单独驱动任意一个驱动器至 `ctrlrange` 端点**即可在 `600` 步内平顺扫掠目标关节 `>= 0.35 rad`（网门与顶盖 `>= 0.30 rad`）。
   - `submission/coordinate_transform.json`：符合 `CAMERA_FORMAT.md` 的全局相似变换文件。
   - `submission/scene_manifest.json`：严格符合 `SCENE_MANIFEST.md` 规范的场景清单 JSON。
   - `submission/render.py`：支持 `--mode textured` 与 `--mode clay` 的 13 视角无头可复现渲染脚本。
   - `submission/REPORT.md`：记录尺度先验依据、遮挡区保守补全及四项 MuJoCo 物理检验定量数据的技术报告。
