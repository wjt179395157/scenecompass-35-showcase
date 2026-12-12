# 13 视角标定工业装卸湾多分区三维几何与 MuJoCo 物理场景重建（`3d_001_rec_img`）

**赛道：** `3D_Track` · **任务大类：** `reconstruction`（`rec_img` · 多视角标定图像三维重建） · **目标引擎：** Blender 4.5 LTS 与 MuJoCo 3.x/4.x

请依据提供的 **13 张固定标定工业室内多视角实拍照片**（`images/0001_view_01.jpg` 至 `images/0013_view_13.jpg`），完整重建该多分区工业装卸湾、载具停泊区、东侧托盘仓储湾、南侧木料手推车与铁丝网笼区、以及西侧长货运通道的三维几何、PBR 材质光照与等比例 MuJoCo 物理仿真场景。需交付一个自包含、可编辑、可直接渲染的 Blender 4.5 LTS 场景（`submission/scene.blend`）以及处于同一米制坐标系下的自包含 MuJoCo 物理场景（`submission/simulation/scene.xml`）。照片中的静置停泊状态即为最终提交态；所有诊断性物理测试均须从该停泊态的运行时独立副本分支执行，严禁篡改或覆盖提交态几何排布。

---

## 1. 授权输入与参考真值边界

所有路径均相对于当前任务根目录；严禁修改任何输入文件：

- `CASE.json`：任务标识、交付契约与任务元数据。
- `PROTOCOL.md`：执行约束与六项交付物规范。
- `SCENE_MANIFEST.md`：`submission/scene_manifest.json` 的标准实体、标定相机与 MuJoCo 机构绑定规范。
- `CAMERA_FORMAT.md`：权威相机标定字段定义、OpenCV 至 Blender 坐标系转换、整数像素网格投影约定以及全局相似变换（`dataset_to_scene`）规范。
- `inputs.json`：将 `images/` 下全部 **13** 张照片与 `cameras/` 下对应标定文件逐一配对的权威索引。
- `images/0001_view_01.jpg` .. `images/0013_view_13.jpg`：全部 **13** 张授权多视角实拍照片。
- `cameras/0001_view_01.json` .. `cameras/0013_view_13.json`：固定的逐视角内参矩阵、畸变记录与外参矩阵。

所有三维几何、拓扑开孔与 PBR 外观必须严格锚定于 13 张实拍图像并在跨视角间交叉校验。允许使用通用三维视觉库与预训练几何先验，但严禁凭空捏造照片中不存在的人物、移动车辆、多余容器，或用与实拍结构不符的通用成品素材进行替换。

---

## 2. 固定世界空间装卸湾罗盘、标定相机锁死与统一米制坐标系

1. **固定世界空间装卸湾四向罗盘（锚定于 `View 05` / `images/0005_view_05.jpg`）**：
   - **`Bay-North`（北向 · `View 05` 正前方光轴方向）**：朝向停在主地坪上的深色两厢轿车 `dark_hatchback_car`、明显抬升的后部混凝土装卸月台台阶 `rear_loading_dock`（其上方放置浅色大木箱 `dock_wooden_crate`）、蓝色月台后墙与门洞、上方橙色 `HIL A` 行车轨道梁，以及北偏东暗色线缆卷筒凹龛。
   - **`Bay-South`（南向 · `View 05` 正后方，见于 `Views 10, 11, 12`）**：朝向承载长捆刨光木料 `strapped_timber_bundle` 的蓝色四轮钢制木料推车 `blue_timber_cart`、南墙铁丝网安防围笼 `wire_mesh_cages`、黄色标识 `Möbel-Lager / A / 70` 走廊开口，以及高大灰色多扇隔断门 `tall_gray_panel_closure` 的南端收口。
   - **`Bay-West`（西向 · `View 05` 画面左侧，见于 `Views 06, 07, 08, 09, 13`）**：朝向白色厢式商用货车 `white_commercial_van`（`SV Group`）、黄黑斜纹警示方柱列 `striped_columns`、西侧设备墙（地面平铺木托盘、红色消防栓箱、灭火器与洗手池）、绿色 `Exit` 标志下方的西侧铁丝网围笼开口，以及延伸至远端蓝色多扇大门、内设黄灰配色垃圾压缩箱 `passage_waste_compactor` 的西向长混凝土货车通道。
   - **`Bay-East`（东向 · `View 05` 画面右侧，见于 `Views 01, 02, 03, 04, 11`）**：朝向两只黄绿色梯形钢制废料斗 `green_trapezoid_skips`（`SCHNEIDER`）、三只带金属护角的木围板托盘箱 `wood_sided_crates`（`SBB`）、东侧内凹托盘仓储湾（`blue_orange_pallet_rack`、`wrapped_pallet_stock`、`white_box_trailer`、`low_flatbed_trailer`、`red_white_chain_barrier`）以及高大灰色多扇隔断门 `tall_gray_panel_closure`。
   - **`Bay-Up`（`+Z` 竖直向上）**：以米（`m`）为单位，从主混凝土下层地坪 `bay_floor_slab` 竖直向上指向现浇混凝土地下室顶板、桥架管线与条形荧光灯带。

2. **固定标定相机与单一全局相似变换（`submission/coordinate_transform.json`）**：
   - 严格遵循 `CAMERA_FORMAT.md`。将全部 13 组相机内参（`K`）、畸变参数与相对外参视为严格固定常量；严禁逐视角微调相机位姿、焦距、主点或裁切画幅来掩盖三维几何误差。
   - 在**统一的右手系、`+Z` 向上、米制单位坐标系**下构建全场景。仅允许通过**唯一一个可逆全局相似变换**（`X_scene = scale * (rotation @ X_dataset) + translation`，其中标量 `scale > 0`，`rotation` 为 `det = +1` 的正交旋转矩阵）将数据集坐标对齐至场景坐标，并精确记录于 `submission/coordinate_transform.json`。
   - 将该米制坐标系严格同步至全部 13 台 Blender 相机、可见网格、MuJoCo 刚体、视觉网格、碰撞体与关节轴线。
   - 在 `submission/scene.blend` 中使用 `inputs.json` 的精确 `image_id` 名称（`"0001_view_01"` 至 `"0013_view_13"`，且 `hide_render = False`）实例化全部 **13 台标定相机**，正确应用 OpenCV 至 Blender 相机轴转换 `C_blender = C_opencv @ diag(1, -1, -1, 1)` 与分辨率缩放内参。

---

## 3. 多分区建筑连通性、19 个水密解耦实体与真实中空负空间

将主装卸区、北侧抬升月台、东侧仓储湾、高大灰色隔断门、南侧木料车与网笼区、以及西侧长通道重建为**连通一致的多分区三维空间**。必须按 `SCENE_MANIFEST.md` 将全部 **19 个标准实体**建模为彼此独立解耦的网格对象（严禁导出成整块粘连的单网格点云或高斯融合壳体）：

1. **主装卸停泊区与北侧抬升装卸月台（`Views 04, 05, 06, 07`）**：
   - **`bay_floor_slab` 与 `bay_walls_and_ceiling`**：`bay_floor_slab` 必须覆盖**横跨全部四个连通分区的连续下层现浇混凝土地坪**（主装卸停泊区、东侧托盘仓储湾内凹地坪、南侧木料车与网笼区地坪、以及西向长货车通道地坪，含分仓缝与金属窨井盖板），确保全场景四分区内所有接地载具、挂车、货架、容器、推车与压缩箱均直接与 `bay_floor_slab` 建立接触。`bay_walls_and_ceiling` 包含外围混凝土与砖混墙体、现浇混凝土顶板、顶部管线桥架、条形灯具外壳、橙色 `HIL A` 悬吊行车梁与葫芦、东北角线缆卷筒深凹区、西墙地面木托盘/消防箱/洗手池、仓储湾口独立落地的红蓝禁停拖车标志立杆与配重橡胶底座（严格与 `low_flatbed_trailer` 及 `red_white_chain_barrier` 解耦），以及西侧长通道尽头的蓝色多扇大门。
   - **`striped_columns`**：下部约 2 m 高度涂刷黄黑斜纹警示漆的矩形混凝土结构柱与门垛（含 `View 05` 中局部遮挡白色厢式货车的北柱、`Views 07–08` 中的双拼中柱、`Views 02–04` 仓储湾入口两侧警示门垛、以及 `Views 09, 10, 12, 13` 中附带黑色竖向排水立管的西南网笼立柱）。
   - **`rear_loading_dock` 与 `dock_wooden_crate`**：真实重建**具有显著高度落差的北侧抬升混凝土装卸月台台阶**（高出主地坪 `bay_floor_slab` 约 `0.60–0.85 m`，垂直台阶净落差 `>= 0.55 m`，含台口防撞边条与下部通风百叶凹槽——**严禁为简化对齐而将装卸月台拍平到主地坪高度**），并在月台台面上独立解耦放置浅色大型木质包装箱 `dock_wooden_crate`。
   - **`dark_hatchback_car`**：停泊在 `bay_floor_slab` 上朝向 `Bay-North` 的黑色两厢轿车（车牌 `ZH 710404`），须建模为水密闭合车身与 4 只接触地坪的车轮，保留**真实的车底悬空离地净空**（底盘距地约 `0.14–0.22 m`，严禁将车身底部封死贴地）。
   - **`white_commercial_van`**：停泊在 `Bay-West` 侧 `bay_floor_slab` 上的白色厢式冷藏货车（`SV Group`，车牌 `ZH 475217`，见于 `Views 05, 06`），完整包含驾驶室、后视镜、方厢货箱、车顶制冷机组、4 只接地轮胎与**真实车底悬空净空**，并与紧邻的黄黑方柱 `striped_columns` 保持真实三维间隙而不穿插粘连。
   - **`green_trapezoid_skips`**：沿 `Bay-East` 侧前后依次停放在 `bay_floor_slab` 上的两只黄绿色梯形钢制废料斗（`SCHNEIDER`，见于 `Views 04, 05`）。每只料斗均须具备真实壁厚、底部支脚接触面以及**顶部敞口的真实中空内腔**（严禁将料斗顶口封成实心平面块）。
   - **`wood_sided_crates`**：紧接在绿色废料斗南侧依次排开的 3 只 `SBB` 木围板叠装托盘箱（`Views 04, 05`）。每只木箱均须保留底部欧标木托盘叉孔支块、橙红色金属护角，以及**敞口可见的真实中空木箱内腔**（`View 04` 可直接俯视其内部空腔）。

2. **东侧托盘仓储湾与高大灰色多扇隔断门（`Views 01, 02, 03, 04, 11`）**：
   - **`blue_orange_pallet_rack` 与 `wrapped_pallet_stock`**：重建多跨三层横梁钢制重型托盘货架（蓝色立柱片与橙色横梁，含外侧斜靠薄板与柱脚护角），**货架各层格口必须保持前后左右贯通镂空**（严禁建作实心方盒）。将货架地坪层与三层橙色横梁上的白色吨袋（FIBC）及塑封扁袋托盘货物解耦为 `wrapped_pallet_stock`，使各层木托盘与袋装货物真实承托于地坪或橙色横梁之上且不穿插。
   - **`white_box_trailer`**：停放在货架内侧旁 `bay_floor_slab` 上的双轴白色封闭厢式挂车（`Views 02, 03`），保留侧窗轮廓、4 只接地轮胎、**车底悬空净空**以及前部三角牵引架与支腿（严禁将挂车粘连或搭靠在货架上充当支撑）。
   - **`low_flatbed_trailer`**：停放在白色厢式挂车前方（偏西侧）的单轴镀锌钢低平板挂车（车架印有 `ETH`，见于 `Views 02, 03, 04`），保留两侧充气轮胎、**车架下方悬空净空**、前部 A 字牵引杆耦合头与摇把导向支轮（与旁边归入静态设施 `bay_walls_and_ceiling` 的独立落地红蓝禁停拖车标志立杆及橡胶底座严格水密解耦）。
   - **`red_white_chain_barrier`**：横跨东侧仓储湾入口两侧黄黑警示门垛之间的红白相间悬垂塑料警示链（`Views 02, 03`）。该实体**仅绑定横向悬空垂挂的链条本体**（严格排除墙面挂钩、两侧黄黑门垛以及独立落地的红蓝禁停标志立杆与橡胶底座），必须呈自然悬链线垂挂，且**链条跨中最低垂点下方至 `bay_floor_slab` 必须保留 `>= 0.35 m` 的完全贯通悬空净空**（**严禁将警示链建成落地实心矮墙或幕布**）。
   - **`tall_gray_panel_closure`**：位于 `Bay-South-East` 墙面的高大四扇镀锌圆管框架灰色复合板工业隔断门（`Views 01, 02, 11`），综合多视角还原其上下两层面板分格、圆管卡箍接缝、顶部轨道罩壳与底部门槛收口。

3. **南侧木料手推车、镂空铁丝网围笼与西向长通道（`Views 07, 08, 09, 10, 11, 12, 13`）**：
   - **`blue_timber_cart` 与 `strapped_timber_bundle`**：重建停放在南墙前金属井盖上方的四脚轮蓝色钢制 A 字立架木料车 `blue_timber_cart`（`Views 10, 12`），并将上方捆扎的长条浅色刨光木方束独立解耦为 `strapped_timber_bundle`（真实承托在蓝色推车横梁上，离地悬空约 `0.25–0.32 m`，两端自然悬挑且不下垂穿地或侵入西侧走廊）。
   - **`wire_mesh_cages`**：沿南墙与西南转角（黑色排水立管警示柱两侧）布置的镀锌网格铁丝网安防围笼（`Views 08, 09, 10, 12, 13`）。必须保留**视线可穿透的网格框架与门洞镂空结构**（严禁建成不透光实心墙体！），呈现南侧网笼内带备胎的设备拖车（`Views 10, 12, 13`）、西侧绿色 `Exit` 标志下敞开门洞处的深色带轮垃圾桶与金属推车（`Views 08, 09`），以及可绕竖轴转动的网笼铰链门扇。
   - **`passage_waste_compactor`**：停放在 `Bay-West` 长混凝土货车通道北侧墙边的黄灰配色大型工业垃圾压缩箱（`Views 08, 09, 13`），完整还原其黄色后部装料挡板、向上掀起的铰链顶盖（hopper lid）、通道侧壁辅助工具间隙，以及直通远端蓝色通道大门的无遮挡纵深视线。

---

## 4. PBR 材质、室内真实光源与水密多刚体可编辑性

- 构建干净的 UV 与基于实拍的 Principled BSDF / PBR 材质（明确设置 Base Color、Roughness、Metallic 等物理通道），真实区分抹光混凝土地坪、涂漆砖墙、高对比黄黑警示条纹、黑色高光车漆、带红色 `SV` 车头涂装的白色冷藏车厢、黄绿色烤漆钢料斗、带橙红金属护角的旧木围板箱、蓝橙喷塑重型货架、白色编织吨袋、镀锌钢管/铁丝网与浅色刨光木材。
- 按照实拍顶板条形荧光灯带的真实三维位置布置室内光源照亮场景；严禁对普通物体表面使用自发光/无光照（Unlit/Emissive）材质，严禁使用视角烘焙阴影或相机投影照片面片（Photo Cards）作弊。将 `bay_walls_and_ceiling` 的顶板与外围封闭墙体设置为**法线朝向室内并开启材质背面剔除（`material.use_backface_culling = True`）**，确保外部四象限斜俯视诊断相机可无遮挡观察全部四个室内分区，同时室内全部 13 台标定相机依然完整渲染封闭墙面与顶板。
- 所有可动车辆、挂车、废料斗、木箱、托盘货物、木料推车、木方束与铰链门盖均须为**闭合水密三维体**（不可见背面/底面的保守几何补全须在 `submission/scene_manifest.json` 与 `submission/REPORT.md` 中标注说明），同时完整保留中空内腔，严禁与地坪、货架或相邻货物粘连融合。

---

## 5. 等比例匹配的 MuJoCo 物理仿真场景（`submission/simulation/scene.xml`）

在 `submission/simulation/scene.xml` 中构建与 `submission/scene.blend` 1:1 空间对齐的自包含 MuJoCo 物理场景（所有引用的视觉与碰撞网格文件均须使用相对路径存放于 `submission/simulation/` 目录内）：

1. **真实承重传力链与 `>= 10` 个解耦可动自由度刚体（严禁将可动物体静态焊死）**：
   - 仅允许将真正的建筑结构件与固定设施设为静态固定体（`bay_floor_slab`、`bay_walls_and_ceiling`、`striped_columns`、`rear_loading_dock`、锚固于地坪的 `blue_orange_pallet_rack` 主框架、`wire_mesh_cages` 固定外框、以及运动机制无法唯一确认时的静置 `tall_gray_panel_closure`）。
   - 必须包含**至少 10 个拥有真实运动自由度（`freejoint` 或关节链）的独立可动刚体**——涵盖 `dark_hatchback_car`、`white_commercial_van`、`white_box_trailer`、`low_flatbed_trailer`、2 只 `green_trapezoid_skips`、3 只 `wood_sided_crates`、`dock_wooden_crate`、`blue_timber_cart`、`strapped_timber_bundle`（含可独立抬升测试的顶层木方或独立托盘货包）、以及 `blue_orange_pallet_rack` 上解耦的多层 `wrapped_pallet_stock` 托盘单元。
   - 使用复合几何基元或凸分解（Convex Decomposition）碰撞体，**严格保留废料斗与木箱的中空内腔、货架镂空格口、车辆与挂车底盘悬空净空以及北侧装卸月台台阶落差**（严禁用单个大凸包封死货架格口、料斗开口或车底空间）。
   - 确保传力链真实闭合：轿车与厢式货车通过 4 只车轮承重；`white_box_trailer` 与 `low_flatbed_trailer` 通过充气轮胎及实拍可见的前部导向支轮/支腿承重（严禁靠在货架或警示链上支撑）；`wrapped_pallet_stock` 真实承托于地坪或橙色货架横梁；`dock_wooden_crate` 承托于 `rear_loading_dock`；`strapped_timber_bundle` 承托于 `blue_timber_cart`。

2. **停泊态被动重力稳态检验（`0.0 mm` 初始穿插，`3.0 s` 重力沉降漂移 `< 5 mm`）**：
   - `submission/simulation/scene.xml` 初始加载态在所有独立碰撞刚体之间必须满足 **`0.0 mm` 初始几何穿插**。
   - 在仅受重力的被动仿真（连续积分 `3.0 s`）下，每一个可动自由度刚体的最大三维位移与极值角点漂移均须 **`< 5.0 mm`（`0.005 m`）**，零倾覆、零滑落、零悬空。同时对代表性多层承重链（货架横梁托盘货或推车木料束）施加有界亚临界水平扰动，验证其不倾覆且稳定恢复原承托。

3. **可动关节机构与无碰撞扫掠驱动（`>= 6` 个 `hinge`/`slide` 关节 + 4 组标准命名驱动器）**：
   - 围绕实拍明确可见的车轮组件与铰链门盖机构，建立**至少 6 个物理合理的 `hinge`（或 `slide`）关节**。
   - 为支持自动化确定性驱动扫掠评测，必须在 `submission/simulation/scene.xml` 中包含以下 **4 组标准命名的关节与位置/力矩驱动器（`<actuator>`）**，且每组在扫掠行程内均须满足 `>= 0.30–0.35 rad` 无 NaN、无自穿模、无全局碰撞屏蔽的平顺运动。**显式 `ctrlrange` 与单驱动器独立扫掠契约**：每组标准 `*_motor` 驱动器均须显式声明非零控制区间 `ctrlrange`（例如 `ctrlrange="-0.6 0.6"` 或 `ctrlrange="-1.0 1.0"`，且 `ctrl = 0` 对应停泊静置态）并配置足够增益/力矩，同时 `low_flatbed_trailer` 前部导向支轮须采用可滚动或低摩擦接触，确保**单独将任意一个驱动器指令推至其 `ctrlrange` 端点**时，目标关节在 `600` 个仿真步内即可平顺扫掠 `>= 0.35 rad`（网门与顶盖 `>= 0.30 rad`）：
     1. 关节 `flatbed_wheel_l_hinge` + 驱动器 `flatbed_wheel_l_hinge_motor` —— `low_flatbed_trailer` 左轮旋转铰链（单驱动器 `600` 步内扫掠行程 `>= 0.35 rad`）。
     2. 关节 `flatbed_wheel_r_hinge` + 驱动器 `flatbed_wheel_r_hinge_motor` —— `low_flatbed_trailer` 右轮旋转铰链（单驱动器 `600` 步内扫掠行程 `>= 0.35 rad`）。
     3. 关节 `wire_cage_gate_hinge` + 驱动器 `wire_cage_gate_hinge_motor` —— `Views 08–09` 中 `wire_mesh_cages` 西侧铁丝网门扇竖轴开合铰链（单驱动器 `600` 步内扫掠行程 `>= 0.30 rad`）。
     4. 关节 `compactor_lid_hinge` + 驱动器 `compactor_lid_hinge_motor` —— `Views 08, 09, 13` 中 `passage_waste_compactor` 顶部装料斗盖水平轴翻转铰链（单驱动器 `600` 步内扫掠行程 `>= 0.30 rad`）。
   - 另须包含至少 2 个其他车轮旋转 `hinge` 关节（例如 `blue_timber_cart`、`white_box_trailer` 或 `dark_hatchback_car` 车轮），使全场景 `hinge`/`slide` 关节总数 **`>= 6`**。若 `tall_gray_panel_closure` 的开启滑移方式无法由实拍唯一确定，保持其静置闭合几何并在清单与报告中说明原因。

4. **诊断性承重卸载抬升与自由落体再接触冲量传递验证**：
   - 从 `submission/simulation/scene.xml` 的独立运行时副本出发，选取一件实拍明确可见的受承托负载（`blue_orange_pallet_rack` 上的独立 `wrapped_pallet_stock` 托盘货单元，或 `blue_timber_cart` 上 `strapped_timber_bundle` 的顶层独立木方），施加连续有界外力旋量（wrench）将其平稳卸载并短暂抬离承托面（全程不得穿透货架立柱或相邻物体），在净空状态下撤除外力使其在重力作用下自由回落至原承托链，由物理引擎解算再接触碰撞与冲量传递。在 `submission/REPORT.md` 中完整记录外力输入、脱离支撑时刻、首次再接触时刻、接触冲量/积分接触力以及最终静止位姿。

---

## 6. 标定相机渲染、时间限制与六项交付物

- **标定相机可复现渲染脚本（`submission/render.py`）**：支持命令行无头渲染 `--mode textured`（PBR 材质 + 室内顶灯真实光照）与 `--mode clay`（纯白/素模材质覆盖，严格复用完全相同的三维几何、可见性与全部 13 台未经篡改的标定相机 `"0001_view_01"` .. `"0013_view_13"`）。
- **时间上限**：最长 **4 小时（`240 分钟` / `14,400 秒`）**，涵盖三维重建、拓扑修复、UV/PBR 材质光照、MuJoCo 物理建模、渲染与全部验证。
- **`submission/` 目录下的六项必需交付物**：
  1. `submission/scene.blend` —— 自包含 Blender 4.5 LTS 场景（包含全部 19 个解耦实体、打包或本地相对路径贴图、室内真实灯光以及命名为 `"0001_view_01"` .. `"0013_view_13"` 的 13 台标定相机）。
  2. `submission/simulation/scene.xml` —— 自包含 MuJoCo XML 物理场景（所有网格资产位于 `submission/simulation/` 内，初始 `0.0 mm` 零穿插，`>= 10` 个可动自由度刚体在 `3.0 s` 重力下漂移 `< 5 mm`，`>= 6` 个关节含 4 组标准 `*_motor` 驱动器）。
  3. `submission/coordinate_transform.json` —— 符合 `CAMERA_FORMAT.md` 规范的可逆 `dataset_to_scene` 全局相似变换文件（含 `scale`、`rotation`、`translation`、逆变换、单位及米制尺度依据）。
  4. `submission/scene_manifest.json` —— 严格符合 `SCENE_MANIFEST.md` 规范的跨引擎场景清单。
  5. `submission/render.py` —— 支持 13 台标定相机 PBR 贴图与素模双模式无头渲染的 Python 脚本。
  6. `submission/REPORT.md` —— 技术与物理验证报告（详述重建管线、尺度先验与不确定度、遮挡面保守补全说明，以及被动重力沉降、亚临界扰动、卸载回落冲量传递与关节扫掠四项测试的诚实定量结果：`passed` / `failed` / `not run`）。

## 本题评分补充

D3 网格穿透检查占 6 分，在 Blender 停放场景中测量指定十组实体的穿透深度。每组深度不超过 2.5 mm 时归一化得 1 分，在 2.5 至 25 mm 之间线性递减，达到或超过 25 mm 得 0 分。十组平均分乘 4，加上最低分乘 2。某组缺少必需网格时，该组按 0 分参与十组平均和最低分计算，其余组按实测计分。

按原始停放状态评测。D1 空间几何占 18 分，D2 参考一致性占 22 分，D3 物理接触与支撑占 40 分，D4 交互响应占 10 分，D5 标定视角与构图占 10 分。D1 各检查项的分值按原分值的 90% 计算。

**D2 · 22 分。** Edge-SSIM 与 LPIPS 各占 7.33 分。两项各自对齐 13 对同机位彩色图像、按视角换分，再分别做组内等权平均与组间加权。北侧装卸区（04、05）25%，东侧仓储区（02、03）20%，西侧通道（08、09、13）20%，南侧木料区（10、12）15%，西侧车辆和立柱（06、07）10%，灰色隔断（01、11）10%。Gemini 占 7.34 分，从 01、03、05、06、09、12 六个机位核对物体身份、可见材质及室内照明。

**D3 · 40 分。** 停放物体的接地检查占 8 分，十组网格穿透检查占 6 分，Gemini 对可见承托关系的观察占 2 分。托盘与横梁、木箱与月台、木料与推车的几何间隙各占 2 分。检查指定物体的可动自由度（3 分）、额外车轮铰链及关节总数（1 分）、实际传递载荷的接触（6 分）、初始穿透及 3 秒内刚体中心与角点的最大漂移（5 分）。料斗内腔、货架空档和车底的碰撞净空各占 1 分。

**D4 · 10 分。** 从停放状态分别驱动左轮、右轮、笼门和压实机盖，各占 1.25 分。在前 600 步内记录相对初始角的最大行程，并检查关节绑定、轴向及运动途中碰撞。车轮阈值为 0.35 弧度，门和盖为 0.30 弧度。货物水平受力并恢复稳定占 2 分，抬起、释放、落回原承托链并恢复稳定占 3 分。评测器为每项建立独立的仿真实例，记录实际输入、行程或位移、接触和恢复状态。

**D5 · 10 分。** 逐框计算交并比（IoU）。IoU 不超过 0.5 得 0 分，达到或超过 0.9 得 1 分，中间线性换算。先在各视角内平均逐框得分，再将各视角等权平均并乘以 10。公开结果给出各视角的平均可见性、原始平均 IoU 和归一化逐框得分的均值。可见性仅供诊断。
