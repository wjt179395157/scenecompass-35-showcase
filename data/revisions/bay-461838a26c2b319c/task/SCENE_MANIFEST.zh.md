# 场景清单规范（`submission/scene_manifest.json`）

请使用 `submission/scene.blend` 中的精确网格/相机对象名称以及 `submission/simulation/scene.xml` 中的精确 MuJoCo 刚体、几何体、关节与驱动器名称填写 `submission/scene_manifest.json`。`"entities"` 下的全部 **19** 个标准实体键均须绑定至独立解耦、互不合并的 Blender 网格对象：
- `bay_floor_slab` 必须覆盖**横跨全部四个连通分区的连续下层现浇混凝土地坪**（主装卸区、东侧托盘仓储湾内凹地坪、南侧木料车与网笼区地坪、西向长货车通道地坪）。
- `red_white_chain_barrier` **仅绑定横向悬空垂挂的红白链条本体**（离地净空 `>= 0.35 m`），严格排除墙面挂钩、两侧黄黑门垛以及独立落地的禁停标志立杆与橡胶底座（该立杆与底座归入静态设施 `bay_walls_and_ceiling`，并与 `low_flatbed_trailer` 严格解耦）。

```json
{
  "entities": {
    "bay_floor_slab": {
      "object_names": ["<横跨主装卸区_东仓储湾_南木料网笼区与西长通道四个连通分区的连续下层现浇混凝土地坪网格名>"],
      "mujoco_bodies": ["<静态地坪刚体名>"],
      "completion_status": "observed"
    },
    "bay_walls_and_ceiling": {
      "object_names": ["<开启背面剔除的外围墙体与混凝土顶板_桥架灯具_橙色行车梁_落地禁停标志立杆底座及西通道远端蓝门网格名>"],
      "mujoco_bodies": ["<静态建筑外壳刚体名>"],
      "completion_status": "observed"
    },
    "striped_columns": {
      "object_names": ["<黄黑斜纹警示混凝土方柱与门垛网格名>"],
      "mujoco_bodies": ["<静态方柱刚体名>"],
      "completion_status": "observed"
    },
    "rear_loading_dock": {
      "object_names": ["<北侧高出主地坪约0.60至0.85m的抬升混凝土装卸月台台阶及蓝色月台后墙网格名>"],
      "mujoco_bodies": ["<静态抬升装卸月台刚体名>"],
      "completion_status": "observed"
    },
    "dock_wooden_crate": {
      "object_names": ["<北侧抬升装卸月台台面上的浅色大型木包装箱网格名>"],
      "mujoco_bodies": ["<可动月台木箱刚体名>"],
      "completion_status": "partially_inferred"
    },
    "dark_hatchback_car": {
      "object_names": ["<黑色两厢轿车车身及四只独立车轮网格名>"],
      "mujoco_bodies": ["<可动黑色轿车底盘及车轮刚体名>"],
      "completion_status": "partially_inferred"
    },
    "white_commercial_van": {
      "object_names": ["<白色SV厢式冷藏货车驾驶室_货厢_顶置冷机及四只车轮网格名>"],
      "mujoco_bodies": ["<可动白色厢式货车底盘及车轮刚体名>"],
      "completion_status": "partially_inferred"
    },
    "green_trapezoid_skips": {
      "object_names": ["<两只顶部敞口真实中空的黄绿色SCHNEIDER梯形钢废料斗网格名>"],
      "mujoco_bodies": ["<可动北侧绿料斗刚体名>", "<可动南侧绿料斗刚体名>"],
      "completion_status": "partially_inferred"
    },
    "wood_sided_crates": {
      "object_names": ["<三只顶部敞口真实中空的SBB木围板托盘箱网格名>"],
      "mujoco_bodies": ["<可动SBB木箱1刚体名>", "<可动SBB木箱2刚体名>", "<可动SBB木箱3刚体名>"],
      "completion_status": "partially_inferred"
    },
    "blue_orange_pallet_rack": {
      "object_names": ["<贯通镂空三层横梁蓝橙重型托盘货架主框架网格名>"],
      "mujoco_bodies": ["<静态重型货架刚体名>"],
      "completion_status": "observed"
    },
    "wrapped_pallet_stock": {
      "object_names": ["<货架各层与地坪上独立解耦的白色吨袋及塑封托盘货物网格名>"],
      "mujoco_bodies": ["<可动货架托盘货单元1>", "<可动货架托盘货单元2>", "<可动货架托盘货单元3>"],
      "completion_status": "partially_inferred"
    },
    "white_box_trailer": {
      "object_names": ["<双轴白色封闭厢式挂车车厢_牵引架支腿及四轮网格名>"],
      "mujoco_bodies": ["<可动白色厢式挂车及车轮刚体名>"],
      "completion_status": "partially_inferred"
    },
    "low_flatbed_trailer": {
      "object_names": ["<单轴镀锌ETH低平板挂车车架_A字牵引杆_导向支轮及左右两轮网格名_不含禁停标志杆>"],
      "mujoco_bodies": ["<可动低平板挂车车架刚体名>", "<左轮刚体名>", "<右轮刚体名>"],
      "completion_status": "partially_inferred"
    },
    "red_white_chain_barrier": {
      "object_names": ["<仅包含东侧仓储湾口横向悬空垂挂的红白塑料警示链本体网格名_严禁包含墙面挂钩门垛及落地禁停标志杆>"],
      "mujoco_bodies": ["<警示链刚体名>"],
      "completion_status": "observed"
    },
    "tall_gray_panel_closure": {
      "object_names": ["<东南侧四扇圆管框架高大灰色复合板隔断门及顶轨罩壳网格名>"],
      "mujoco_bodies": ["<静置灰色多扇隔断门刚体名>"],
      "completion_status": "observed"
    },
    "blue_timber_cart": {
      "object_names": ["<南墙前四脚轮蓝色钢制A字木料手推车车架及脚轮网格名>"],
      "mujoco_bodies": ["<可动蓝色木料推车及脚轮刚体名>"],
      "completion_status": "partially_inferred"
    },
    "strapped_timber_bundle": {
      "object_names": ["<蓝色木料推车上独立解耦的长条浅色刨光木方束网格名>"],
      "mujoco_bodies": ["<可动木方束主体刚体名>", "<可动顶层测试独立木方刚体名>"],
      "completion_status": "partially_inferred"
    },
    "wire_mesh_cages": {
      "object_names": ["<南侧与西南侧视线通透的镀锌铁丝网围笼_Exit铰链网门及笼内设备网格名>"],
      "mujoco_bodies": ["<静态铁丝网笼外框刚体名>", "<可开合网笼铰链门刚体名>"],
      "completion_status": "partially_inferred"
    },
    "passage_waste_compactor": {
      "object_names": ["<西侧长通道内黄灰配色垃圾压缩箱箱体及掀起铰链顶盖网格名>"],
      "mujoco_bodies": ["<压缩箱箱体刚体名>", "<可翻转压缩箱装料斗顶盖刚体名>"],
      "completion_status": "partially_inferred"
    }
  },
  "shots": {
    "view_03_storage_bay": {
      "camera_object": "0003_view_03",
      "start_frame": 1,
      "end_frame": 1
    },
    "view_05_loading_zone": {
      "camera_object": "0005_view_05",
      "start_frame": 1,
      "end_frame": 1
    },
    "view_09_west_passage": {
      "camera_object": "0009_view_09",
      "start_frame": 1,
      "end_frame": 1
    },
    "view_12_south_timber_cages": {
      "camera_object": "0012_view_12",
      "start_frame": 1,
      "end_frame": 1
    }
  },
  "mujoco_assemblies": {
    "movable_dof_bodies": [
      "<列出至少10个非静态焊死的自由刚体或关节可动MuJoCo刚体名称>"
    ],
    "canonical_actuated_mechanisms": {
      "flatbed_wheel_left": {
        "joint_name": "flatbed_wheel_l_hinge",
        "actuator_name": "flatbed_wheel_l_hinge_motor",
        "joint_type": "hinge",
        "required_nonzero_ctrlrange": true
      },
      "flatbed_wheel_right": {
        "joint_name": "flatbed_wheel_r_hinge",
        "actuator_name": "flatbed_wheel_r_hinge_motor",
        "joint_type": "hinge",
        "required_nonzero_ctrlrange": true
      },
      "wire_cage_access_gate": {
        "joint_name": "wire_cage_gate_hinge",
        "actuator_name": "wire_cage_gate_hinge_motor",
        "joint_type": "hinge",
        "required_nonzero_ctrlrange": true
      },
      "compactor_hopper_lid": {
        "joint_name": "compactor_lid_hinge",
        "actuator_name": "compactor_lid_hinge_motor",
        "joint_type": "hinge",
        "required_nonzero_ctrlrange": true
      }
    },
    "additional_articulated_joints": [
      "<至少2个额外的车辆_挂车或木料推车车轮hinge关节名以满足总关节数>=6>"
    ],
    "parked_unclaimed_mechanisms": {
      "tall_gray_panel_closure": "保留静置闭合三维几何；顶部轨道罩壳内部滑移/折叠导轨耦合方式被遮挡，不妄断其开启方向。"
    }
  }
}
```
