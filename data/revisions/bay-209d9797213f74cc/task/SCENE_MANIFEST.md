# Scene Manifest Specification (`submission/scene_manifest.json`)

Populate `submission/scene_manifest.json` with exact Blender mesh/camera object names from `submission/scene.blend` and exact MuJoCo body, geom, joint, and actuator names from `submission/simulation/scene.xml`. Every entity under `"entities"` must resolve to its own distinct, non-merged Blender mesh object(s):
- `bay_floor_slab` must cover the **continuous lower poured-concrete floor across all four zones** (main loading zone, East Storage Bay recess, South timber/cage zone, and West truck passage floor).
- `red_white_chain_barrier` must bind **ONLY the suspended horizontal link-chain span** (`>= 0.35 m` clear above `bay_floor_slab`), strictly excluding wall hooks, striped piers, and the freestanding floor-mounted no-parking sign post + rubber base (which belongs to static bay fixtures `bay_walls_and_ceiling` decoupled from `low_flatbed_trailer`).

```json
{
  "entities": {
    "bay_floor_slab": {
      "object_names": ["<continuous_lower_poured_concrete_floor_slab_across_main_loading_east_storage_south_timber_and_west_passage_zones>"],
      "mujoco_bodies": ["<static_floor_body>"],
      "completion_status": "observed"
    },
    "bay_walls_and_ceiling": {
      "object_names": ["<perimeter_walls_ceiling_with_backface_culling_conduits_lights_crane_rail_freestanding_no_parking_sign_post_and_far_blue_passage_doors>"],
      "mujoco_bodies": ["<static_shell_body>"],
      "completion_status": "observed"
    },
    "striped_columns": {
      "object_names": ["<yellow_black_hazard_striped_concrete_columns_and_bay_piers>"],
      "mujoco_bodies": ["<static_columns_body>"],
      "completion_status": "observed"
    },
    "rear_loading_dock": {
      "object_names": ["<raised_north_concrete_loading_dock_step_platform_0p60_to_0p85m_and_rear_blue_dock_wall>"],
      "mujoco_bodies": ["<static_raised_dock_body>"],
      "completion_status": "observed"
    },
    "dock_wooden_crate": {
      "object_names": ["<light_wood_shipping_crate_resting_atop_rear_loading_dock>"],
      "mujoco_bodies": ["<movable_dock_wooden_crate_body>"],
      "completion_status": "partially_inferred"
    },
    "dark_hatchback_car": {
      "object_names": ["<black_compact_hatchback_body_and_four_wheel_meshes>"],
      "mujoco_bodies": ["<movable_dark_hatchback_chassis_and_wheel_bodies>"],
      "completion_status": "partially_inferred"
    },
    "white_commercial_van": {
      "object_names": ["<white_sv_group_box_van_cab_cargo_box_roof_reefer_and_four_wheel_meshes>"],
      "mujoco_bodies": ["<movable_white_commercial_van_chassis_and_wheel_bodies>"],
      "completion_status": "partially_inferred"
    },
    "green_trapezoid_skips": {
      "object_names": ["<two_open_hollow_lime_green_schneider_trapezoidal_skip_meshes>"],
      "mujoco_bodies": ["<movable_green_skip_north_body>", "<movable_green_skip_south_body>"],
      "completion_status": "partially_inferred"
    },
    "wood_sided_crates": {
      "object_names": ["<three_open_hollow_sbb_wood_collar_pallet_crate_meshes>"],
      "mujoco_bodies": ["<movable_sbb_crate_1_body>", "<movable_sbb_crate_2_body>", "<movable_sbb_crate_3_body>"],
      "completion_status": "partially_inferred"
    },
    "blue_orange_pallet_rack": {
      "object_names": ["<open_bay_blue_upright_and_orange_beam_pallet_rack_frame_meshes>"],
      "mujoco_bodies": ["<static_pallet_rack_body>"],
      "completion_status": "observed"
    },
    "wrapped_pallet_stock": {
      "object_names": ["<decoupled_white_fibc_bulk_bags_and_wrapped_sack_pallets_on_rack_and_floor>"],
      "mujoco_bodies": ["<movable_rack_pallet_unit_1>", "<movable_rack_pallet_unit_2>", "<movable_rack_pallet_unit_3>"],
      "completion_status": "partially_inferred"
    },
    "white_box_trailer": {
      "object_names": ["<twin_axle_white_enclosed_box_trailer_body_drawbar_stand_and_four_wheel_meshes>"],
      "mujoco_bodies": ["<movable_white_box_trailer_and_wheel_bodies>"],
      "completion_status": "partially_inferred"
    },
    "low_flatbed_trailer": {
      "object_names": ["<galvanized_eth_single_axle_flatbed_trailer_frame_drawbar_jockey_stand_and_two_wheel_meshes_excluding_sign_post>"],
      "mujoco_bodies": ["<movable_low_flatbed_trailer_body>", "<flatbed_wheel_l_body>", "<flatbed_wheel_r_body>"],
      "completion_status": "partially_inferred"
    },
    "red_white_chain_barrier": {
      "object_names": ["<suspended_horizontal_red_and_white_link_chain_span_only_excluding_wall_hooks_piers_and_sign_post>"],
      "mujoco_bodies": ["<chain_barrier_body_or_links>"],
      "completion_status": "observed"
    },
    "tall_gray_panel_closure": {
      "object_names": ["<four_bay_galvanized_tube_framed_gray_panel_closure_and_track_housing_meshes>"],
      "mujoco_bodies": ["<parked_gray_panel_closure_body>"],
      "completion_status": "observed"
    },
    "blue_timber_cart": {
      "object_names": ["<four_caster_blue_steel_a_frame_lumber_cart_and_wheel_meshes>"],
      "mujoco_bodies": ["<movable_blue_timber_cart_and_caster_bodies>"],
      "completion_status": "partially_inferred"
    },
    "strapped_timber_bundle": {
      "object_names": ["<long_pale_planed_timber_beam_bundle_resting_atop_blue_timber_cart>"],
      "mujoco_bodies": ["<movable_timber_bundle_base_body>", "<movable_top_test_timber_plank_body>"],
      "completion_status": "partially_inferred"
    },
    "wire_mesh_cages": {
      "object_names": ["<open_see_through_galvanized_wire_mesh_cages_hinged_exit_gate_and_interior_stored_units>"],
      "mujoco_bodies": ["<static_wire_cage_frame_body>", "<articulated_wire_cage_gate_body>"],
      "completion_status": "partially_inferred"
    },
    "passage_waste_compactor": {
      "object_names": ["<west_passage_gray_yellow_waste_compactor_body_and_raised_hinged_hopper_lid_meshes>"],
      "mujoco_bodies": ["<compactor_base_body>", "<articulated_compactor_hopper_lid_body>"],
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
      "<list_at_least_10_non_welded_free_or_articulated_mujoco_body_names>"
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
      "<at_least_2_additional_vehicle_trailer_or_cart_wheel_hinge_joint_names_for_6_plus_total>"
    ],
    "parked_unclaimed_mechanisms": {
      "tall_gray_panel_closure": "Parked geometry preserved; overhead multi-panel sliding/folding kinematic coupling is occluded inside the top track housing."
    }
  }
}
```
