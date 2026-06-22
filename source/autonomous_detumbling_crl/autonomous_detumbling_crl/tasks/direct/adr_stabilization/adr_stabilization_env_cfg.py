# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, RigidObjectCfg
from autonomous_detumbling_crl.envs import ConstrainedRlEnv, ConstrainedRlEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
from isaaclab.sensors import ContactSensorCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import SceneEntityCfg


# For constraints
from autonomous_detumbling_crl.modules.constraint_term_cfg import ConstraintTermCfg as CstrTerm
from autonomous_detumbling_crl.tasks.direct.adr_stabilization.constraints import constraints as cstr_funcs
from autonomous_detumbling_crl.modules import curriculums as curr_funcs

from autonomous_detumbling_crl.assets.adr import KINOVA_BIMANUAL_CFG

@configclass
class EventCfg:
    """Configuration for randomization."""

    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("target", body_names=".*Target"),
            "mass_distribution_params": (1.33, 1.33),
            "operation": "scale",
        },
    )

@configclass
class ConstraintsCfg:
    """
    Configuration class for constraints specific to the WBC Lunar Locomanipulation task.

    This config class defines the constraints for the CaT algorithm in the WBC Lunar Locomanipulation environment.
    
    """
    # --- SOFT CONSTRAINTS ---
    base_lin_velocity: CstrTerm = CstrTerm(
        func=cstr_funcs.body_lin_velocity,
        max_p=0.5,
        params={
            "limit": 0.01,  # m/s
            "asset_cfg": SceneEntityCfg(name="robot"),
        },
    )
    base_ang_velocity: CstrTerm = CstrTerm(
        func=cstr_funcs.body_ang_velocity,
        max_p=0.5,
        params={
            "limit": 0.01,  # m/s
            "asset_cfg": SceneEntityCfg(name="robot"),
        },
    )
    target_lin_velocity: CstrTerm = CstrTerm(
        func=cstr_funcs.body_lin_velocity,
        max_p=0.25,
        params={
            "limit": 0.01,  # m/s
            "asset_cfg": SceneEntityCfg(name="target"),
        },
    )
    target_ang_velocity: CstrTerm = CstrTerm(
        func=cstr_funcs.body_ang_velocity,
        max_p=0.25,
        params={
            "limit": 0.02,  # m/s
            "asset_cfg": SceneEntityCfg(name="target"),
        },
    )
    # base_acc: CstrTerm = CstrTerm(
    #     func=cstr_funcs.body_acc,
    #     max_p=0.25,
    #     params={
    #         "limit": 0.01,  # m/s^2
    #         "asset_cfg": SceneEntityCfg(name="robot"),
    #     },
    # )
    action_rate: CstrTerm = CstrTerm(
        func=cstr_funcs.action_rate,
        max_p=0.25,
        params={
            "limit": 0.01,
            "asset_cfg": SceneEntityCfg(name="robot"),
        },    
    )
    base_force = CstrTerm(
        func=cstr_funcs.base_force,
        max_p=0.9,
        params={
            "limit": 5.0,  # N
            "asset_cfg": SceneEntityCfg(name="robot"),
        },
    )
    base_torque = CstrTerm(
        func=cstr_funcs.base_torque,
        max_p=0.9,
        params={
            "limit": 2.0,  # N*m
            "asset_cfg": SceneEntityCfg(name="robot"),
        },
    )
    joint_torque = CstrTerm(
        func=cstr_funcs.joint_torque,
        max_p=0.25,
        params={
            "limit": 1.5,  # N*m
            "asset_cfg": SceneEntityCfg(name="robot"),
        },
    )

    # --- HARD CONSTRAINTS ---
    collision = CstrTerm(
        func=cstr_funcs.contact,
        max_p=1.0,
        params={
            "asset_cfg": SceneEntityCfg(name="contact_sensor", body_names=[".*base"]),
        },
    )  


@configclass
class AdrStabilizationEnvCfg(ConstrainedRlEnvCfg):
    # env
    seed = 33
    decimation = 4
    physics_dt = 1.0 / 200.0
    policy_dt = physics_dt * decimation
    episode_length_s = 15.0
    # - spaces definition
    action_space = 14 + 3 + 3  # 7 dof per arm + thruster commands + torque commands
    observation_space = 66
    state_space = 0
    debug_vis = False

    # simulation
    sim: SimulationCfg = SimulationCfg(
        dt=physics_dt,
        render_interval=decimation,
        gravity=(0.0, 0.0, 0.0),
    )

    # robot(s)
    robot_cfg: ArticulationCfg = KINOVA_BIMANUAL_CFG.replace(prim_path="/World/envs/env_.*/Robot")
    contact_sensor: ContactSensorCfg = ContactSensorCfg(
        prim_path="/World/envs/env_.*/Robot/.*",
        history_length=3,
        update_period=0.005,
        track_air_time=False,
    )

    # -- Target satellite configuration --
    target_cfg = RigidObjectCfg(
        prim_path="/World/envs/env_.*/Target",
        spawn=sim_utils.UsdFileCfg(
            usd_path=f"/home/alvaro/autonomous_detumbling_crl/source/autonomous_detumbling_crl/autonomous_detumbling_crl/assets/data/target_satellite.usd",
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                kinematic_enabled=False,
                disable_gravity=False,
                enable_gyroscopic_forces=True,
                solver_position_iteration_count=8,
                solver_velocity_iteration_count=0,
                sleep_threshold=0.005,
                stabilization_threshold=0.0025,
                max_depenetration_velocity=1.0,
            ),
            mass_props=sim_utils.MassPropertiesCfg(mass=30.0),
        ),
        init_state=RigidObjectCfg.InitialStateCfg(
            lin_vel=(0.0, 0.0, 0.0),
            ang_vel=(0.0, 0.0, 0.0),
            pos=(0.44581, 0.00206, -0.03),
            rot=(1.0, 0.0, 0.0, 0.0),
        ),
    )
    # scene
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=4.0, replicate_physics=True)

    # -- Action Parameters --
    arm_action_scale = 0.01      # 0.015
    thruster_scale = 10.0
    torque_scale = 5.0
    thruster_time_constant = 0.05

    # -- Command parameters --
    default_ee_pos_left_offset = (0.45, 0.2345, 0.0)
    default_ee_pos_right_offset = (0.45, -0.2345, 0.0)
    default_ee_rot_left_offset = (-1.57, -3.14, -3.14)
    default_ee_rot_right_offset = (-1.57, 3.14, 0.0)

    # Capture velocity ranges
    max_curriculum_factor = 0.7  # Reach max vel at 70% of the total training steps
    max_target_lin_vel = 0.25
    max_target_ang_vel = 0.25

    # Randomization config
    events: EventCfg = EventCfg()

    # Curriculum configuration
    curriculum = None

    # Constraint Config
    constraints: ConstraintsCfg | None = ConstraintsCfg()
    # constraint_manager = None

    # -- Reward parameters --
    # - reward scales
    # Task rewards
    lin_rew_sigma = 0.02    # 0.1
    ang_rew_sigma = 0.05    # 0.25
    target_linear_vel_rew_scale = 5.0
    target_angular_vel_rew_scale = 5.0
    base_linear_velocity_rew_scale = 5.0
    base_angular_velocity_rew_scale = 5.0
    # Regularization rewards
    # Fine-grained tracking rewards
    target_lin_vel_fine_grained_rew_scale = -0.0
    target_ang_vel_fine_grained_rew_scale = -0.0
    base_lin_vel_fine_grained_rew_scale = -0.0
    base_ang_vel_fine_grained_rew_scale = -0.0
    # Acceleration penalties
    target_lin_acc_rew_scale = -0.0
    target_ang_acc_rew_scale = -0.0
    base_lin_acc_rew_scale = -0.0
    base_ang_acc_rew_scale = -0.0
    # Joint-level rewards
    arm_deviation_rew_scale = -0.0  # -1.0
    joint_velocity_rew_scale = -0.0
    joint_torque_rew_scale = -0.0
    # Action rate rewards
    action_magnitude_rew_scale = -0.0   # -1.0
    arm_action_rate_rew_scale = 2.0  # -5e-2
    thruster_action_rate_rew_scale = 2.0    # -5e-1
    torque_action_rate_rew_scale = 2.0      # -5e-1
    # Fuel consumption reward
    fuel_consumption_rew_scale = -0.0  # -1e-2
    collision_rew_scale = -100.0