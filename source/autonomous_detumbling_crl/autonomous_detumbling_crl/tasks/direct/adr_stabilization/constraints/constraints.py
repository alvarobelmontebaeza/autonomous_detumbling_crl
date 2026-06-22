from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from autonomous_detumbling_crl.envs import ConstrainedRlEnv

def body_lin_velocity(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    return torch.norm(data.root_lin_vel_w, dim=1) - limit

def body_ang_velocity(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    return torch.norm(data.root_ang_vel_w, dim=1) - limit

def body_acc(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    acc = torch.linalg.vector_norm(data.body_acc_w[:, env._base_id, :].view(-1, 6), dim=-1)
    return acc - limit

def action_rate(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    action_rate = torch.abs(env._actions - env._previous_actions)
    return action_rate - limit

def contact(
    env: ConstrainedRlEnv,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor = env.scene[asset_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    return torch.any(
        torch.max(
            torch.norm(net_contact_forces[:, :, asset_cfg.body_ids], dim=-1),
            dim=1,
        )[0]
        > 1.0,
        dim=1,
    )

def base_force(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    cstr = torch.abs(env._applied_thruster_forces[:, 0, :]) - limit
    return cstr

def base_torque(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    cstr = torch.abs(env._applied_reaction_torques[:, 0, :]) - limit
    return cstr

def joint_torque(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    data = env.scene[asset_cfg.name].data
    cstr = torch.abs(data.applied_torque[:, asset_cfg.joint_ids]) - limit
    return cstr

def ee_contact_force(
    env: ConstrainedRlEnv,
    limit: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    contact_sensor = env.scene[asset_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history  # [num_envs, history, num_bodies, 3]
    max_forces = torch.max(torch.norm(net_contact_forces[:, :, asset_cfg.body_ids, :], dim=-1), dim=1)[0]  # [num_envs, num_bodies]
    return max_forces - limit
