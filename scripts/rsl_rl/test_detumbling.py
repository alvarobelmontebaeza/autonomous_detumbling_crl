# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint if an RL agent from RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument("--plot-metrics", action="store_true", default=False, help="Plot metrics obtained during testing.")
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import os
import time

import adr_isaaclab.tasks  # noqa: F401
import gymnasium as gym
import isaaclab_tasks  # noqa: F401
import torch
import numpy as np
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.dict import print_dict
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab_rl.rsl_rl import (
    RslRlBaseRunnerCfg,
    RslRlVecEnvWrapper,
    export_policy_as_jit,
    export_policy_as_onnx,
)
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab.utils.math import euler_xyz_from_quat
from isaaclab_tasks.utils.hydra import hydra_task_config
from rsl_rl.runners import DistillationRunner, OnPolicyRunner

from autonomous_detumbling_crl.algorithms import CaTOnPolicyRunner, RslRlCatVecEnvWrapper

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np

# Force Matplotlib to use TrueType fonts instead of Type 3
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

def plot_pose(pos_buff, rot_buff, title, dt=0.02):
    num_steps = pos_buff.shape[0]
    time_axis = [i * dt for i in range(num_steps)]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, pos_buff.cpu().numpy())
    plt.title(f"{title} Position")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (m)")
    plt.legend(["X", "Y", "Z"])
    plt.grid()
    plt.subplot(2, 1, 2)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, rot_buff.cpu().numpy())
    plt.title(f"{title} Orientation")
    plt.xlabel("Time (s)")
    plt.ylabel("Orientation (rad)")
    plt.legend(["Roll", "Pitch", "Yaw"])
    plt.grid()
    plt.tight_layout()
    plt.show()

def plot_velocity(velocity_buff, title, dt=0.02, ylim=0.04):
    num_steps = velocity_buff.shape[0]
    time_axis = [i * dt for i in range(num_steps)]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, velocity_buff[:, :3].cpu().numpy())
    if ylim is not None:
        plt.ylim(bottom=-ylim, top=ylim)
    plt.title(f"{title} Linear Velocity")
    plt.xlabel("Time (s)")
    plt.ylabel("Linear Velocity (m/s)")
    plt.legend(["X", "Y", "Z"])
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, velocity_buff[:, 3:].cpu().numpy())
    plt.title(f"{title} Angular Velocity")
    if ylim is not None:
        plt.ylim(bottom=-ylim, top=ylim)
    plt.xlabel("Time (s)")
    plt.ylabel("Angular Velocity (rad/s)")
    plt.legend(["Roll", "Pitch", "Yaw"])
    plt.grid()

    plt.tight_layout()
    plt.show()

def plot_ee_wrist_wrench(ee_wrist_wrench_buff, title, dt=0.02):
    num_steps = ee_wrist_wrench_buff.shape[0]
    time_axis = [i * dt for i in range(num_steps)]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, ee_wrist_wrench_buff[:, :3].cpu().numpy())
    plt.title(f"{title} Force")
    plt.xlabel("Time (s)")
    plt.ylabel("Force (N)")
    plt.legend(["X", "Y", "Z"])
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, ee_wrist_wrench_buff[:, 3:].cpu().numpy())
    plt.title(f"{title} Torque")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend(["Roll", "Pitch", "Yaw"])
    plt.grid()

    plt.tight_layout()
    plt.show()

def plot_joint_torques(left_arm_joint_torques_buff, right_arm_joint_torques_buff, dt=0.02):
    num_steps = left_arm_joint_torques_buff.shape[0]
    time_axis = [i * dt for i in range(num_steps)]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.plot(time_axis, left_arm_joint_torques_buff.cpu().numpy())
    plt.title("Left Arm Joint Torques")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend(["Joint 1", "Joint 2", "Joint 3", "Joint 4", "Joint 5", "Joint 6", "Joint 7"])
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.plot(time_axis, right_arm_joint_torques_buff.cpu().numpy())
    plt.title("Right Arm Joint Torques")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend(["Joint 1", "Joint 2", "Joint 3", "Joint 4", "Joint 5", "Joint 6", "Joint 7"])
    plt.grid()

    plt.tight_layout()
    plt.show()  



def plot_base_forces(thruster_cmd_buff, torque_cmd_buff, dt=0.02):
    num_steps = thruster_cmd_buff.shape[0]
    time_axis = [i * dt for i in range(num_steps)]
    plt.figure(figsize=(12, 6))
    plt.subplot(2, 1, 1)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, thruster_cmd_buff.cpu().numpy())
    plt.title("Thruster Commands")
    plt.xlabel("Time (s)")
    plt.ylabel("Thruster Force (N)")
    plt.legend(["X", "Y", "Z"])
    plt.grid()

    plt.subplot(2, 1, 2)
    plt.gca().set_prop_cycle('color', ['red', 'green', 'blue'])
    plt.plot(time_axis, torque_cmd_buff.cpu().numpy())
    plt.title("Reaction Torque Commands")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.legend(["Roll", "Pitch", "Yaw"])
    plt.grid()

    plt.tight_layout()
    plt.show()

def plot_monte_carlo_results(lin_vel_errors, ang_vel_errors, masses, 
                             lin_limit=0.01, ang_limit=0.01, 
                             save_path=None):
    """
    Plots a scatter graph of final kinematic errors colored by target mass,
    formatted for IEEE RA-L standards, including operational boundary limits.
    
    Args:
        lin_vel_errors (list or np.array): Final linear velocity errors [m/s].
        ang_vel_errors (list or np.array): Final angular velocity errors [rad/s].
        masses (list or np.array): Masses of the target debris [kg].
        lin_limit (float, optional): Operational limit for linear velocity.
        ang_limit (float, optional): Operational limit for angular velocity.
        save_path (str, optional): Path to save the figure (e.g., 'results.pdf').
    """
    
    # --- IEEE Paper Styling Configuration ---
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 10,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.figsize': (3.5, 2.8), # Standard IEEE single-column width (in inches)
        'figure.dpi': 300 # High resolution for publication
    })
    
    # Create figure and axis
    fig, ax = plt.subplots()
    
    # Optional: Draw a subtle "safe zone" background if limits are provided
    # This assumes errors are absolute (positive). If they are signed, adjust the starting point (0) to (-limit).
    if lin_limit is not None and ang_limit is not None:
        ax.axvspan(0, lin_limit, ymin=0, ymax=ang_limit, color='green', alpha=0.05, zorder=0)
    
    # Create the scatter plot
    # zorder=2 ensures dots are drawn on top of the grid and boundary lines
    scatter = ax.scatter(lin_vel_errors, ang_vel_errors, 
                         c=masses, cmap='viridis', 
                         alpha=0.75, s=20, 
                         edgecolors='black', linewidth=0.3, zorder=2)
    
    # Add Colorbar representing the mass
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label('Target Mass (kg)')
    cbar.ax.tick_params(labelsize=8)
    
    # Draw operational boundary lines
    if lin_limit is not None:
        ax.axvline(x=lin_limit, color='#444444', linestyle='--', linewidth=1.2, 
                   zorder=1)
    if ang_limit is not None:
        ax.axhline(y=ang_limit, color='#444444', linestyle='--', linewidth=1.2, 
                   zorder=1)
                   
    # Add legend only if limits were drawn (avoiding duplicate labels for the lines)
    if lin_limit is not None or ang_limit is not None:
        # Place legend optimally to not obscure data; frameon=True gives it a clean border
        ax.legend(loc='upper right', framealpha=0.9, edgecolor='black')
    
    # Set axis labels
    ax.set_xlabel(r'Final Linear Vel. Error [m/s]')
    ax.set_ylabel(r'Final Angular Vel. Error [rad/s]')
    
    # Ensure axes start at 0 if plotting absolute errors
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    
    # Add grid for better readability
    ax.grid(True, linestyle=':', alpha=0.6, linewidth=0.5, zorder=0)
    
    # Tight layout ensures labels aren't cut off when saving
    plt.tight_layout()
    
    # Save or show
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', format='pdf')
        print(f"Plot saved successfully to {save_path}")
    else:
        plt.show()

def plot_ecdf_results(lin_errors, ang_errors, lin_limit=None, ang_limit=None, save_path=None):
    """
    Plots the Empirical Cumulative Distribution Function (ECDF) for velocity errors,
    supporting separate operational limits for linear and angular components.
    
    Args:
        lin_errors (list or np.array): Final linear velocity errors.
        ang_errors (list or np.array): Final angular velocity errors.
        lin_limit (float, optional): Operational boundary limit for linear velocity.
        ang_limit (float, optional): Operational boundary limit for angular velocity.
        save_path (str, optional): Path to save the figure (e.g., 'ecdf.pdf').
    """
    
    # --- IEEE Paper Styling Configuration ---
    plt.rcParams.update({
        'font.family': 'serif',
        'font.size': 10,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 8,
        'figure.figsize': (3.5, 2.8), # Standard IEEE single-column width
        'figure.dpi': 300 
    })
    
    fig, ax = plt.subplots()
    
    # --- Helper function to compute ECDF ---
    def compute_ecdf(data):
        x = np.sort(data)
        y = np.arange(1, len(x) + 1) / len(x)
        return x, y

    # Compute ECDFs
    x_lin, y_lin = compute_ecdf(lin_errors)
    x_ang, y_ang = compute_ecdf(ang_errors)
    
    # Standard accessible colors
    color_lin = '#1f77b4' # Muted Blue
    color_ang = '#ff7f0e' # Safety Orange
    
    # Plot ECDFs using step functions
    ax.step(x_lin, y_lin, where='post', label='Linear', 
            color=color_lin, linewidth=1.5, zorder=3)
    ax.step(x_ang, y_ang, where='post', label='Angular', 
            color=color_ang, linewidth=1.5, zorder=3)
    
    # --- Add Limits & Annotations ---
    annotation_text = "Success Rates:\n"
    has_annotations = False
    
    if lin_limit is not None:
        lin_success = np.mean(np.array(lin_errors) <= lin_limit) * 100
        ax.axvline(x=lin_limit, color=color_lin, linestyle='--', linewidth=1.2, 
                   alpha=0.8, zorder=2, label=None)
        annotation_text += f"Lin ($\leq${lin_limit}): {lin_success:.1f}%\n"
        has_annotations = True
        
    if ang_limit is not None:
        ang_success = np.mean(np.array(ang_errors) <= ang_limit) * 100
        # If limits are identical, slightly offset the line style or alpha so both are visible
        alpha_val = 0.8 if lin_limit != ang_limit else 0.5
        line_style = '-.' if lin_limit == ang_limit else '--'
        
        ax.axvline(x=ang_limit, color=color_ang, linestyle=line_style, linewidth=1.2, 
                   alpha=alpha_val, zorder=2, label=None)
        annotation_text += f"Ang ($\leq${ang_limit}): {ang_success:.1f}%"
        has_annotations = True

    # Draw the text box only if limits were provided
    # if has_annotations:
    #     props = dict(boxstyle='round,pad=0.4', facecolor='white', alpha=0.9, edgecolor='gray')
    #     # Placed in the lower right, stripping any trailing newlines from the text
    #     ax.text(0.95, 0.05, annotation_text.strip(), transform=ax.transAxes, fontsize=8,
    #             verticalalignment='bottom', horizontalalignment='right', bbox=props, zorder=4)

    # --- Formatting ---
    ax.set_xlabel(r'Final Velocity Residual (m/s or rad/s)')
    ax.set_ylabel(r'Cumulative Probability')
    
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(left=0)
    
    ax.grid(True, linestyle=':', alpha=0.6, linewidth=0.5, zorder=0)
    ax.legend(loc='lower right', framealpha=0.9, edgecolor='black')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', format='pdf')
        print(f"Plot saved successfully to {save_path}")
    else:
        plt.show()

def generate_offline_plot_video(time_data, target_vel_buff, filename="simulation_metrics.mp4", fps=60):
    """
    Generates an mp4 video of the plot evolution after the simulation finishes.
    
    Args:
        time_data (list): List of time steps recorded during the simulation.
        target_vel_buff (torch.Tensor): Tensor of shape [num_envs, max_steps, 6].
        filename (str): Output video filename.
        fps (int): Frames per second for the output video.
    """
    print(f"[INFO] Preparing to generate animation: {filename}")
    
    # 1. Prepare the Data
    # Convert time_data to numpy array
    time_array = np.array(time_data)
    num_frames = len(time_array)
    
    if num_frames == 0:
        print("[ERROR] time_data is empty. Cannot generate animation.")
        return

    # Slice the buffer to match the actual number of recorded frames (in case of early termination)
    # Target environment 0 and move to CPU/Numpy
    vel_data = target_vel_buff[0, :num_frames, :].cpu().numpy()

    # 2. Setup the Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.tight_layout(pad=4.0)

    colors = ['r', 'g', 'b']
    lin_vel_labels = ['X', 'Y', 'Z']
    ang_vel_labels = ['Roll', 'Pitch', 'Yaw']

    lines_lin_vel = []
    lines_ang_vel = []

    for i in range(3):
        line_lin, = ax1.plot([], [], color=colors[i], label=f'{lin_vel_labels[i]}')
        line_ang, = ax2.plot([], [], color=colors[i], label=f'{ang_vel_labels[i]}')
        lines_lin_vel.append(line_lin)
        lines_ang_vel.append(line_ang)

    # 3. Configure Axes and Calculate Limits
    # FuncAnimation requires static limits to look good. We calculate min/max of the entire dataset.
    max_time = time_array[-1]
    ax1.set_xlim(0, max_time)
    ax2.set_xlim(0, max_time)

    # Find min and max for Y axes, add 10% padding so lines don't touch the edges
    lin_min, lin_max = vel_data[:, :3].min(), vel_data[:, :3].max()
    ang_min, ang_max = vel_data[:, 3:].min(), vel_data[:, 3:].max()
    
    pad_lin = max(0.1, (lin_max - lin_min) * 0.1)
    pad_ang = max(0.1, (ang_max - ang_min) * 0.1)

    ax1.set_ylim(lin_min - pad_lin, lin_max + pad_lin)
    ax2.set_ylim(ang_min - pad_ang, ang_max + pad_ang)

    # Formatting
    ax1.set_title('Linear Velocity')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Linear Velocity (m/s)')
    ax1.legend(loc='upper right')
    ax1.grid(True)

    ax2.set_title('Angular Velocity')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Angular Velocity (rad/s)')
    ax2.legend(loc='upper right')
    ax2.grid(True)

    # 4. Define the Update Function
    def update(frame):
        # frame is an integer from 0 to num_frames - 1
        # We slice from 0 up to the current frame
        current_time = time_array[:frame+1]
        
        for i in range(3):
            lines_lin_vel[i].set_data(current_time, vel_data[:frame+1, i])
            lines_ang_vel[i].set_data(current_time, vel_data[:frame+1, i+3])
        
        # Return the list of artists that have changed
        return lines_lin_vel + lines_ang_vel

    # 5. Animate and Save
    print(f"[INFO] Encoding {num_frames} frames at {fps} FPS...")
    
    # blit=True only redraws the data lines, saving massive amounts of CPU time
    ani = FuncAnimation(fig, update, frames=num_frames, blit=True)
    
    # Save as mp4 using ffmpeg
    try:
        ani.save(filename, fps=fps, extra_args=['-vcodec', 'libx264'])
        print(f"[SUCCESS] Video saved to {filename}")
    except Exception as e:
        print(f"[ERROR] Failed to save video. Is ffmpeg installed? Error: {e}")
    finally:
        plt.close(fig) # Prevent the static figure from hanging open

def generate_offline_torques_video(time_data, left_arm_joint_torques_buff, right_arm_joint_torques_buff, filename="torque_simulation_metrics.mp4", fps=60):
    """
    Generates an mp4 video of the plot evolution after the simulation finishes.
    
    Args:
        time_data (list): List of time steps recorded during the simulation.
        target_vel_buff (torch.Tensor): Tensor of shape [num_envs, max_steps, 6].
        filename (str): Output video filename.
        fps (int): Frames per second for the output video.
    """
    print(f"[INFO] Preparing to generate animation: {filename}")
    
    # 1. Prepare the Data
    # Convert time_data to numpy array
    time_array = np.array(time_data)
    num_frames = len(time_array)
    
    if num_frames == 0:
        print("[ERROR] time_data is empty. Cannot generate animation.")
        return

    # Slice the buffer to match the actual number of recorded frames (in case of early termination)
    # Target environment 0 and move to CPU/Numpy
    left_arm_data = left_arm_joint_torques_buff[0, :num_frames, :].cpu().numpy()
    right_arm_data = right_arm_joint_torques_buff[0, :num_frames, :].cpu().numpy()


    # 2. Setup the Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.tight_layout(pad=4.0)

    lines_left_torque = []
    lines_right_torque = []

    for i in range(7):
        left_joint_torque, = ax1.plot([], [], label=f'Joint {i}')
        right_joint_torque, = ax2.plot([], [], label=f'Joint {i}')
        lines_left_torque.append(left_joint_torque)
        lines_right_torque.append(right_joint_torque)

    # 3. Configure Axes and Calculate Limits
    # FuncAnimation requires static limits to look good. We calculate min/max of the entire dataset.
    max_time = time_array[-1]
    ax1.set_xlim(0, max_time)
    ax2.set_xlim(0, max_time)

    # Find min and max for Y axes, add 10% padding so lines don't touch the edges
    left_min, left_max = left_arm_data.min(), left_arm_data.max()
    right_min, right_max = right_arm_data.min(), right_arm_data.max()
    
    pad_lin = max(0.1, (left_max - left_min) * 0.1)
    pad_ang = max(0.1, (right_max - right_min) * 0.1)

    ax1.set_ylim(left_min - pad_lin, left_max + pad_lin)
    ax2.set_ylim(right_min - pad_ang, right_max + pad_ang)

    # Formatting
    ax1.set_title('Left Arm Joint Torques')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Torque (Nm)')
    ax1.legend(loc='upper right')
    ax1.grid(True)

    ax2.set_title('Right Arm Joint Torques')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Torque (Nm)')
    ax2.legend(loc='upper right')
    ax2.grid(True)

    # 4. Define the Update Function
    def update(frame):
        # frame is an integer from 0 to num_frames - 1
        # We slice from 0 up to the current frame
        current_time = time_array[:frame+1]
        
        for i in range(7):
            # Extract only the 1D column corresponding to joint 'i'
            lines_left_torque[i].set_data(current_time, left_arm_data[:frame+1, i])
            lines_right_torque[i].set_data(current_time, right_arm_data[:frame+1, i])
        
        # Return the list of artists that have changed
        return lines_left_torque + lines_right_torque


    # 5. Animate and Save
    print(f"[INFO] Encoding {num_frames} frames at {fps} FPS...")
    
    # blit=True only redraws the data lines, saving massive amounts of CPU time
    ani = FuncAnimation(fig, update, frames=num_frames, blit=True)
    
    # Save as mp4 using ffmpeg
    try:
        ani.save(filename, fps=fps, extra_args=['-vcodec', 'libx264'])
        print(f"[SUCCESS] Video saved to {filename}")
    except Exception as e:
        print(f"[ERROR] Failed to save video. Is ffmpeg installed? Error: {e}")
    finally:
        plt.close(fig) # Prevent the static figure from hanging open

def generate_offline_propulsion_plot_video(time_data, thrust_buff, torque_buff, filename="propulsion_simulation_metrics.mp4", fps=60):
    """
    Generates an mp4 video of the plot evolution after the simulation finishes.
    
    Args:
        time_data (list): List of time steps recorded during the simulation.
        thrust_buff (torch.Tensor): Tensor of shape [num_envs, max_steps, 3] for thrust forces.
        torque_buff (torch.Tensor): Tensor of shape [num_envs, max_steps, 3] for reaction torques.
        filename (str): Output video filename.
        fps (int): Frames per second for the output video.
    """
    print(f"[INFO] Preparing to generate animation: {filename}")
    
    # 1. Prepare the Data
    # Convert time_data to numpy array
    time_array = np.array(time_data)
    num_frames = len(time_array)
    
    if num_frames == 0:
        print("[ERROR] time_data is empty. Cannot generate animation.")
        return

    # Slice the buffer to match the actual number of recorded frames
    # Target environment 0 and move to CPU/Numpy
    thrust_data = thrust_buff[0, :num_frames, :].cpu().numpy()
    torque_data = torque_buff[0, :num_frames, :].cpu().numpy()

    # 2. Setup the Figure
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8))
    fig.tight_layout(pad=4.0)

    colors = ['r', 'g', 'b']
    xyz_labels = ['X', 'Y', 'Z']
    rpy_labels = ['Roll', 'Pitch', 'Yaw']

    lines_thrust = []
    lines_torque = []

    for i in range(3):
        line_t, = ax1.plot([], [], color=colors[i], label=f'{xyz_labels[i]}')
        line_q, = ax2.plot([], [], color=colors[i], label=f'{rpy_labels[i]}')
        lines_thrust.append(line_t)
        lines_torque.append(line_q)

    # 3. Configure Axes and Calculate Limits
    # FuncAnimation requires static limits to look good. We calculate min/max of the entire dataset.
    max_time = time_array[-1]
    ax1.set_xlim(0, max_time)
    ax2.set_xlim(0, max_time)

    # Find min and max for both Y axes independently
    thrust_min, thrust_max = thrust_data.min(), thrust_data.max()
    torque_min, torque_max = torque_data.min(), torque_data.max()
    
    pad_thrust = max(0.1, (thrust_max - thrust_min) * 0.1)
    pad_torque = max(0.1, (torque_max - torque_min) * 0.1)

    ax1.set_ylim(thrust_min - pad_thrust, thrust_max + pad_thrust)
    ax2.set_ylim(torque_min - pad_torque, torque_max + pad_torque)

    # Formatting
    ax1.set_title('Thruster Forces')
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Force (N)')
    ax1.legend(loc='upper right')
    ax1.grid(True)

    ax2.set_title('Reaction Torques')
    ax2.set_xlabel('Time (s)')
    ax2.set_ylabel('Torque (Nm)')
    ax2.legend(loc='upper right')
    ax2.grid(True)

    # 4. Define the Update Function
    def update(frame):
        # frame is an integer from 0 to num_frames - 1
        current_time = time_array[:frame+1]
        
        for i in range(3):
            # Update both with index 'i' since both buffers are [N, 3] shape
            lines_thrust[i].set_data(current_time, thrust_data[:frame+1, i])
            lines_torque[i].set_data(current_time, torque_data[:frame+1, i])
        
        # Return the list of artists that have changed
        return lines_thrust + lines_torque

    # 5. Animate and Save
    print(f"[INFO] Encoding {num_frames} frames at {fps} FPS...")
    
    # blit=True only redraws the data lines, saving massive amounts of CPU time
    ani = FuncAnimation(fig, update, frames=num_frames, blit=True)
    
    # Save as mp4 using ffmpeg
    try:
        ani.save(filename, fps=fps, extra_args=['-vcodec', 'libx264'])
        print(f"[SUCCESS] Video saved to {filename}")
    except Exception as e:
        print(f"[ERROR] Failed to save video. Is ffmpeg installed? Error: {e}")
    finally:
        plt.close(fig) # Prevent the static figure from hanging open

def plot_3d_trajectory(pos_buff, title="3D Position Trajectory", dt=0.02):
    """
    Plots the 3D spatial trajectory of an object over time.
    
    Args:
        pos_buff (torch.Tensor): Position buffer of shape [max_steps, 3] for a single env.
        title (str): Title of the plot.
        dt (float): Time step duration.
    """
    # Matplotlib 3D plotting requires this specific projection parameter
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # Extract X, Y, Z data and move to CPU/Numpy
    x = pos_buff[:, 0].cpu().numpy()
    y = pos_buff[:, 1].cpu().numpy()
    z = pos_buff[:, 2].cpu().numpy()
    
    # Plot the continuous trajectory line
    ax.plot(x, y, z, label='Trajectory', color='#1f77b4', linewidth=2, alpha=0.8)
    
    # Mark the start point (Green Circle) and end point (Red X)
    ax.scatter(x[0], y[0], z[0], color='green', s=100, label='Start', marker='o', zorder=5)
    ax.scatter(x[-1], y[-1], z[-1], color='red', s=100, label='End', marker='X', zorder=5)
    
    # Set labels and title
    ax.set_title(title)
    ax.set_xlabel("X Position (m)", labelpad=10)
    ax.set_ylabel("Y Position (m)", labelpad=10)
    ax.set_zlabel("Z Position (m)", labelpad=10)
    
    # Make the grid lines less intrusive
    ax.xaxis._axinfo["grid"].update({"color": "lightgray", "linestyle": ":"})
    ax.yaxis._axinfo["grid"].update({"color": "lightgray", "linestyle": ":"})
    ax.zaxis._axinfo["grid"].update({"color": "lightgray", "linestyle": ":"})

    ax.legend()
    plt.tight_layout()
    plt.show()

@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    # env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "test_" + str(args_cli.checkpoint)),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlCatVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "CaTOnPolicyRunner":
        runner = CaTOnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # Remove curriculum for testing
    env.unwrapped.max_curriculum_steps = 1

    # reset environment
    obs = env.get_observations()
    timestep = 0

    # Buffers for logging
    time_data = []
    target_pos_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 3)) #
    target_rot_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 3)) #
    target_vel_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 6))  # [num_envs, max_episode_length, [linear_vel, angular_vel]]
    base_vel_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 6)) # [num_envs, max_episode_length, [linear_vel, angular_vel
    thruster_cmd_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 3)) # [num_envs, max_episode_length, 3] for logging thruster commands
    torque_cmd_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 3)) # [num_envs, max_episode_length, 3] for logging torque commands
    left_ee_wrist_wrench_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 6)) #
    right_ee_wrist_wrench_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 6)) #
    left_arm_joint_torques_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 7)) #
    right_arm_joint_torques_buff = torch.zeros((env.num_envs, env.unwrapped.max_episode_length, 7)) #


    # Dict for constraint logging
    constraint_violations = {}

    # Get max steps info
    max_episode_steps = env_cfg.episode_length_s // dt
    print(f"[INFO] Max episode steps: {max_episode_steps}")

    # Retrieve masses of this run
    masses = env.unwrapped._target.root_physx_view.get_masses()

    # simulate environment
    while simulation_app.is_running():
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, dones, _ = env.step(actions)
            # reset recurrent states for episodes that have terminated
            policy_nn.reset(dones)

            # Store time step data
            time_data.append(timestep * dt)

            # Data logging for debugging and analysis
            target_pos_buff[:, timestep, :] = env.unwrapped._target.data.root_link_pose_w[:, :3]
            target_euler_x, target_euler_y, target_euler_z = euler_xyz_from_quat(env.unwrapped._target.data.root_link_pose_w[:, 3:])
            target_rot_euler = torch.stack((target_euler_x, target_euler_y, target_euler_z), dim=-1)
            target_rot_buff[:, timestep, :] = target_rot_euler
            target_vel_buff[:, timestep, :3] = env.unwrapped._target.data.root_link_vel_w[:, :3]
            target_vel_buff[:, timestep, 3:] = env.unwrapped._target.data.root_link_vel_w[:, 3:]
            base_vel_buff[:, timestep, :3] = env.unwrapped._robot.data.root_link_vel_w[:, :3]
            base_vel_buff[:, timestep, 3:] = env.unwrapped._robot.data.root_link_vel_w[:, 3:]

            thruster_cmd_buff[:, timestep, :] = env.unwrapped._applied_thruster_forces[:, 0, :]     # Assuming last 6 actions are for thrusters and torques
            torque_cmd_buff[:, timestep, :] = env.unwrapped._applied_reaction_torques[:, 0, :]

            # Retrieve ee wrench
            # 1. Retrieve the incoming joint wrench for the end-effector bodies
            # Shape: [num_envs, 6] -> (Fx, Fy, Fz, Tx, Ty, Tz in Parent Local Frame)
            left_ee_wrist_wrench_buff[:, timestep, :] = env.unwrapped._robot.data.body_incoming_joint_wrench_b[:, env.unwrapped._left_ee_tool_id, :].squeeze()
            right_ee_wrist_wrench_buff[:, timestep, :] = env.unwrapped._robot.data.body_incoming_joint_wrench_b[:, env.unwrapped._right_ee_tool_id, :].squeeze()


            # Retrieve joint torques 
            left_arm_joint_torques_buff[:, timestep, :] = env.unwrapped._robot.data.applied_torque[:, env.unwrapped._left_arm_joint_ids]
            right_arm_joint_torques_buff[:, timestep, :] = env.unwrapped._robot.data.applied_torque[:, env.unwrapped._right_arm_joint_ids]

            # Constraint violation analysis
            raw_constraints = env.unwrapped.constraint_manager.cat.raw_constraints
            # accumulate constraint violations
            for name in env.unwrapped.constraint_manager.cat.get_names():
                if name not in constraint_violations:
                    constraint_violations[name] = torch.zeros_like(raw_constraints[name])
                else:
                    constraint_violations[name] += (env.unwrapped.constraint_manager.cat.raw_constraints[name] > 0).float()

            timestep += 1
            print(f"[INFO] Timestep: {timestep} / {env.unwrapped.max_episode_length}", end="\r")

        # Print constraint information if episode ends
        if timestep >= env.unwrapped.max_episode_length - 1:
            print(f"[INFO] Episode finished after {timestep} steps. Resetting environment.")
            # -- Compute constraint violation statistics --
            print(f"[INFO] Constraint Violations over the Episode:")
            for name in env.unwrapped.constraint_manager.cat.get_names():
                total_constraint_violations = constraint_violations[name].mean(dim=1)
                mean_constraint_violations_per_env = torch.mean(total_constraint_violations)
                mean_constraint_violations_per_env_per_step = mean_constraint_violations_per_env / max_episode_steps
                print(f"        - {name}:")
                print(f"          Mean Violations per Env: {mean_constraint_violations_per_env.cpu().numpy():.2f}, Mean Violations per Env per Step: {mean_constraint_violations_per_env_per_step.cpu().numpy():.2f}")
                print(f"          Percentage of time steps with violations per env: {mean_constraint_violations_per_env_per_step.cpu().numpy() * 100.0:.2f}%")
            break
        
        if args_cli.video:
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # Plot data for debugging and analysis after episode completion
    if args_cli.plot_metrics:

        if env.num_envs == 1:
            print("Init Vel: Linear: {}, Angular: {}", torch.norm(env.unwrapped.target_init_vel[:, :3], dim=-1), torch.norm(env.unwrapped.target_init_vel[:, 3:], dim=-1))
            plot_3d_trajectory(target_pos_buff[0, :, :], title="Target Satellite - Position Evolution")
            plot_pose(target_pos_buff[0, :, :], target_rot_buff[0, :, :], title="Target Satellite")
            plot_velocity(target_vel_buff[0, :, :], title="Target Satellite", ylim=None)
            plot_velocity(base_vel_buff[0, :, :], title="Chaser Robot", ylim=None)
            plot_ee_wrist_wrench(left_ee_wrist_wrench_buff[0, :, :], "Left EE Wrist")
            plot_ee_wrist_wrench(right_ee_wrist_wrench_buff[0, :, :], "Right EE Wrist")
            plot_joint_torques(left_arm_joint_torques_buff[0, :], right_arm_joint_torques_buff[0, :])
            plot_base_forces(thruster_cmd_buff[0, :, :], torque_cmd_buff[0, :, :])
            
            # Record animation of target velocity evolution
            generate_offline_plot_video(time_data, target_vel_buff, filename="target_velocity_evolution.mp4")
            generate_offline_torques_video(time_data, left_arm_joint_torques_buff, right_arm_joint_torques_buff, filename="joint_torques_evolution.mp4")
            generate_offline_propulsion_plot_video(time_data, thruster_cmd_buff, torque_cmd_buff, filename="propulsion_evolution.mp4")

        
        mean_target_lin_vel_error = torch.mean(torch.norm(target_vel_buff[:, -5, :3], dim=-1), dim=0)
        std_target_lin_vel_error = torch.std(torch.norm(target_vel_buff[:, -5, :3], dim=-1), dim=0)
        mean_target_ang_vel_error = torch.mean(torch.norm(target_vel_buff[:, -5, 3:], dim=-1), dim=0)
        std_target_ang_vel_error = torch.std(torch.norm(target_vel_buff[:, -5, 3:], dim=-1), dim=0)
        print(f"Mean target linear velocity error: {mean_target_lin_vel_error} +- {std_target_lin_vel_error}")
        print(f"Mean target angular velocity error: {mean_target_ang_vel_error} +- {std_target_ang_vel_error}")

        # Plot scatter plot of mass VS errors
        plot_monte_carlo_results(torch.norm(target_vel_buff[:, -5, :3], dim=-1), torch.norm(target_vel_buff[:, -5, 3:], dim=-1), masses,
                                     lin_limit=0.01, ang_limit=0.02)
        plot_ecdf_results(torch.norm(target_vel_buff[:, -5, :3], dim=-1), torch.norm(target_vel_buff[:, -5, 3:], dim=-1), lin_limit=0.01, ang_limit=0.02)

        mean_base_lin_vel_error = torch.mean(torch.norm(base_vel_buff[:, -5, :3], dim=-1), dim=0)
        std_base_lin_vel_error = torch.std(torch.norm(base_vel_buff[:, -5, :3], dim=-1), dim=0)
        mean_base_ang_vel_error = torch.mean(torch.norm(base_vel_buff[:, -5, 3:], dim=-1), dim=0)
        std_base_ang_vel_error = torch.std(torch.norm(base_vel_buff[:, -5, 3:], dim=-1), dim=0)
        print(f"Mean base linear velocity error: {mean_base_lin_vel_error} +- {std_base_lin_vel_error}")
        print(f"Mean base angular velocity error: {mean_base_ang_vel_error} +- {std_base_ang_vel_error}")   
    
    
    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()