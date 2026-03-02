# Test code to load J-Anne's RFA xArm6 in MuJoCo's interactive viewer

from pathlib import Path
import time

import mujoco
import mujoco.viewer
import numpy as np
from loop_rate_limiters import RateLimiter

import mink

# IK parameters
SOLVER = "daqp"
POS_THRESHOLD = 1e-3
ORI_THRESHOLD = 1e-3
MAX_ITERS = 10 


def converge_ik(
    configuration, tasks, dt, solver, constraints, pos_threshold, ori_threshold, max_iters, limits=None
):
    """Runs up to 'max_iters' of IK steps. Returns True if position and orientation
    are below thresholds, otherwise False."""
    for i in range(max_iters):
        vel = mink.solve_ik(configuration, tasks, dt, solver, damping=1e-3, limits=limits, constraints=constraints)
        configuration.integrate_inplace(vel, dt)

        # Check the first FrameTask (scooping_task).
        err = tasks[0].compute_error(configuration)
        pos_achieved = np.linalg.norm(err[:3]) <= pos_threshold
        ori_achieved = np.linalg.norm(err[3:]) <= ori_threshold

        if pos_achieved and ori_achieved:
            # print("Both position and orientation are below thresholds")
            return True
        print(f"IK step {i+1}/{max_iters} error norm: pos={np.linalg.norm(err[:3]):.6f}, ori={np.linalg.norm(err[3:]):.6f}")
    return False

def main():
    # Path to the xArm6 with spoon XML files
    xml_path_sim = Path(__file__).parent.parent / "feeding_mujoco" / "feeding_mujoco" / "feeding_mujoco_library" / "models" / "xarm6_with_spoon.xml"
    xml_path_ik = Path(__file__).parent.parent / "feeding_mujoco" / "feeding_mujoco" / "feeding_mujoco_library" / "models" / "xarm6_with_spoon_no_particles.xml"
    
    # Load BOTH models:
    # 1. IK model (no particles) - for fast IK computation
    # 2. Simulation model (with particles) - for physics and visualization
    model_ik = mujoco.MjModel.from_xml_path(str(xml_path_ik))
    model_sim = mujoco.MjModel.from_xml_path(str(xml_path_sim))
    data_sim = mujoco.MjData(model_sim)
    
    print(f"IK model loaded from: {xml_path_ik}")
    print(f"  Number of joints: {model_ik.njnt}")
    print(f"  Number of bodies: {model_ik.nbody}")
    print(f"Simulation model loaded from: {xml_path_sim}")
    print(f"  Number of joints: {model_sim.njnt}")
    print(f"  Number of bodies: {model_sim.nbody}")
    
    # Load cartesian space trajectory from CSV
    traj_csv_path = Path(__file__).parent.parent / "feeding_mujoco" / "feeding_mujoco" / "feeding_mujoco_library" / "data" / "scooping_6_may_1_cart_space_smoothed.csv"
    cartesian_trajectory = np.loadtxt(traj_csv_path, delimiter=',')
    print(f"Loaded trajectory with {cartesian_trajectory.shape[0]} timesteps, {cartesian_trajectory.shape[1]} dimensions")
    
    # Create configuration using IK model (fast, no particles)
    configuration = mink.Configuration(model_ik)

    tasks = [
        scooping_task := mink.FrameTask(
            frame_name="spoon_frame",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            lm_damping=1.0
        ),
        posture_task := mink.PostureTask(model_ik, cost=1e-2),
        dof_freezing_task := mink.DofFreezingTask(
            model=model_ik,
            dof_indices=list(range(7, model_ik.njnt)) # Freeze all joints beyond the first 7 (xArm6 has 6 joints + 1 gripper base)
        )   
    ]

    # Enable collision avoidance between spoon and container
    collision_pairs = [
        (["spoon_handle", "spoon_1", "spoon_2", "spoon_3", "spoon_4", "spoon_5", 
          "spoon_6", "spoon_7", "spoon_8", "spoon_9", "spoon_10", "spoon_11", 
          "spoon_12", "spoon_13", "spoon_14"], 
         ["+x", "-x", "+y", "-y", "bottom", "table1_geom"]),
    ]

    limits = [
        mink.ConfigurationLimit(model=model_ik),
        mink.CollisionAvoidanceLimit(model=model_ik, geom_pairs=collision_pairs),
    ]

    constraints = [dof_freezing_task]

    # Launch the interactive viewer with SIMULATION model
    with mujoco.viewer.launch_passive(
        model=model_sim, data=data_sim, show_left_ui=True, show_right_ui=True
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model_sim, viewer.cam)
        
        # Initialize to the perception keyframe (simulation model)
        mujoco.mj_resetDataKeyframe(model_sim, data_sim, model_sim.key("perception").id)
        # Copy only robot joint positions to IK configuration (first 12 joints) (gripper has 6 joints)
        configuration.update(data_sim.qpos[:12])
        posture_task.set_target_from_configuration(configuration)
        mujoco.mj_forward(model_sim, data_sim)

        # Trajectory timing parameters
        traj_dt = 1.0 / 250.0  # Trajectory was recorded at 250 Hz (0.004 seconds per waypoint)
        traj_timer = 0.0
        current_waypoint_index = 0
        
        # Set initial target from first waypoint
        initial_waypoint = cartesian_trajectory[0]
        initial_position = initial_waypoint[:3]
        initial_quaternion_wxyz = initial_waypoint[3:]
        initial_target_T_wt = mink.SE3.from_rotation_and_translation(
            mink.SO3(initial_quaternion_wxyz), initial_position
        )
        print(f"Initial target position: {initial_position}")
        print(f"Initial target orientation (quaternion wxyz): {initial_quaternion_wxyz}")
        print(f"Initial target SE3:\n{initial_target_T_wt}")

        scooping_task.set_target(initial_target_T_wt)
        print(f"Set initial target from waypoint 0")

        # Start timing the simulation
        sim_start_time = time.time()
        
        rate = RateLimiter(frequency=250.0, warn=False)
        while viewer.is_running():
            # Update trajectory timer
            traj_timer += rate.dt
            
            # Calculate which waypoint we should be targeting based on elapsed time
            target_waypoint_index = int(traj_timer / traj_dt)
            
            # Check if we've finished the trajectory
            if target_waypoint_index >= len(cartesian_trajectory):
                # Calculate simulation performance metrics
                sim_elapsed_time = time.time() - sim_start_time
                num_waypoints = len(cartesian_trajectory)
                expected_time = num_waypoints * traj_dt
                speed_ratio = expected_time / sim_elapsed_time
                
                print("\n" + "="*60)
                print("TRAJECTORY COMPLETE - Performance Analysis")
                print("="*60)
                print(f"Total waypoints executed: {num_waypoints}")
                print(f"Simulation time (wall clock): {sim_elapsed_time:.2f} seconds")
                print(f"Expected trajectory time: {expected_time:.2f} seconds")
                print(f"Speed ratio (expected/actual): {speed_ratio:.2f}x")
                if speed_ratio < 1.0:
                    print(f"⚠️  Simulation is {1.0/speed_ratio:.2f}x SLOWER than real-time")
                else:
                    print(f"✓ Simulation is {speed_ratio:.2f}x FASTER than real-time")
                print(f"\nIK Parameters: MAX_ITERS={MAX_ITERS}, POS_THRESH={POS_THRESHOLD}, ORI_THRESH={ORI_THRESHOLD}")
                print(f"Trajectory playback rate: {1.0/traj_dt:.0f} Hz")
                print("="*60)
                break
            
            # Only update target when we move to a new waypoint
            if target_waypoint_index != current_waypoint_index:
                current_waypoint_index = target_waypoint_index
                waypoint = cartesian_trajectory[current_waypoint_index]
                position = waypoint[:3]
                quaternion_wxyz = waypoint[3:]

                # Create SE3 transform for the target
                target_T_wt = mink.SE3.from_rotation_and_translation(
                    mink.SO3(quaternion_wxyz), position
                )
                
                # Set target for the scooping task
                scooping_task.set_target(target_T_wt)
                # print(f"Moving to waypoint {current_waypoint_index}/{len(cartesian_trajectory)}")

            # Solve IK on clean model (no particles - FAST!)
            converge_ik(
                configuration,
                tasks,
                rate.dt,
                SOLVER,
                constraints,
                POS_THRESHOLD,
                ORI_THRESHOLD,
                MAX_ITERS,
                limits=limits,
            )

            # Apply IK solution to simulation model robot controllers
            data_sim.ctrl = configuration.q[:7]
            
            # Run physics on full model (with particles)
            mujoco.mj_step(model_sim, data_sim)
            viewer.sync()
            rate.sleep()
    

        # # Get the target end-effector pose from the pre_acquisition keyframe
        # # First, temporarily set the robot to pre_acquisition to get the EE pose
        # temp_data = mujoco.MjData(model)
        # mujoco.mj_resetDataKeyframe(model, temp_data, model.key("pre_acquisition").id)
        # mujoco.mj_forward(model, temp_data)
        
        # # Extract the spoon_mid site pose at pre_acquisition configuration
        # site_id = model.site("spoon_mid").id
        # site_pos = temp_data.site_xpos[site_id].copy()
        # print(f"Pre-acquisition spoon_mid position: {site_pos}")
        # site_mat = temp_data.site_xmat[site_id].reshape(3, 3)
        # print(f"Pre-acquisition spoon_mid orientation (rotation matrix):\n{site_mat}")
        
        # # Convert rotation matrix to quaternion and create SE3 transform
        # site_quat_wxyz = mink.SO3.from_matrix(site_mat).wxyz
        # print(f"Pre-acquisition spoon_mid orientation (quaternion wxyz): {site_quat_wxyz}")
        # pre_acquisition_T_wt = mink.SE3.from_rotation_and_translation(
        #     mink.SO3(site_quat_wxyz), site_pos
        # )
        # print(f"Pre-acquisition spoon_mid SE3:\n{pre_acquisition_T_wt}")
        
        # # Set target for the scooping task
        # pre_acqusition_task.set_target(pre_acquisition_T_wt)

        # rate = RateLimiter(frequency=200.0, warn=False)
        # while viewer.is_running():
        #     # Solve IK to reach the static target
        #     converge_ik(
        #         configuration,
        #         tasks,
        #         rate.dt,
        #         SOLVER,
        #         POS_THRESHOLD,
        #         ORI_THRESHOLD,
        #         MAX_ITERS,
        #         limits=limits,
        #     )

        #     # CRITICAL: Send the IK solution to the robot controllers
        #     data.ctrl = configuration.q[:7]  # xArm6 has 6 joints
            
        #     mujoco.mj_step(model, data)
        #     viewer.sync()
        #     rate.sleep()

if __name__ == "__main__":
    main()

