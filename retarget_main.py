# Sample script from Vas on how to use MINK properly
# retarget_main.py  
# Robust marker-based motion retargeting system
# Main execution script with comprehensive error handling

from __future__ import annotations

import sys
import os
import re
import time
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any

import mujoco as mj
import mink
from scipy.spatial.transform import Rotation as R

# Import configuration
try:
    from config.humanoid.h1_config import *
except ImportError:
    print("Error: config.py not found. Please ensure config.py is in the same directory.")
    sys.exit(1)

# Import motion processing utilities
try:
    from motion_retargeting.diff_biomech.diff_biomech import (
        process_csv_with_biomechanics, process_c3d_with_biomechanics
    )
except ImportError:
    try:
        from motion_retargeting.diff_biomech.diff_biomech import (
            process_csv_with_biomechanics, process_c3d_with_biomechanics
        )
    except ImportError:
        print("Error: Cannot import biomech processing functions")
        sys.exit(1)

ROUND_2 = False  # Whether to use the second round of retargeting

class MarkerRetargeter:
    """Advanced marker-based motion retargeting system"""
    
    def __init__(self, marker_names: List[str]) -> None:
        """Initialize the retargeting system"""
        self.verbose = DEBUG["verbose"]
        self._log("Initializing MarkerRetargeter...")
        self.marker_names = marker_names

        # Load config file
        with open(MODELS["json_config"]) as f:
            ik_config = json.load(f)

        # used for retargeting
        self.ik_match_table1 = ik_config["ik_match_table1"]
        self.ik_match_table2 = ik_config["ik_match_table2"]
        self.human_root_name = ik_config["human_root_name"]
        self.robot_root_name = ik_config["robot_root_name"]
        self.use_ik_match_table1 = ik_config["use_ik_match_table1"]
        self.use_ik_match_table2 = ik_config["use_ik_match_table2"]
        self.human_scale_table = ik_config["human_scale_table"]
        self.ground = ik_config["ground_height"] * np.array([0, 0, 1])        

        self.pos_offsets1 = {}
        self.rot_offsets1 = {}
        self.pos_offsets2 = {}
        self.rot_offsets2 = {}
        
        self.ground_offset = -0.025 #G1 ground_offset = 0.0
        
        # Load and validate models
        self._load_models()
        self._setup_body_mappings()


        
        # Initialize IK systems
        self._setup_human_ik()
        self._setup_robot_ik()
        
        #Rotational offsets
        #Set to keyframe pose
        mj.mj_resetDataKeyframe(self.human_model, self.human_data, 0)
        mj.mj_forward(self.human_model, self.human_data)

        quat_log_path = "outputs/log_quat.txt"
        with open(quat_log_path, "w") as f:
            for human_body in self.valid_body_mapping.keys():
                human_body_id = self.human_bodies[human_body]
                quat = self.human_data.xquat[human_body_id].copy()  # (w,x,y,z)
                robot_body = self.valid_body_mapping[human_body]
                robot_body_id = self.robot_bodies[robot_body]
                robot_body_quat = self.robot_data.xquat[robot_body_id]  # (w,x,y,z)
                offset_quat, offset_matrix, offset_euler = self._compute_rotational_offset(quat, robot_body_quat, mujoco_format=True)
                
                #write quat to text
                f.write(f"{human_body} to {robot_body} offset quat (x,y,z,w): {offset_quat}\n") 
        
        mj.mj_resetDataKeyframe(self.human_model, self.human_data, 1)
        mj.mj_forward(self.human_model, self.human_data)

        self._log("MarkerRetargeter initialized successfully")
    
    def _log(self, message: str):
        """Logging utility"""
        if self.verbose:
            print(f"[MarkerRetargeter] {message}")
    
    def _load_models(self):
        """Load human and robot models with validation"""
        try:
            if not os.path.exists(MODELS["human"]):
                raise FileNotFoundError(f"Human model not found: {MODELS['human']}")
            if not os.path.exists(MODELS["robot"]):
                raise FileNotFoundError(f"Robot model not found: {MODELS['robot']}")
            
            self._log(f"Loading human model: {MODELS['human']}")
            self.human_model = mj.MjModel.from_xml_path(MODELS["human"])
            self.human_data = mj.MjData(self.human_model)
            
            self._log(f"Loading robot model: {MODELS['robot']}")
            self.robot_model = mj.MjModel.from_xml_path(MODELS["robot"])
            self.robot_data = mj.MjData(self.robot_model)
            
            # Disable physics for IK
            self._prepare_models_for_ik()
            
        except Exception as e:
            self._log(f"Error loading models: {e}")
            raise
    
    def _prepare_models_for_ik(self):
        """Prepare models for inverse kinematics"""
        # Disable contacts and gravity
        # self.human_model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        # self.human_model.opt.gravity[:] = 0.0
        # self.robot_model.opt.disableflags |= mj.mjtDisableBit.mjDSBL_CONTACT
        # self.robot_model.opt.gravity[:] = 0.0
        
        # Initialize kinematics
        mj.mj_forward(self.human_model, self.human_data)
        mj.mj_forward(self.robot_model, self.robot_data)
    
    def _setup_body_mappings(self):
        """Build body name to ID mappings for both models"""
        self.human_bodies = {}
        self.robot_bodies = {}
        
        # Human body mapping
        for i in range(self.human_model.nbody):
            name = mj.mj_id2name(self.human_model, mj.mjtObj.mjOBJ_BODY, i)
            if name:
                self.human_bodies[name] = i
        
        # Robot body mapping  
        for i in range(self.robot_model.nbody):
            name = mj.mj_id2name(self.robot_model, mj.mjtObj.mjOBJ_BODY, i)
            if name:
                self.robot_bodies[name] = i
        
        # Validate mapping
        valid_pairs = []
        for human_body, robot_body in HUMAN_ROBOT_MAPPING.items():
            if human_body in self.human_bodies and robot_body in self.robot_bodies:
                valid_pairs.append((human_body, robot_body))
        
        # import ipdb; ipdb.set_trace()
        self.valid_body_mapping = dict(valid_pairs)
        self._log(f"Found {len(self.valid_body_mapping)} valid body pairs")
        
        if len(self.valid_body_mapping) == 0:
            self._log("Warning: No valid body mappings found!")
            # Print available bodies for debugging
            self._log(f"Human bodies: {list(self.human_bodies.keys())[:10]}...")
            self._log(f"Robot bodies: {list(self.robot_bodies.keys())[:10]}...")
    
    def _setup_human_ik(self):
        """Setup human model IK configuration"""
        # Solve human IK iteratively
        self.human_limits = [mink.ConfigurationLimit(self.human_model)]
        self.human_tasks = []
        self.human_sites = self.resolve_markers(self.marker_names)
        self.human_config = mink.Configuration(self.human_model)
        


        for site_name, site_id in self.human_sites.items():
            task = mink.FrameTask(
                frame_name=site_name,
                frame_type="site",
                position_cost=2.0,  # High weight for marker fitting
                orientation_cost=0.0,  # Markers only provide position
                lm_damping=1.0
            )
            self.human_tasks.append(task)
        
        self._log(f"Human model has {len(self.human_sites)} sites")
    
    def _setup_robot_ik(self):
        """Setup robot model IK configuration"""  
                
        # IK constraints
        self.robot_limits = [mink.ConfigurationLimit(self.robot_model)]
        # TODO: VELOCITY LIMITS?
        

        self.robot_config = mink.Configuration(self.robot_model)
        self.robot_tasks = []
        self.active_robot_tasks = []

        self.robot_tasks2 = []
        self.active_robot_tasks2 = []

        # Create IK tasks for valid body mappings
        for human_body, robot_body in self.valid_body_mapping.items():
            # import ipdb; ipdb.set_trace()
            body_name, pos_weight, rot_weight, pos_offset, rot_offset = self.ik_match_table1[robot_body]
            # Get weights for this body part
            # weights = BODY_WEIGHTS.get(human_body, BODY_WEIGHTS["default"])
            
            task = mink.FrameTask(
                frame_name=robot_body,
                frame_type="body",
                position_cost=pos_weight, #weights["position"],
                orientation_cost= rot_weight, #weights["orientation"],
                lm_damping=1.0
            )
            
            self.robot_tasks.append((human_body, robot_body, task))
            self.active_robot_tasks.append(task)

            self.pos_offsets1[human_body] = np.array(pos_offset) - self.ground

            self.rot_offsets1[body_name] = R.from_quat(
                    rot_offset, scalar_first=True
                )
            
            if ROUND_2 == True:
                body_name, pos_weight, rot_weight, pos_offset, rot_offset = self.ik_match_table2[robot_body]
                
                task = mink.FrameTask(
                    frame_name=robot_body,
                    frame_type="body",
                    position_cost=pos_weight, #weights["position"],
                    orientation_cost= rot_weight, #weights["orientation"],
                    lm_damping=1.0
                )
                
                self.robot_tasks2.append((human_body, robot_body, task))
                self.active_robot_tasks2.append(task)

                self.pos_offsets2[human_body] = np.array(pos_offset) - self.ground

                self.rot_offsets2[body_name] = R.from_quat(
                        rot_offset, scalar_first=True
                    )

        
        self._log(f"Created {len(self.robot_tasks)} robot IK tasks")
    
    def _compute_rotational_offset(self, quat1: np.ndarray, quat2: np.ndarray, mujoco_format=True) -> Tuple[np.ndarray, np.ndarray, np.ndarray]                                                                              :
        """
        Compute rotational offset from body1 to body2
        
        Args:
            quat1: Quaternion of body 1 [w,x,y,z] (MuJoCo) or [x,y,z,w] (SciPy)
            quat2: Quaternion of body 2 [w,x,y,z] (MuJoCo) or [x,y,z,w] (SciPy)  
            mujoco_format: True if quaternions are in MuJoCo format [w,x,y,z]
        
        Returns:
            offset_quat: Rotational offset quaternion
            offset_matrix: Rotation matrix representation
            offset_euler: Euler angles (degrees)
        """
        
        # Convert MuJoCo format [w,x,y,z] to SciPy format [x,y,z,w]
        if mujoco_format:
            quat1_scipy = quat1[[1,2,3,0]]  # [x,y,z,w]
            quat2_scipy = quat2[[1,2,3,0]]  # [x,y,z,w]
        else:
            quat1_scipy = quat1
            quat2_scipy = quat2
        
        # Create rotation objects
        rot1 = R.from_quat(quat1_scipy)
        rot2 = R.from_quat(quat2_scipy)
        
        # Compute relative rotation: rot2 * rot1^(-1)
        rot_offset = rot2 * rot1.inv()
        
        # Get different representations
        offset_quat = rot_offset.as_quat()  # [x,y,z,w] format
        offset_matrix = rot_offset.as_matrix()
        offset_euler = rot_offset.as_euler('xyz', degrees=True)
        
        return offset_quat, offset_matrix, offset_euler

    def resolve_markers(self, marker_names: List[str]) -> Dict[str, int]:
        """Resolve marker names to indices using patterns"""
        resolved = {}
        
        # for marker_key, patterns in MARKER_PATTERNS.items():
        #     for pattern in patterns:
        #         for i, name in enumerate(marker_names):
        #             if re.search(pattern, name, re.IGNORECASE):
        #                 # resolved[marker_key] = i
        #                 resolved[name] = i # Map actual marker name to index
        #                 break
        #         # if marker_key in resolved:
        #         if name in resolved:
        #             break
        for i, name in enumerate(marker_names):
            resolved[name] = i
        # import ipdb; ipdb.set_trace()
        self._log(f"Resolved {len(resolved)} markers from {len(marker_names)} total")
        return resolved
    
    def fit_human_to_markers(self, markers: np.ndarray, marker_indices: Dict[str, int]) -> np.ndarray:
        """Fit human model to marker positions using IK"""
        
        
        # Create marker fitting tasks
        for marker_key, marker_idx in marker_indices.items():

            task = self.human_tasks[marker_idx]
            # # Try different site name variations
            # possible_sites = [
            #     f"{marker_key.lower()}_site",
            #     f"{marker_key.lower()}_marker",
            #     marker_key
            # ]
            
            # # import ipdb; ipdb.set_trace()
            # site_id = None
            # for site_name in possible_sites:
            #     try:
            #         site_id = mj.mj_name2id(self.human_model, mj.mjtObj.mjOBJ_SITE, site_name)
            #         if site_id >= 0:
            #             break
            #     except:
                    # continue
            
            # if site_id is not None and site_id >= 0:
                
                # Set target position
            target_pos = markers[marker_idx]
            task.set_target(mink.SE3.from_rotation_and_translation(
                mink.SO3.identity(), target_pos
            ))
                # human_tasks.append(task)
        
        if not self.human_tasks:
            self._log("Warning: No marker-site pairs found, using default pose")
            return self.human_data.qpos.copy()
        
        
        
        curr_error = np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.human_config) for task in self.human_tasks]
            )
        )
        dt = self.human_config.model.opt.timestep 
        velocity = mink.solve_ik(
            self.human_config, self.human_tasks, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.human_limits
        )
        self.human_config.integrate_inplace(velocity, dt)
        next_error = np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.human_config) for task in self.human_tasks]
            )
        )

        num_iter = 0

        while curr_error - next_error > IK_PARAMS["convergence_threshold"] and num_iter < IK_PARAMS["max_iter"]:
            curr_error = next_error
            dt = self.human_config.model.opt.timestep
            velocity = mink.solve_ik(
                self.human_config, self.human_tasks, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.human_limits
            )
            self.human_config.integrate_inplace(velocity, dt)
            next_error = np.linalg.norm(np.concatenate([task.compute_error(self.human_config) for task in self.human_tasks]))
            num_iter += 1
        
        best_qpos = self.human_config.data.qpos.copy()

        # best_error = float('inf')
        # best_qpos = self.human_config.data.qpos.copy()
        
        # for iteration in range(IK_PARAMS["max_iter"]):
        #     dt = self.human_config.model.opt.timestep #IK_PARAMS["dt"]
        #     velocity = mink.solve_ik(
        #         self.human_config, 
        #         human_tasks, 
        #         dt, 
        #         IK_PARAMS["solver"], 
        #         IK_PARAMS["damping"], 
        #         human_limits
        #     )
            
        #     self.human_config.integrate_inplace(velocity, dt)
            
        #     # Calculate error
        #     errors = [task.compute_error(self.human_config) for task in human_tasks]
        #     total_error = np.linalg.norm(np.concatenate(errors)) if errors else 0.0
            
        #     if total_error < best_error:
        #         best_error = total_error
        #         best_qpos = self.human_config.data.qpos.copy()
            
        #     # Check convergence
        #     if total_error < IK_PARAMS["convergence_threshold"]:
        #         if DEBUG["log_convergence"]:
        #             self._log(f"Human IK converged in {iteration+1} iterations, error: {total_error:.6f}")
        #         break
        
        return best_qpos
    
    def extract_human_poses(self, human_qpos: np.ndarray) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """Extract body poses from fitted human model"""
        # Update human state
        self.human_data.qpos[:] = human_qpos
        mj.mj_forward(self.human_model, self.human_data)
        
        # Extract poses for mapped bodies
        poses = {}
        for human_body in self.valid_body_mapping.keys():
            if human_body in self.human_bodies:
                body_id = self.human_bodies[human_body]
                pos = self.human_data.xpos[body_id].copy()
                quat = self.human_data.xquat[body_id].copy()  # (w,x,y,z)
                poses[human_body] = (pos, quat)
        
        return poses
    
    def retarget_to_robot(self, human_poses: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
        """Retarget human poses to robot using IK"""
        # Set targets for robot tasks
        # active_robot_tasks = []
        human_poses = self.to_numpy(human_poses)
        human_poses = self.scale_human_data(human_poses, self.human_root_name, self.human_scale_table)
        human_poses = self.offset_human_data(human_poses, pos_offsets=self.pos_offsets1, rot_offsets=self.rot_offsets1)
        human_poses = self.apply_ground_offset(human_poses)

        for human_body, robot_body, task in self.robot_tasks:
            if human_body in human_poses:
                pos, quat = human_poses[human_body]

                # Convert quaternion to rotation matrix
                # rot_matrix = R.from_quat(quat[[1,2,3,0]], scalar_first=False).as_matrix()
                so3 = mink.SO3(quat)
                
                # Set IK target
                target = mink.SE3.from_rotation_and_translation(so3, pos)
                task.set_target(target)
                # active_robot_tasks.append(task)

        if ROUND_2 == True:
            for human_body, robot_body, task in self.robot_tasks2:
                if human_body in human_poses:
                    pos, quat = human_poses[human_body]
                    
                    # Convert quaternion to rotation matrix
                    # rot_matrix = R.from_quat(quat[[1,2,3,0]], scalar_first=False).as_matrix()
                    so3 = mink.SO3(quat)
                    
                    # Set IK target
                    target = mink.SE3.from_rotation_and_translation(so3, pos)
                    task.set_target(target)
                    # active_robot_tasks.append(task)




        # if not active_robot_tasks:
        #     return self.robot_data.qpos.copy()
        
        
        curr_error = np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.robot_config) for task in self.active_robot_tasks]
            )
        )
        dt = self.robot_config.model.opt.timestep 
        velocity = mink.solve_ik(
            self.robot_config, self.active_robot_tasks, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.robot_limits
        )
        self.robot_config.integrate_inplace(velocity, dt)
        next_error = np.linalg.norm(
            np.concatenate(
                [task.compute_error(self.robot_config) for task in self.active_robot_tasks]
            )
        )

        num_iter = 0

        while curr_error - next_error > IK_PARAMS["convergence_threshold"] and num_iter < IK_PARAMS["max_iter"]:
            curr_error = next_error
            dt = self.robot_config.model.opt.timestep
            velocity = mink.solve_ik(
                self.robot_config, self.active_robot_tasks, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.robot_limits
            )
            self.robot_config.integrate_inplace(velocity, dt)
            next_error = np.linalg.norm(np.concatenate([task.compute_error(self.robot_config) for task in self.active_robot_tasks]))
            num_iter += 1
        
        if ROUND_2 == True: 
            curr_error = np.linalg.norm(
                np.concatenate(
                    [task.compute_error(self.robot_config) for task in self.active_robot_tasks2]
                )
            )
            dt = self.robot_config.model.opt.timestep 
            velocity = mink.solve_ik(
                self.robot_config, self.active_robot_tasks2, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.robot_limits
            )
            self.robot_config.integrate_inplace(velocity, dt)
            next_error = np.linalg.norm(
                np.concatenate(
                    [task.compute_error(self.robot_config) for task in self.active_robot_tasks2]
                )
            )

            num_iter = 0

            while curr_error - next_error > IK_PARAMS["convergence_threshold"] and num_iter < IK_PARAMS["max_iter"]:
                curr_error = next_error
                dt = self.robot_config.model.opt.timestep
                velocity = mink.solve_ik(
                    self.robot_config, self.active_robot_tasks2, dt, IK_PARAMS["solver"], IK_PARAMS["damping"], self.robot_limits
                )
                self.robot_config.integrate_inplace(velocity, dt)
                next_error = np.linalg.norm(np.concatenate([task.compute_error(self.robot_config) for task in self.active_robot_tasks2]))
                num_iter += 1



        best_qpos = self.robot_config.data.qpos.copy()


        # # Solve robot IK
        # best_error = float('inf')
        # best_qpos = self.robot_config.data.qpos.copy()
        
        # for iteration in range(IK_PARAMS["max_iter"]):
        #     dt = IK_PARAMS["dt"]
        #     velocity = mink.solve_ik(
        #         self.robot_config,
        #         active_robot_tasks,
        #         dt,
        #         IK_PARAMS["solver"],
        #         IK_PARAMS["damping"],
        #         self.robot_limits
        #     )
            
        #     self.robot_config.integrate_inplace(velocity, dt)
            
        #     # Calculate error
        #     errors = [task.compute_error(self.robot_config) for task in active_robot_tasks]
        #     total_error = np.linalg.norm(np.concatenate(errors)) if errors else 0.0
            
        #     if total_error < best_error:
        #         best_error = total_error
        #         best_qpos = self.robot_config.data.qpos.copy()
            
        #     # Check convergence
        #     if total_error < IK_PARAMS["convergence_threshold"]:
        #         if DEBUG["log_convergence"]:
        #             self._log(f"Robot IK converged in {iteration+1} iterations, error: {total_error:.6f}")
        #         break
        
        return best_qpos
    
    def retarget_single_frame(self, markers: np.ndarray, marker_indices: Dict[str, int]) -> np.ndarray:
        """Complete retargeting pipeline for a single frame"""
        # Stage 1: Fit markers to human model
        human_qpos = self.fit_human_to_markers(markers, marker_indices)
        
        # Stage 2: Extract human body poses  
        human_poses = self.extract_human_poses(human_qpos)
        
        # Stage 3: Retarget to robot
        robot_qpos = self.retarget_to_robot(human_poses)
        
        return robot_qpos
    
    # ! HUMAN DATA SCALING AND OFFSETTING
    def to_numpy(self, human_data):
        for body_name in human_data.keys():
            human_data[body_name] = [np.asarray(human_data[body_name][0]), np.asarray(human_data[body_name][1])]
        return human_data


    def scale_human_data(self, human_data, human_root_name, human_scale_table):
        
        human_data_local = {}
        root_pos, root_quat = human_data[human_root_name]
        
        # scale root
        scaled_root_pos = human_scale_table[human_root_name] * root_pos
        
        # scale other body parts in local frame
        for body_name in human_data.keys():
            if body_name not in human_scale_table:
                continue
            if body_name == human_root_name:
                continue
            else:
                # transform to local frame (only position)
                human_data_local[body_name] = (human_data[body_name][0] - root_pos) * human_scale_table[body_name]
            
        # transform the human data back to the global frame
        human_data_global = {human_root_name: (scaled_root_pos, root_quat)}
        for body_name in human_data_local.keys():
            human_data_global[body_name] = (human_data_local[body_name] + scaled_root_pos, human_data[body_name][1])

        return human_data_global
    
    def offset_human_data(self, human_data, pos_offsets, rot_offsets):
        """the pos offsets are applied in the local frame"""
        offset_human_data = {}
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            # apply rotation offset first
            updated_quat = (R.from_quat(quat, scalar_first=True) * rot_offsets[body_name]).as_quat(scalar_first=True)
            offset_human_data[body_name][1] = updated_quat
            
            local_offset = pos_offsets[body_name]
            # compute the global position offset using the updated rotation
            global_pos_offset = R.from_quat(updated_quat, scalar_first=True).apply(local_offset)
            
            offset_human_data[body_name][0] = pos + global_pos_offset
           
        return offset_human_data
            
    def offset_human_data_to_ground(self, human_data):
        """find the lowest point of the human data and offset the human data to the ground"""
        offset_human_data = {}
        ground_offset = 0.1
        lowest_pos = np.inf

        for body_name in human_data.keys():
            # only consider the foot/Foot
            if "Foot" not in body_name and "foot" not in body_name:
                continue
            pos, quat = human_data[body_name]
            if pos[2] < lowest_pos:
                lowest_pos = pos[2]
                lowest_body_name = body_name
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            offset_human_data[body_name] = [pos, quat]
            offset_human_data[body_name][0] = pos - np.array([0, 0, lowest_pos]) + np.array([0, 0, ground_offset])
        return offset_human_data

    def set_ground_offset(self, ground_offset):
        self.ground_offset = ground_offset

    def apply_ground_offset(self, human_data):
        for body_name in human_data.keys():
            pos, quat = human_data[body_name]
            human_data[body_name][0] = pos - np.array([0, 0, self.ground_offset])
        return human_data

def load_motion_data() -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load motion capture data from file"""
    motion_path = MODELS["motion_data"]
    
    if not os.path.exists(motion_path):
        raise FileNotFoundError(f"Motion data not found: {motion_path}")
    
    print(f"Loading motion data: {motion_path}")
    ext = os.path.splitext(motion_path)[1].lower()
    
    if ext == ".csv":
        (timestamps, keypoints3d), marker_names = process_csv_with_biomechanics(
            csv_file=motion_path,
            exclude_lower_body=PROCESSING["exclude_lower_body"],
            xml_path=MODELS["human"],
            limit_frames=PROCESSING["limit_frames"],
            n_frames=PROCESSING["n_frames"],
            group_filter=PROCESSING["csv_group_filter"]
        )
    elif ext == ".c3d":
        (timestamps, keypoints3d), marker_names = process_c3d_with_biomechanics(
            c3d_files=[motion_path],
            exclude_lower_body=PROCESSING["exclude_lower_body"],
            xml_path=MODELS["human"],
            limit_frames=PROCESSING["limit_frames"],
            n_frames=PROCESSING["n_frames"],
            group_filter=PROCESSING["c3d_group_filter"]
        )
    else:
        raise ValueError(f"Unsupported motion file format: {ext}")
    
    print(f"Loaded {keypoints3d.shape[0]} frames, {keypoints3d.shape[1]} markers")
    return timestamps, keypoints3d, marker_names


def run_realtime_playback(retargeter: MarkerRetargeter, timestamps: np.ndarray, 
                         keypoints: np.ndarray, marker_indices: Dict[str, int]):
    """Run real-time playback with viewer"""
    try:
        from mujoco import viewer as mjviewer
        print("Starting real-time playback...")
        
 
        # with mjviewer.launch_passive(retargeter.human_model, retargeter.human_data,
        #                                        show_left_ui=PLAYBACK["show_ui"], 
        #                                        show_right_ui=PLAYBACK["show_ui"]) as viewer:
        with mjviewer.launch_passive(retargeter.robot_model, retargeter.robot_data,
                                   show_left_ui=PLAYBACK["show_ui"], 
                                   show_right_ui=PLAYBACK["show_ui"]) as viewer:
            frame = 0
            sim_clock = time.time()
            total_frames = len(timestamps)
            
            while viewer.is_running():
                # Calculate frame timing
                # if frame + 1 < total_frames:
                #     dt = float(timestamps[frame + 1]) - float(timestamps[frame])
                # else:
                #     dt = 1.0 / PLAYBACK["default_fps"]
                
                # # Clamp dt to reasonable bounds
                # dt = np.clip(dt, PLAYBACK["min_dt"], PLAYBACK["max_dt"])
                
                # import ipdb; ipdb.set_trace()
                # Retarget current frame
                current_markers = keypoints[frame]
                robot_qpos = retargeter.retarget_single_frame(current_markers, marker_indices)

                # Update robot state
                retargeter.robot_data.qpos[:] = robot_qpos
                mj.mj_forward(retargeter.robot_model, retargeter.robot_data)
                
                # Sync viewer
                viewer.sync()
                
                
                # Real-time pacing
                if PLAYBACK["real_time"]:
                    # sim_clock += dt
                    # lag = sim_clock - time.time()
                    # if lag > 0:
                    #     time.sleep(lag)
                    # time.sleep(1/PLAYBACK["default_fps"])
                    pass
                
                # Progress tracking
                if frame % DEBUG["frame_interval"] == 0:
                    print(f"Frame {frame}/{total_frames} ({100*frame/total_frames:.1f}%)")
                
                # Next frame
                frame = (frame + 1) % total_frames
                
                if frame == 0:
                    print("Motion sequence completed, looping...")
                    
    except Exception as e:
        print(f"Viewer error: {e}")
        return False
    
    return True


def run_headless_mode(retargeter: MarkerRetargeter, timestamps: np.ndarray,
                     keypoints: np.ndarray, marker_indices: Dict[str, int]):
    """Run in headless mode for testing/debugging"""
    print("Running in headless mode...")
    
    total_frames = min(len(timestamps), PLAYBACK["headless_frame_limit"])
    
    for frame in range(total_frames):
        current_markers = keypoints[frame]
        robot_qpos = retargeter.retarget_single_frame(current_markers, marker_indices)
        
        # Update robot for consistency
        retargeter.robot_data.qpos[:] = robot_qpos
        mj.mj_forward(retargeter.robot_model, retargeter.robot_data)
        
        if frame % DEBUG["frame_interval"] == 0:
            print(f"Processed frame {frame}/{total_frames}")
    
    print("Headless processing complete")


def main():
    """Main execution function"""
    try:
        # Load motion data
        timestamps, keypoints3d, marker_names = load_motion_data()
        
        # Initialize retargeting system
        print("Initializing retargeting system...")
        retargeter = MarkerRetargeter(marker_names=marker_names)
        
        # Resolve marker indices
        marker_indices = retargeter.resolve_markers(marker_names)
        
        if not marker_indices:
            print("Error: No markers could be resolved!")
            print("Available markers:", marker_names[:10], "..." if len(marker_names) > 10 else "")
            return
        
        print(f"Successfully resolved {len(marker_indices)} markers")
        
        # Run playback
        if PLAYBACK["real_time"]:
            success = run_realtime_playback(retargeter, timestamps, keypoints3d, marker_indices)
            if not success:
                print("Falling back to headless mode...")
                run_headless_mode(retargeter, timestamps, keypoints3d, marker_indices)
        else:
            run_headless_mode(retargeter, timestamps, keypoints3d, marker_indices)
        
        print("Retargeting completed successfully!")
        
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())