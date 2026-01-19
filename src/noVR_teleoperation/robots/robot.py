from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional, Protocol

import numpy as np


class Robot(ABC):
    """Abstract base class for a robot.

    This class defines the interface for initializing, controlling, and stopping a robot.
    """

    def __init__(self, robot_ip: str, mirror_mode: bool = False) -> None:
        """Initializes the robot.

        Args:
            robot_ip (str): The IP address of the robot.
            mirror_mode (bool): If True, the robot will operate in mirror mode
                (e.g., left controller controls the right arm). Defaults to False.
        """
        self.robot_ip: str = robot_ip
        self.mirror_mode = mirror_mode

    @abstractmethod
    def init_robot(self):
        pass

    @abstractmethod
    def fk(self, arm: str) -> np.ndarray:
        """Compute the forward kinematics of the specified arm.

        Args:
            arm (str): The specified arm. Can be "r_arm" or "l_arm".
        Returns:
            np.ndarray: The effector pose of the specified arm as a 4x4 transformation matrix.
        """
        pass

    @abstractmethod
    def go_to_pose(self, pose: np.ndarray, arm: str) -> None:
        """Send the command to move the specified arm to the target pose.

        Args:
            pose (np.ndarray): The target pose as a 4x4 transformation matrix.
            arm (str): The specified arm. Can be "r_arm" or "l_arm".
        """
        pass

    @abstractmethod
    def move_gripper(self, arm: str, with_joint_command: bool = True, command: Optional[float] = None) -> None:
        """Send the command to move the gripper of the specified arm.

        Args:
            arm (str): The specified arm. Can be "r_arm" or "l_arm".
            with_joint_command (bool): If True, the command is sent as a joint command.
                If False, the command is sent as an open/close command.
            command (Optional[float]): The command to send to the gripper.
                If with_joint_command is True, this should be a float value between 0 and 100.
                If with_joint_command is False, this should be 0 (close) or 1 (open).
        """
        pass

    @abstractmethod
    def move_mobile_base(self, x: float, y: float, theta: float) -> None:
        """Send the command to move the mobile base.

        Args:
            x (float): The target x position.
            y (float): The target y position.
            theta (float): The target orientation in degrees.
        """
        pass

    @abstractmethod
    def move_antenna(self, position: float, arm=None) -> None:
        """Send the command to move the antenna, according to the controller mode.

        Args:
            - position (float): The target position in degrees.
            - arm (Optional[str]): The side of the controller that controls the antenna.
                Can be "r_arm" or "l_arm". If None, both antennas are moved.
        """
        pass

    @abstractmethod
    def move_head(self, orientation_matrix: np.ndarray) -> None:
        """Send the command to move the head.

        Args:
            - orientation_matrix (np.ndarray): The target orientation as a 3x3 rotation matrix.
        """
        pass

    @abstractmethod
    def stop(self):
        pass


class Rotation:
    """Utility class for rotation conversions."""

    def __init__(self, matrix: np.ndarray):
        self._matrix = matrix

    @classmethod
    def from_rotvec(cls, rotvec: list | np.ndarray) -> "Rotation":
        """Create rotation from rotation vector (axis-angle representation)."""
        rotvec = np.asarray(rotvec, dtype=float)
        angle = np.linalg.norm(rotvec)
        if angle < 1e-10:
            return cls(np.eye(3))
        axis = rotvec / angle
        K = np.array([
            [0, -axis[2], axis[1]],
            [axis[2], 0, -axis[0]],
            [-axis[1], axis[0], 0]
        ])
        R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
        return cls(R)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray) -> "Rotation":
        """Create rotation from 3x3 rotation matrix."""
        return cls(np.asarray(matrix, dtype=float))

    @classmethod
    def from_euler(cls, seq: str, angles: list | np.ndarray, degrees: bool = False) -> "Rotation":
        """Create rotation from Euler angles."""
        angles = np.asarray(angles, dtype=float)
        if degrees:
            angles = np.deg2rad(angles)
        
        R = np.eye(3)
        for axis, angle in zip(seq.lower(), angles):
            c, s = np.cos(angle), np.sin(angle)
            if axis == 'x':
                Ri = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
            elif axis == 'y':
                Ri = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
            elif axis == 'z':
                Ri = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            else:
                raise ValueError(f"Invalid axis: {axis}")
            R = R @ Ri
        return cls(R)

    def as_matrix(self) -> np.ndarray:
        """Return the rotation as a 3x3 matrix."""
        return self._matrix.copy()

    def as_rotvec(self) -> np.ndarray:
        """Return the rotation as a rotation vector."""
        R = self._matrix
        angle = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
        if angle < 1e-10:
            return np.zeros(3)
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1]
        ]) / (2 * np.sin(angle))
        return axis * angle

    def as_euler(self, seq: str, degrees: bool = False) -> np.ndarray:
        """Return the rotation as Euler angles."""
        R = self._matrix
        seq = seq.lower()
        
        if seq == 'xyz':
            sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
            singular = sy < 1e-6
            if not singular:
                x = np.arctan2(R[2, 1], R[2, 2])
                y = np.arctan2(-R[2, 0], sy)
                z = np.arctan2(R[1, 0], R[0, 0])
            else:
                x = np.arctan2(-R[1, 2], R[1, 1])
                y = np.arctan2(-R[2, 0], sy)
                z = 0
            angles = np.array([x, y, z])
        else:
            raise NotImplementedError(f"Euler sequence '{seq}' not implemented")
        
        if degrees:
            angles = np.rad2deg(angles)
        return angles


class RobotKinematics(Protocol):
    """Protocol for robot kinematics."""
    
    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Compute forward kinematics."""
        ...
    
    def inverse_kinematics(self, q_init: np.ndarray, target: np.ndarray) -> np.ndarray:
        """Compute inverse kinematics."""
        ...


@dataclass
class SO101Kinematics:
    """Kinematics solver for SO-101 robot arm.
    
    This implements DH-parameter based forward kinematics and numerical IK.
    """
    
    # DH parameters for SO-101 (example values - adjust for actual robot)
    # Format: [a, alpha, d, theta_offset]
    dh_params: list = field(default_factory=lambda: [
        [0.0, -np.pi/2, 0.0, 0.0],      # Joint 1 (base)
        [0.1045, 0.0, 0.0, -np.pi/2],   # Joint 2 (shoulder)
        [0.096, 0.0, 0.0, 0.0],         # Joint 3 (elbow)
        [0.0, -np.pi/2, 0.0, -np.pi/2], # Joint 4 (wrist pitch)
        [0.0, np.pi/2, 0.0565, np.pi/2], # Joint 5 (wrist roll)
        [0.0, 0.0, 0.046, 0.0],         # Joint 6 (end effector)
    ])
    
    joint_limits: list = field(default_factory=lambda: [
        [-np.pi, np.pi],      # Joint 1
        [-np.pi/2, np.pi/2],  # Joint 2
        [-np.pi, np.pi],      # Joint 3
        [-np.pi, np.pi],      # Joint 4
        [-np.pi/2, np.pi/2],  # Joint 5
        [-np.pi, np.pi],      # Joint 6
    ])
    
    num_joints: int = 6
    
    def _dh_transform(self, a: float, alpha: float, d: float, theta: float) -> np.ndarray:
        """Compute DH transformation matrix."""
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0, sa, ca, d],
            [0, 0, 0, 1]
        ])
    
    def forward_kinematics(self, q: np.ndarray) -> np.ndarray:
        """Compute forward kinematics for given joint angles.
        
        Args:
            q: Joint angles in radians (length num_joints)
            
        Returns:
            4x4 homogeneous transformation matrix
        """
        q = np.asarray(q, dtype=float)
        T = np.eye(4)
        
        for i, (params, qi) in enumerate(zip(self.dh_params, q[:self.num_joints])):
            a, alpha, d, theta_offset = params
            theta = qi + theta_offset
            Ti = self._dh_transform(a, alpha, d, theta)
            T = T @ Ti
        
        return T
    
    def _jacobian(self, q: np.ndarray) -> np.ndarray:
        """Compute the geometric Jacobian."""
        q = np.asarray(q, dtype=float)
        n = min(len(q), self.num_joints)
        J = np.zeros((6, n))
        
        T = np.eye(4)
        transforms = [T.copy()]
        
        for i in range(n):
            params = self.dh_params[i]
            a, alpha, d, theta_offset = params
            theta = q[i] + theta_offset
            Ti = self._dh_transform(a, alpha, d, theta)
            T = T @ Ti
            transforms.append(T.copy())
        
        T_end = transforms[-1]
        p_end = T_end[:3, 3]
        
        for i in range(n):
            T_i = transforms[i]
            z_i = T_i[:3, 2]
            p_i = T_i[:3, 3]
            
            # Linear velocity component
            J[:3, i] = np.cross(z_i, p_end - p_i)
            # Angular velocity component
            J[3:, i] = z_i
        
        return J
    
    def inverse_kinematics(
        self, 
        q_init: np.ndarray, 
        target: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-4,
        damping: float = 0.1
    ) -> np.ndarray:
        """Compute inverse kinematics using damped least squares.
        
        Args:
            q_init: Initial joint angles guess
            target: Target 4x4 transformation matrix
            max_iter: Maximum iterations
            tol: Convergence tolerance
            damping: Damping factor for numerical stability
            
        Returns:
            Joint angles that achieve the target pose
        """
        q = np.asarray(q_init, dtype=float).copy()
        n = min(len(q), self.num_joints)
        q = q[:n]
        
        target_pos = target[:3, 3]
        target_rot = target[:3, :3]
        
        for _ in range(max_iter):
            T_curr = self.forward_kinematics(q)
            curr_pos = T_curr[:3, 3]
            curr_rot = T_curr[:3, :3]
            
            # Position error
            pos_err = target_pos - curr_pos
            
            # Orientation error (using rotation vector)
            rot_err_mat = target_rot @ curr_rot.T
            rot_err = Rotation.from_matrix(rot_err_mat).as_rotvec()
            
            # Combined error
            error = np.concatenate([pos_err, rot_err])
            
            if np.linalg.norm(error) < tol:
                break
            
            # Jacobian
            J = self._jacobian(q)
            
            # Damped least squares
            JJT = J @ J.T
            dq = J.T @ np.linalg.solve(JJT + damping**2 * np.eye(6), error)
            
            # Update and clip to joint limits
            q = q + dq
            for i in range(n):
                q[i] = np.clip(q[i], self.joint_limits[i][0], self.joint_limits[i][1])
        
        # Return full joint array (pad with zeros if needed)
        result = np.zeros(len(q_init))
        result[:n] = q
        return result


@dataclass
class EEProcessorState:
    """State for end-effector processing."""
    reference_ee_pose: Optional[np.ndarray] = None
    prev_enabled: bool = False
    command_when_disabled: Optional[np.ndarray] = None
    last_pos: Optional[np.ndarray] = None
    q_curr: Optional[np.ndarray] = None


class SO101(Robot):
    """Class for controlling SO-101 robot arm.
    
    This class implements the Robot interface for the SO-101 robot,
    including kinematics, IK/FK computations, and motion control.
    """
    
    DEFAULT_MOTOR_NAMES = [
        "shoulder_pan", "shoulder_lift", "elbow_flex",
        "wrist_flex", "wrist_roll", "gripper"
    ]
    
    DEFAULT_EE_STEP_SIZES = {
        "x": 0.001,
        "y": 0.001,
        "z": 0.001,
    }
    
    DEFAULT_EE_BOUNDS = {
        "min": np.array([-0.5, -0.5, 0.0]),
        "max": np.array([0.5, 0.5, 0.5]),
    }
    
    def __init__(
        self,
        robot_ip: str = "localhost",
        mirror_mode: bool = False,
        motor_names: Optional[list[str]] = None,
        end_effector_step_sizes: Optional[dict] = None,
        end_effector_bounds: Optional[dict] = None,
        use_latched_reference: bool = True,
        gripper_speed_factor: float = 20.0,
        gripper_clip_min: float = 0.0,
        gripper_clip_max: float = 100.0,
        max_ee_step_m: float = 0.05,
    ) -> None:
        """Initialize SO-101 robot.
        
        Args:
            robot_ip: IP address of the robot
            mirror_mode: Whether to operate in mirror mode
            motor_names: List of motor names
            end_effector_step_sizes: Step sizes for EE delta commands
            end_effector_bounds: Workspace bounds for EE
            use_latched_reference: Whether to latch reference pose on enable
            gripper_speed_factor: Speed factor for gripper velocity to position
            gripper_clip_min: Minimum gripper position
            gripper_clip_max: Maximum gripper position
            max_ee_step_m: Maximum allowed EE step in meters
        """
        super().__init__(robot_ip, mirror_mode)
        
        self.motor_names = motor_names or self.DEFAULT_MOTOR_NAMES
        self.end_effector_step_sizes = end_effector_step_sizes or self.DEFAULT_EE_STEP_SIZES
        self.end_effector_bounds = end_effector_bounds or self.DEFAULT_EE_BOUNDS
        self.use_latched_reference = use_latched_reference
        self.gripper_speed_factor = gripper_speed_factor
        self.gripper_clip_min = gripper_clip_min
        self.gripper_clip_max = gripper_clip_max
        self.max_ee_step_m = max_ee_step_m
        
        # Initialize kinematics
        self.kinematics = SO101Kinematics()
        
        # Processor state
        self._state = EEProcessorState()
        
        # Current joint positions
        self._joint_positions: dict[str, float] = {}
        self._gripper_position: float = 0.0
        
        # Hardware interface (to be set during init_robot)
        self._hardware = None
    
    def init_robot(self) -> None:
        """Initialize the robot hardware and set initial pose."""
        # Initialize joint positions to zeros
        for name in self.motor_names:
            self._joint_positions[f"{name}.pos"] = 0.0
        
        # Move to initial pose
        self._goto_initial_pose()
        
        print(f"SO-101 robot initialized at {self.robot_ip}")
    
    def _goto_initial_pose(self) -> None:
        """Move robot to initial/home pose."""
        # Default home position (adjust as needed)
        home_joints = np.zeros(len(self.motor_names) - 1)  # Exclude gripper
        
        # Open gripper
        self._gripper_position = self.gripper_clip_max
        
        # Set joint positions
        for i, name in enumerate(self.motor_names[:-1]):  # Exclude gripper
            self._joint_positions[f"{name}.pos"] = float(home_joints[i])
        self._joint_positions["gripper.pos"] = self._gripper_position
    
    def fk(self, arm: str = "r_arm") -> np.ndarray:
        """Compute forward kinematics.
        
        Args:
            arm: Arm identifier (for compatibility, SO-101 is single arm)
            
        Returns:
            4x4 transformation matrix of end-effector pose
        """
        q = self._get_joint_array()
        return self.kinematics.forward_kinematics(q)
    
    def _get_joint_array(self) -> np.ndarray:
        """Get current joint positions as numpy array."""
        q = []
        for name in self.motor_names:
            if name != "gripper":
                q.append(self._joint_positions.get(f"{name}.pos", 0.0))
        return np.array(q, dtype=float)
    
    def _get_observation(self) -> dict[str, float]:
        """Get current observation dictionary."""
        return self._joint_positions.copy()
    
    def go_to_pose(self, pose: np.ndarray, arm: str = "r_arm") -> None:
        """Send command to move to target pose.
        
        Args:
            pose: Target pose as 4x4 transformation matrix
            arm: Arm identifier (for compatibility)
        """
        if self.mirror_mode:
            pose = self.get_mirror_pose(pose)
        
        # Compute IK
        q_curr = self._get_joint_array()
        q_target = self.kinematics.inverse_kinematics(q_curr, pose)
        
        # Update joint positions
        for i, name in enumerate(self.motor_names):
            if name != "gripper":
                self._joint_positions[f"{name}.pos"] = float(q_target[i])
        
        # Send to hardware if available
        self._send_joint_commands()
    
    def process_delta_command(
        self,
        enabled: bool,
        target_x: float,
        target_y: float,
        target_z: float,
        target_wx: float,
        target_wy: float,
        target_wz: float,
        gripper_vel: float,
    ) -> dict[str, float]:
        """Process delta end-effector command.
        
        This implements the EEReferenceAndDelta logic.
        
        Args:
            enabled: Whether the command is enabled
            target_x/y/z: Delta position commands
            target_wx/wy/wz: Delta orientation commands (rotation vector)
            gripper_vel: Gripper velocity command
            
        Returns:
            Dictionary with ee.x, ee.y, ee.z, ee.wx, ee.wy, ee.wz, ee.gripper_vel
        """
        q_curr = self._get_joint_array()
        t_curr = self.kinematics.forward_kinematics(q_curr)
        
        desired = None
        
        if enabled:
            ref = t_curr
            if self.use_latched_reference:
                if not self._state.prev_enabled or self._state.reference_ee_pose is None:
                    self._state.reference_ee_pose = t_curr.copy()
                ref = self._state.reference_ee_pose if self._state.reference_ee_pose is not None else t_curr
            
            delta_p = np.array([
                target_x * self.end_effector_step_sizes["x"],
                target_y * self.end_effector_step_sizes["y"],
                target_z * self.end_effector_step_sizes["z"],
            ], dtype=float)
            
            r_abs = Rotation.from_rotvec([target_wx, target_wy, target_wz]).as_matrix()
            desired = np.eye(4, dtype=float)
            desired[:3, :3] = ref[:3, :3] @ r_abs
            desired[:3, 3] = ref[:3, 3] + delta_p
            
            self._state.command_when_disabled = desired.copy()
        else:
            if self._state.command_when_disabled is None:
                self._state.command_when_disabled = t_curr.copy()
            desired = self._state.command_when_disabled.copy()
        
        pos = desired[:3, 3]
        tw = Rotation.from_matrix(desired[:3, :3]).as_rotvec()
        
        self._state.prev_enabled = enabled
        
        return {
            "ee.x": float(pos[0]),
            "ee.y": float(pos[1]),
            "ee.z": float(pos[2]),
            "ee.wx": float(tw[0]),
            "ee.wy": float(tw[1]),
            "ee.wz": float(tw[2]),
            "ee.gripper_vel": float(gripper_vel),
        }
    
    def apply_bounds_and_safety(
        self,
        x: float,
        y: float,
        z: float,
        wx: float,
        wy: float,
        wz: float,
    ) -> dict[str, float]:
        """Apply workspace bounds and safety checks.
        
        This implements the EEBoundsAndSafety logic.
        
        Args:
            x, y, z: Target position
            wx, wy, wz: Target orientation (rotation vector)
            
        Returns:
            Clipped and validated pose components
        """
        pos = np.array([x, y, z], dtype=float)
        twist = np.array([wx, wy, wz], dtype=float)
        
        # Clip position to bounds
        pos = np.clip(pos, self.end_effector_bounds["min"], self.end_effector_bounds["max"])
        
        # Check for jumps
        if self._state.last_pos is not None:
            dpos = pos - self._state.last_pos
            n = float(np.linalg.norm(dpos))
            if n > self.max_ee_step_m and n > 0:
                pos = self._state.last_pos + dpos * (self.max_ee_step_m / n)
                print(f"Warning: EE jump {n:.3f}m > {self.max_ee_step_m}m, clipping")
        
        self._state.last_pos = pos.copy()
        
        return {
            "ee.x": float(pos[0]),
            "ee.y": float(pos[1]),
            "ee.z": float(pos[2]),
            "ee.wx": float(twist[0]),
            "ee.wy": float(twist[1]),
            "ee.wz": float(twist[2]),
        }
    
    def ee_to_joints(
        self,
        x: float,
        y: float,
        z: float,
        wx: float,
        wy: float,
        wz: float,
        gripper_pos: float,
        use_current_joints_as_guess: bool = True,
    ) -> dict[str, float]:
        """Convert end-effector pose to joint positions using IK.
        
        This implements the InverseKinematicsEEToJoints logic.
        
        Args:
            x, y, z: Target position
            wx, wy, wz: Target orientation (rotation vector)
            gripper_pos: Target gripper position
            use_current_joints_as_guess: Use current joints as IK initial guess
            
        Returns:
            Dictionary of joint positions
        """
        q_raw = self._get_joint_array()
        
        if use_current_joints_as_guess:
            self._state.q_curr = q_raw
        elif self._state.q_curr is None:
            self._state.q_curr = q_raw
        
        # Build target transform
        t_des = np.eye(4, dtype=float)
        t_des[:3, :3] = Rotation.from_rotvec([wx, wy, wz]).as_matrix()
        t_des[:3, 3] = [x, y, z]
        
        # Compute IK
        q_target = self.kinematics.inverse_kinematics(self._state.q_curr, t_des)
        self._state.q_curr = q_target
        
        # Build result
        result = {}
        for i, name in enumerate(self.motor_names):
            if name != "gripper":
                result[f"{name}.pos"] = float(q_target[i])
            else:
                result["gripper.pos"] = float(gripper_pos)
        
        return result
    
    def gripper_velocity_to_position(
        self,
        gripper_vel: float,
        discrete_gripper: bool = False,
    ) -> float:
        """Convert gripper velocity command to position.
        
        This implements the GripperVelocityToJoint logic.
        
        Args:
            gripper_vel: Gripper velocity command
            discrete_gripper: If True, treat as discrete action
            
        Returns:
            Target gripper position
        """
        current_gripper_pos = self._joint_positions.get("gripper.pos", 0.0)
        
        if discrete_gripper:
            # 0: open, 1: close, 2: stay
            gripper_vel = (gripper_vel - 1) * self.gripper_clip_max
        
        delta = gripper_vel * self.gripper_speed_factor
        gripper_pos = float(np.clip(
            current_gripper_pos + delta,
            self.gripper_clip_min,
            self.gripper_clip_max
        ))
        
        return gripper_pos
    
    def joints_to_ee(self) -> dict[str, float]:
        """Convert current joint positions to end-effector pose.
        
        This implements forward kinematics observation.
        
        Returns:
            Dictionary with ee.x, ee.y, ee.z, ee.wx, ee.wy, ee.wz, ee.gripper_pos
        """
        q = self._get_joint_array()
        t = self.kinematics.forward_kinematics(q)
        
        pos = t[:3, 3]
        tw = Rotation.from_matrix(t[:3, :3]).as_rotvec()
        gripper_pos = self._joint_positions.get("gripper.pos", 0.0)
        
        return {
            "ee.x": float(pos[0]),
            "ee.y": float(pos[1]),
            "ee.z": float(pos[2]),
            "ee.wx": float(tw[0]),
            "ee.wy": float(tw[1]),
            "ee.wz": float(tw[2]),
            "ee.gripper_pos": float(gripper_pos),
        }
    
    def move_gripper(
        self,
        arm: str = "r_arm",
        with_joint_command: bool = True,
        command: Optional[float] = None
    ) -> None:
        """Send command to move the gripper.
        
        Args:
            arm: Arm identifier (for compatibility)
            with_joint_command: If True, command is joint position
            command: Gripper command value
        """
        if command is None:
            return
        
        if with_joint_command:
            self._gripper_position = float(np.clip(
                command,
                self.gripper_clip_min,
                self.gripper_clip_max
            ))
        else:
            # Open/close command
            if command == 0:  # Close
                self._gripper_position = self.gripper_clip_min
            elif command == 1:  # Open
                self._gripper_position = self.gripper_clip_max
        
        self._joint_positions["gripper.pos"] = self._gripper_position
        self._send_joint_commands()
    
    def move_mobile_base(self, x: float, y: float, theta: float) -> None:
        """Move mobile base (not supported for SO-101)."""
        print("Warning: SO-101 does not have a mobile base")
    
    def move_antenna(self, position: float, arm=None) -> None:
        """Move antenna (not supported for SO-101)."""
        print("Warning: SO-101 does not have antennas")
    
    def move_head(self, orientation_matrix: np.ndarray) -> None:
        """Move head (not supported for SO-101)."""
        print("Warning: SO-101 does not have a head")
    
    def get_mirror_pose(self, pose: np.ndarray) -> np.ndarray:
        """Get mirrored pose for mirror mode.
        
        Args:
            pose: Input 4x4 transformation matrix
            
        Returns:
            Mirrored 4x4 transformation matrix
        """
        new_pose = np.copy(pose)
        new_pose[1, 3] = -new_pose[1, 3]
        new_pose[:3, :3] = self.get_mirror_rotation(new_pose[:3, :3])
        return new_pose
    
    def get_mirror_rotation(self, rotation: np.ndarray) -> np.ndarray:
        """Get mirrored rotation matrix.
        
        Args:
            rotation: Input 3x3 rotation matrix
            
        Returns:
            Mirrored 3x3 rotation matrix
        """
        M = np.diag([1, -1, 1])
        return M @ rotation @ M
    
    def reset_processor_state(self) -> None:
        """Reset internal processor state."""
        self._state = EEProcessorState()
    
    def _send_joint_commands(self) -> None:
        """Send joint commands to hardware (placeholder)."""
        # This would interface with actual hardware
        # For now, just update internal state
        pass
    
    def stop(self) -> None:
        """Stop the robot and turn off components."""
        print("Stopping SO-101 robot")
        # Send zero velocities or safe position
        self._send_joint_commands()
    
    def get_joint_positions(self) -> dict[str, float]:
        """Get current joint positions.
        
        Returns:
            Dictionary mapping joint names to positions
        """
        return self._joint_positions.copy()
    
    def set_joint_positions(self, positions: dict[str, float]) -> None:
        """Set joint positions (for simulation/testing).
        
        Args:
            positions: Dictionary mapping joint names to positions
        """
        for name, pos in positions.items():
            if name in self._joint_positions:
                self._joint_positions[name] = float(pos)
