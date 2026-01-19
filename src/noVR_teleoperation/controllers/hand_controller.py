"""
Hand Controller Module for RGB-based Teleoperation.

This module provides controller classes that bridge the HandTracker
to robot control for the SO-101 arm.

IMPORTANT: This controller uses RGB-only hand tracking with MediaPipe.
- Best suited for DELTA/RELATIVE control mode
- Absolute positioning accuracy is limited (MediaPipe z is not real depth)
"""

import time
from abc import ABC
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R  # type: ignore

from controllers.controller import Controller  # type: ignore
from trackers.hand_tracker import (  # type: ignore
    DualHandTracker,
    GestureType,
    HandTracker,
    HandTrackerConfig,
    HandVision,
    Handedness,
)
from trackers.cameras.rgb import RGBCamera  # type: ignore
from utils import make_homogenous_matrix_from_rotation_matrix  # type: ignore


@dataclass
class HandControllerConfig:
    """Configuration for hand controller."""
    
    # Control mode
    use_delta_control: bool = True  # MUST be True for RGB-only
    
    # Position scaling (hand movement to robot movement)
    position_scale: float = 1.5
    
    # Rotation scaling
    rotation_scale: float = 1.0
    
    # Gripper thresholds
    gripper_close_threshold: float = 0.3  # Below this = close command
    gripper_open_threshold: float = 0.7   # Above this = open command
    
    # Safety limits for robot workspace (meters)
    workspace_min: np.ndarray = field(default_factory=lambda: np.array([0.1, -0.3, -0.3]))
    workspace_max: np.ndarray = field(default_factory=lambda: np.array([0.5, 0.3, 0.3]))
    
    # Maximum allowed movement per step (meters)
    max_step_distance: float = 0.05
    
    # Smoothing
    smoothing_factor: float = 0.7  # 0 = no smoothing, 1 = maximum smoothing
    
    # Deadzone for small movements
    position_deadzone: float = 0.005  # meters
    rotation_deadzone: float = 0.02   # radians


class HandController(Controller, ABC):
    """Abstract base class for hand-based controllers.
    
    This class provides the interface for controllers that use
    RGB hand tracking for robot teleoperation.
    """
    
    def __init__(
        self,
        hand_vision: HandVision,
        config: Optional[HandControllerConfig] = None,
    ) -> None:
        """Initialize the hand controller.
        
        Args:
            hand_vision: HandVision instance for hand detection
            config: Controller configuration
        """
        super().__init__()
        self.hand_vision = hand_vision
        self.config = config or HandControllerConfig()
        
        # Validate configuration
        if not self.config.use_delta_control:
            print("WARNING: Absolute control mode is not recommended for RGB-only tracking")
            print("Setting use_delta_control=True for safety")
            self.config.use_delta_control = True
    
    def get_controller_pose(self) -> Optional[np.ndarray]:
        """Get the pose of the hand controller.
        
        Returns:
            4x4 transformation matrix or None if not available
        """
        pass


class ArmHandController(HandController):
    """Hand controller for arm teleoperation.
    
    This controller maps hand movements to robot arm movements
    using delta/relative control mode.
    """
    
    def __init__(
        self,
        hand_vision: HandVision,
        arm: str = "r_arm",
        config: Optional[HandControllerConfig] = None,
    ) -> None:
        """Initialize the arm hand controller.
        
        Args:
            hand_vision: HandVision instance for hand detection
            arm: Which arm to control ("l_arm" or "r_arm")
            config: Controller configuration
        """
        super().__init__(hand_vision, config)
        self.arm = arm
        
        # Create hand tracker for this arm
        self.tracker = HandTracker(hand_vision, arm=arm)
        
        # Robot reference pose (set when control is enabled)
        self.robot_reference_pose: Optional[np.ndarray] = None
        
        # Previous poses for smoothing and safety
        self.former_pose: Optional[np.ndarray] = None
        self.smoothed_position: Optional[np.ndarray] = None
        self.smoothed_rotation: Optional[np.ndarray] = None
        
        # Control state
        self.is_active: bool = False
        self.first_pose: Optional[np.ndarray] = None
        
        # Transformation from hand frame to robot frame
        # This maps hand coordinates to robot coordinates
        self._init_frame_transform()
    
    def _init_frame_transform(self) -> None:
        """Initialize the transformation from hand frame to robot frame.
        
        Hand frame (MediaPipe): X=right, Y=down, Z=away from camera
        Robot frame (SO-101): Depends on robot configuration
        """
        # Default transform: adjust based on actual robot setup
        # This assumes the camera is facing the user
        self.T_hand_to_robot = np.array([
            [0, 0, -1],   # Robot X = -Hand Z (forward)
            [-1, 0, 0],   # Robot Y = -Hand X (right becomes left)
            [0, 1, 0],    # Robot Z = Hand Y (down becomes up after flip)
        ], dtype=float)
    
    def set_robot_reference(self, robot_pose: np.ndarray) -> None:
        """Set the robot reference pose for delta control.
        
        This MUST be called when control is enabled to establish
        the robot's starting pose.
        
        Args:
            robot_pose: Current robot end-effector pose (4x4 matrix)
        """
        self.robot_reference_pose = robot_pose.copy()
        self.tracker.set_robot_reference(robot_pose)
        self.former_pose = robot_pose.copy()
        self.smoothed_position = robot_pose[:3, 3].copy()
        self.smoothed_rotation = robot_pose[:3, :3].copy()
        print(f"Robot reference set for {self.arm}")
    
    def get_controller_pose(self) -> Optional[np.ndarray]:
        """Get the target pose for the robot arm.
        
        This method:
        1. Updates hand tracking
        2. Computes delta from hand reference
        3. Applies delta to robot reference
        4. Applies safety checks and smoothing
        
        Returns:
            4x4 transformation matrix for robot target pose,
            or None if not available/enabled
        """
        # Update tracker
        if not self.tracker.update_tracker_pose():
            return self.former_pose
        
        # Check if control is enabled (via gesture)
        if not self.tracker.is_enabled:
            self.is_active = False
            return self.former_pose
        
        # Handle control activation
        if not self.is_active:
            # Just became active - robot reference should already be set
            if self.robot_reference_pose is None:
                print(f"WARNING: Robot reference not set for {self.arm}")
                return None
            self.is_active = True
            print(f"Hand control activated for {self.arm}")
        
        # Get target pose from tracker
        raw_pose = self.tracker.get_target_pose()
        if raw_pose is None:
            return self.former_pose
        
        # Convert to robot frame
        pose = self.convert_pose(raw_pose)
        
        # Apply safety checks
        if not self._is_pose_safe(pose):
            print(f"Pose outside safe workspace for {self.arm}")
            pose = self._clamp_to_workspace(pose)
        
        # Check for large jumps
        if self.former_pose is not None:
            if self._is_too_far(pose, self.config.max_step_distance):
                print(f"Pose jump too large for {self.arm}, limiting")
                pose = self._limit_step(pose)
        
        # Apply smoothing
        pose = self._apply_smoothing(pose)
        
        # Apply deadzone
        pose = self._apply_deadzone(pose)
        
        self.former_pose = pose
        return pose
    
    def convert_pose(self, pose: np.ndarray) -> np.ndarray:
        """Convert pose from hand/tracker frame to robot frame.
        
        Args:
            pose: 4x4 transformation matrix in tracker frame
            
        Returns:
            4x4 transformation matrix in robot frame
        """
        # Extract position and rotation
        position = pose[:3, 3].copy()
        rotation = pose[:3, :3].copy()
        
        # Apply frame transformation
        new_position = self.T_hand_to_robot @ position
        new_rotation = self.T_hand_to_robot @ rotation @ self.T_hand_to_robot.T
        
        # Scale position
        new_position *= self.config.position_scale
        
        # Build output pose
        new_pose = make_homogenous_matrix_from_rotation_matrix(new_rotation, new_position)
        
        return new_pose
    
    def _is_pose_safe(self, pose: np.ndarray) -> bool:
        """Check if pose is within safe workspace.
        
        Args:
            pose: 4x4 transformation matrix
            
        Returns:
            True if pose is safe
        """
        position = pose[:3, 3]
        return bool(
            np.all(position >= self.config.workspace_min) and
            np.all(position <= self.config.workspace_max)
        )
    
    def _clamp_to_workspace(self, pose: np.ndarray) -> np.ndarray:
        """Clamp pose to workspace limits.
        
        Args:
            pose: 4x4 transformation matrix
            
        Returns:
            Clamped pose
        """
        new_pose = pose.copy()
        new_pose[:3, 3] = np.clip(
            pose[:3, 3],
            self.config.workspace_min,
            self.config.workspace_max
        )
        return new_pose
    
    def _is_too_far(self, pose: np.ndarray, threshold: float) -> bool:
        """Check if pose is too far from previous pose.
        
        Args:
            pose: 4x4 transformation matrix
            threshold: Distance threshold in meters
            
        Returns:
            True if pose is too far
        """
        if self.former_pose is None:
            return False
        distance = np.linalg.norm(pose[:3, 3] - self.former_pose[:3, 3])
        return bool(distance > threshold)
    
    def _limit_step(self, pose: np.ndarray) -> np.ndarray:
        """Limit the step size to maximum allowed.
        
        Args:
            pose: Target 4x4 transformation matrix
            
        Returns:
            Limited pose
        """
        if self.former_pose is None:
            return pose
        
        new_pose = pose.copy()
        direction = pose[:3, 3] - self.former_pose[:3, 3]
        distance = np.linalg.norm(direction)
        
        if distance > self.config.max_step_distance:
            direction = direction / distance * self.config.max_step_distance
            new_pose[:3, 3] = self.former_pose[:3, 3] + direction
        
        return new_pose
    
    def _apply_smoothing(self, pose: np.ndarray) -> np.ndarray:
        """Apply exponential smoothing to pose.
        
        Args:
            pose: 4x4 transformation matrix
            
        Returns:
            Smoothed pose
        """
        alpha = 1.0 - self.config.smoothing_factor
        
        if self.smoothed_position is None:
            self.smoothed_position = pose[:3, 3].copy()
            self.smoothed_rotation = pose[:3, :3].copy()
        else:
            # Smooth position
            self.smoothed_position = (
                alpha * pose[:3, 3] + 
                (1 - alpha) * self.smoothed_position
            )
            
            # Smooth rotation using SLERP approximation
            # For small changes, linear interpolation of rotation matrices works
            self.smoothed_rotation = (
                alpha * pose[:3, :3] + 
                (1 - alpha) * self.smoothed_rotation
            )
            # Re-orthogonalize rotation matrix
            U, _, Vt = np.linalg.svd(self.smoothed_rotation)
            self.smoothed_rotation = U @ Vt
        
        return make_homogenous_matrix_from_rotation_matrix(
            self.smoothed_rotation, self.smoothed_position
        )
    
    def _apply_deadzone(self, pose: np.ndarray) -> np.ndarray:
        """Apply deadzone to filter out small movements.
        
        Args:
            pose: 4x4 transformation matrix
            
        Returns:
            Pose with deadzone applied
        """
        if self.former_pose is None:
            return pose
        
        new_pose = pose.copy()
        
        # Position deadzone
        pos_diff = pose[:3, 3] - self.former_pose[:3, 3]
        if np.linalg.norm(pos_diff) < self.config.position_deadzone:
            new_pose[:3, 3] = self.former_pose[:3, 3]
        
        # Rotation deadzone
        rot_diff = R.from_matrix(
            pose[:3, :3] @ self.former_pose[:3, :3].T
        ).as_rotvec()
        if np.linalg.norm(rot_diff) < self.config.rotation_deadzone:
            new_pose[:3, :3] = self.former_pose[:3, :3]
        
        return new_pose
    
    def check_first_command(self, pose: np.ndarray) -> bool:
        """Check if the first command is in a valid area.
        
        Args:
            pose: First commanded pose
            
        Returns:
            True if valid
        """
        if pose is None:
            return False
        
        if self._is_pose_safe(pose):
            self.first_pose = pose.copy()
            self.former_pose = pose.copy()
            return True
        
        print(f"First command for {self.arm} outside safe area")
        return False
    
    def get_gripper_command(self) -> Optional[float]:
        """Get gripper command based on hand pinch gesture.
        
        Returns:
            0 for close, 1 for open, None for no change
        """
        gripper_value = self.tracker.gripper_opening
        
        if gripper_value < self.config.gripper_close_threshold:
            return 0  # Close
        elif gripper_value > self.config.gripper_open_threshold:
            return 1  # Open
        else:
            return None  # No change (hysteresis)
    
    def get_gripper_value(self) -> float:
        """Get raw gripper opening value.
        
        Returns:
            Gripper opening from 0 (closed) to 1 (open)
        """
        return self.tracker.gripper_opening
    
    def is_control_enabled(self) -> bool:
        """Check if control is currently enabled.
        
        Returns:
            True if hand tracking control is enabled
        """
        return self.tracker.is_enabled
    
    def get_gesture(self) -> GestureType:
        """Get current detected gesture.
        
        Returns:
            Current gesture type
        """
        return self.tracker.gesture
    
    def reset(self) -> None:
        """Reset controller state."""
        self.is_active = False
        self.robot_reference_pose = None
        self.former_pose = None
        self.first_pose = None
        self.smoothed_position = None
        self.smoothed_rotation = None
        self.tracker.reset_reference()
    
    def stop(self) -> None:
        """Stop the controller."""
        self.reset()


class DualArmHandController:
    """Controller for dual arm teleoperation using both hands.
    
    This class manages two ArmHandController instances for
    controlling both arms simultaneously.
    """
    
    def __init__(
        self,
        hand_vision: HandVision,
        config: Optional[HandControllerConfig] = None,
    ) -> None:
        """Initialize dual arm hand controller.
        
        Args:
            hand_vision: HandVision instance for hand detection
            config: Controller configuration (shared by both arms)
        """
        self.hand_vision = hand_vision
        self.config = config or HandControllerConfig()
        
        # Create controllers for each arm
        self.left_controller = ArmHandController(
            hand_vision, arm="l_arm", config=self.config
        )
        self.right_controller = ArmHandController(
            hand_vision, arm="r_arm", config=self.config
        )
        
        # Dual hand tracker for convenience
        self.dual_tracker = DualHandTracker(hand_vision)
    
    def update(self) -> bool:
        """Update hand tracking.
        
        Returns:
            True if at least one hand was detected
        """
        return self.dual_tracker.update()
    
    def get_controller(self, arm: str) -> ArmHandController:
        """Get controller for specified arm.
        
        Args:
            arm: "l_arm" or "r_arm"
            
        Returns:
            ArmHandController for the specified arm
        """
        if arm == "l_arm":
            return self.left_controller
        return self.right_controller
    
    def set_robot_references(
        self,
        left_pose: Optional[np.ndarray] = None,
        right_pose: Optional[np.ndarray] = None,
    ) -> None:
        """Set robot reference poses for both arms.
        
        Args:
            left_pose: Left arm reference pose (4x4 matrix)
            right_pose: Right arm reference pose (4x4 matrix)
        """
        if left_pose is not None:
            self.left_controller.set_robot_reference(left_pose)
        if right_pose is not None:
            self.right_controller.set_robot_reference(right_pose)
    
    def get_poses(self) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Get target poses for both arms.
        
        Returns:
            Tuple of (left_pose, right_pose)
        """
        left_pose = self.left_controller.get_controller_pose()
        right_pose = self.right_controller.get_controller_pose()
        return left_pose, right_pose
    
    def get_gripper_commands(self) -> tuple[Optional[float], Optional[float]]:
        """Get gripper commands for both arms.
        
        Returns:
            Tuple of (left_command, right_command)
        """
        left_cmd = self.left_controller.get_gripper_command()
        right_cmd = self.right_controller.get_gripper_command()
        return left_cmd, right_cmd
    
    def reset(self) -> None:
        """Reset both controllers."""
        self.left_controller.reset()
        self.right_controller.reset()
    
    def stop(self) -> None:
        """Stop both controllers and release resources."""
        self.left_controller.stop()
        self.right_controller.stop()
        self.hand_vision.stop()


class HeadHandController(HandController):
    """Hand controller for head control via gestures.
    
    This controller can detect specific gestures to control
    robot head movements or trigger actions.
    """
    
    def __init__(
        self,
        hand_vision: HandVision,
        config: Optional[HandControllerConfig] = None,
    ) -> None:
        """Initialize head hand controller.
        
        Args:
            hand_vision: HandVision instance for hand detection
            config: Controller configuration
        """
        super().__init__(hand_vision, config)
        
        # Use right hand for head control by default
        self.tracker = HandTracker(hand_vision, arm="r_arm")
        
        # Gesture history for detecting stop command
        self.gesture_history: Deque[GestureType] = deque(maxlen=30)
        self.stop_flag: bool = False
    
    def get_controller_pose(self) -> Optional[np.ndarray]:
        """Get head orientation based on hand orientation.
        
        Returns:
            3x3 rotation matrix for head orientation
        """
        if not self.tracker.update_tracker_pose():
            return None
        
        if self.tracker.tracker_pose is None:
            return None
        
        # Extract rotation from hand pose
        rotation = self.tracker.tracker_pose[:3, :3]
        
        # Convert to head rotation
        rotation = self.convert_pose(rotation)
        
        # Update gesture history
        self.gesture_history.append(self.tracker.gesture)
        self._check_stop_gesture()
        
        return rotation
    
    def convert_pose(self, rotation: np.ndarray) -> np.ndarray:
        """Convert hand rotation to head rotation.
        
        Args:
            rotation: 3x3 rotation matrix from hand
            
        Returns:
            3x3 rotation matrix for head
        """
        # Transform from hand frame to head control frame
        T_hand_to_head = np.array([
            [0, 0, -1],
            [1, 0, 0],
            [0, -1, 0],
        ], dtype=float)
        
        new_rotation = T_hand_to_head @ rotation @ T_hand_to_head.T
        return new_rotation
    
    def _check_stop_gesture(self) -> None:
        """Check for stop gesture (thumbs down held)."""
        if len(self.gesture_history) >= 20:
            recent_gestures = list(self.gesture_history)[-20:]
            thumbs_down_count = sum(
                1 for g in recent_gestures if g == GestureType.THUMBS_DOWN
            )
            if thumbs_down_count >= 15:
                print("Stop gesture detected!")
                self.stop_flag = True
    
    def is_stop_requested(self) -> bool:
        """Check if stop has been requested via gesture.
        
        Returns:
            True if stop gesture was detected
        """
        return self.stop_flag
    
    def reset_stop_flag(self) -> None:
        """Reset the stop flag."""
        self.stop_flag = False
        self.gesture_history.clear()


# Factory function for easy setup
def create_hand_controller_system(
    camera: Optional[RGBCamera] = None,
    tracker_config: Optional[HandTrackerConfig] = None,
    controller_config: Optional[HandControllerConfig] = None,
) -> tuple[HandVision, DualArmHandController]:
    """Create a complete hand controller system.
    
    Args:
        camera: RGB camera instance (creates new one if None)
        tracker_config: Configuration for hand tracking
        controller_config: Configuration for controller
        
    Returns:
        Tuple of (HandVision, DualArmHandController)
    """
    # Create camera if not provided
    if camera is None:
        camera = RGBCamera()
    
    # Create tracker config with defaults for teleoperation
    if tracker_config is None:
        tracker_config = HandTrackerConfig(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            use_delta_control=True,
            position_scale=2.0,
        )
    
    # Create hand vision
    hand_vision = HandVision(camera, tracker_config)
    
    # Create dual arm controller
    dual_controller = DualArmHandController(hand_vision, controller_config)
    
    return hand_vision, dual_controller


# Standalone test
if __name__ == "__main__":
    import cv2  # type: ignore
    
    print("=" * 60)
    print("Hand Controller Test")
    print("=" * 60)
    
    # Create system
    hand_vision, dual_controller = create_hand_controller_system()
    
    # Simulate robot reference poses
    dummy_left_pose = np.eye(4)
    dummy_left_pose[:3, 3] = [0.3, 0.2, 0.0]
    
    dummy_right_pose = np.eye(4)
    dummy_right_pose[:3, 3] = [0.3, -0.2, 0.0]
    
    dual_controller.set_robot_references(dummy_left_pose, dummy_right_pose)
    
    print("Controls:")
    print("  - Open palm: Enable control")
    print("  - Closed fist: Disable control")
    print("  - Pinch: Close gripper")
    print("  - 'q': Quit")
    print("=" * 60)
    
    time.sleep(2)
    
    while True:
        # Update tracking
        if dual_controller.update():
            # Get poses
            left_pose, right_pose = dual_controller.get_poses()
            left_grip, right_grip = dual_controller.get_gripper_commands()
            
            # Visualize
            frame, _ = hand_vision.get_frame()
            if frame is not None:
                vis_frame = hand_vision.draw_landmarks(frame)
                
                # Show controller status
                for i, (name, ctrl) in enumerate([
                    ("Left", dual_controller.left_controller),
                    ("Right", dual_controller.right_controller)
                ]):
                    status = "ACTIVE" if ctrl.is_active else "INACTIVE"
                    gesture = ctrl.get_gesture().name
                    grip = ctrl.get_gripper_value()
                    
                    y_pos = 30 + i * 60
                    cv2.putText(
                        vis_frame,
                        f"{name}: {status} | Gesture: {gesture} | Grip: {grip:.2f}",
                        (10, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                    )
                    
                    if ctrl.former_pose is not None:
                        pos = ctrl.former_pose[:3, 3]
                        cv2.putText(
                            vis_frame,
                            f"  Pos: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]",
                            (10, y_pos + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1
                        )
                
                cv2.imshow("Hand Controller Test", vis_frame)
        else:
            frame, _ = hand_vision.get_frame()
            if frame is not None:
                cv2.putText(frame, "No hands detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Hand Controller Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    dual_controller.stop()
    cv2.destroyAllWindows()
