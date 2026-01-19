"""
Hand Teleoperation Module for SO-101 Robot.

This module provides teleoperation capabilities using RGB camera hand tracking
to control the SO-101 robot arm.

IMPORTANT: This uses RGB-only tracking with MediaPipe.
- Uses DELTA/RELATIVE control mode (required for RGB without real depth)
- Hand gestures control enable/disable and gripper
- Suitable for single-arm SO-101 control
"""

import threading
import time
from typing import Optional

import numpy as np
from pynput import keyboard  # type: ignore
from scipy.spatial.transform import Rotation as R  # type: ignore

from controllers.hand_controller import (  # type: ignore
    ArmHandController,
    HandControllerConfig,
    create_hand_controller_system,
)
from robots.robot import SO101  # type: ignore
from teleoperation_modes.teleoperation_base import Teleoperation  # type: ignore
from trackers.cameras.rgb import RGBCamera  # type: ignore
from trackers.hand_tracker import (  # type: ignore
    GestureType,
    HandTrackerConfig,
    HandVision,
)


# Constants for arm control
RIGHT_ARM = "r_arm"
LEFT_ARM = "l_arm"


class TeleoperationHand(Teleoperation):
    """Teleoperation class using RGB hand tracking for SO-101.
    
    This class implements hand-based teleoperation using MediaPipe hand tracking
    through an RGB camera. It supports delta/relative control mode which is
    suitable for RGB-only tracking (no depth sensor).
    
    Control Gestures:
        - Open Palm: Enable arm control (latches reference pose)
        - Closed Fist: Disable arm control
        - Pinch (thumb + index): Close gripper
        - Open hand: Open gripper
    
    Keyboard Controls:
        - 'p': Pause/Resume teleoperation
        - 'c': Calibrate hand tracker
        - 'r': Reset reference poses
        - 'q': Quit teleoperation
        - '+'/'-': Adjust position scaling
        - '['/']': Adjust rotation scaling
    """
    
    def __init__(
        self,
        robot_ip: str = "localhost",
        camera_id: int = 0,
        arm: str = RIGHT_ARM,
        mirror_mode: bool = False,
    ) -> None:
        """Initialize the hand teleoperation.
        
        Args:
            robot_ip: IP address of the SO-101 robot
            camera_id: Camera device ID for RGB camera
            arm: Which arm to control ("r_arm" or "l_arm")
            mirror_mode: If True, mirror hand movements
        """
        super().__init__()
        
        self.arm = arm
        self.mirror_mode = mirror_mode
        
        # Initialize robot
        self.robot = SO101(robot_ip=robot_ip, mirror_mode=mirror_mode)
        
        # Initialize camera
        self.camera = RGBCamera(camera_id=camera_id)
        self.cv2 = self.camera.cv2
        
        # Tracker configuration
        self.tracker_config = HandTrackerConfig(
            max_num_hands=1,  # Single arm control
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            use_delta_control=True,  # Required for RGB-only
            position_scale=2.0,
            workspace_scale=0.5,
        )
        
        # Controller configuration
        self.controller_config = HandControllerConfig(
            use_delta_control=True,
            position_scale=1.5,
            rotation_scale=1.0,
            max_step_distance=0.05,
            smoothing_factor=0.7,
            gripper_close_threshold=0.3,
            gripper_open_threshold=0.7,
        )
        
        # Initialize hand vision and controller
        self.hand_vision = HandVision(self.camera, self.tracker_config)
        self.controller = ArmHandController(
            self.hand_vision,
            arm=self.arm,
            config=self.controller_config,
        )
        
        # State variables
        self.is_initialized = False
        self.is_paused = False
        self.is_running = True
        self.first_command_ok = False
        
        # Reference poses
        self.robot_reference_pose: Optional[np.ndarray] = None
        self.controller_previous_pose: Optional[np.ndarray] = None
        
        # Visualization
        self.show_visualization = True
        
        print("=" * 60)
        print("Hand Teleoperation for SO-101 initialized")
        print(f"  Arm: {self.arm}")
        print(f"  Mirror Mode: {self.mirror_mode}")
        print(f"  Control Mode: DELTA (RGB-only)")
        print("=" * 60)
    
    def init_teleoperation(self) -> None:
        """Initialize the teleoperation system.
        
        This method:
        1. Initializes the robot
        2. Waits for hand detection
        3. Sets up reference poses
        4. Starts keyboard listener
        """
        print("Initializing teleoperation...")
        
        # Initialize robot
        self.robot.init_robot()
        
        # Get initial robot pose
        self.robot_reference_pose = self.robot.fk(self.arm)
        self.controller_previous_pose = self.robot_reference_pose.copy()
        
        print("Waiting for hand detection...")
        print("Show your hand to the camera with an OPEN PALM to start control")
        
        # Wait for valid first command
        self._wait_for_first_command()
        
        # Start keyboard listener
        keyboard_thread = threading.Thread(target=self._listen_keyboard, daemon=True)
        keyboard_thread.start()
        
        self.is_initialized = True
        print("Teleoperation initialized successfully!")
        print("\nControls:")
        print("  - Open Palm: Enable control")
        print("  - Closed Fist: Disable control")
        print("  - Pinch: Close gripper")
        print("  - 'p': Pause/Resume")
        print("  - 'c': Calibrate")
        print("  - 'r': Reset reference")
        print("  - 'q': Quit")
        print("  - '+'/'-': Adjust position scale")
    
    def _wait_for_first_command(self, timeout: float = 30.0) -> None:
        """Wait for valid first hand detection.
        
        Args:
            timeout: Maximum time to wait in seconds
        """
        start_time = time.time()
        
        while time.time() - start_time < timeout:
            # Update hand vision
            if self.hand_vision.update():
                # Check if controller can get a valid pose
                self.controller.tracker.update_tracker_pose()
                
                if self.controller.tracker.is_enabled:
                    # Hand detected with open palm - set references
                    self.controller.set_robot_reference(self.robot_reference_pose)
                    self.first_command_ok = True
                    print("Hand detected! Control enabled.")
                    return
            
            # Show frame for feedback
            frame, _ = self.hand_vision.get_frame()
            if frame is not None:
                vis_frame = self.hand_vision.draw_landmarks(frame)
                self.cv2.putText(
                    vis_frame,
                    "Show OPEN PALM to start",
                    (10, 30),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2,
                )
                self.cv2.imshow("Hand Teleoperation", vis_frame)
                self.cv2.waitKey(1)
            
            time.sleep(0.033)
        
        print("Warning: Timeout waiting for hand detection. Starting anyway.")
        self.first_command_ok = True
    
    def step(self) -> None:
        """Execute one step of the teleoperation loop.
        
        This method:
        1. Updates hand tracking
        2. Gets controller pose
        3. Sends commands to robot
        4. Updates visualization
        """
        if not self.is_running:
            return
        
        if self.is_paused:
            self._handle_paused_state()
            return
        
        # Update hand vision
        hand_detected = self.hand_vision.update()
        
        if not hand_detected:
            self._handle_no_detection()
            return
        
        # Update controller and get pose
        pose = self.controller.get_controller_pose()
        
        if pose is not None and self.controller.is_control_enabled():
            # Check if control just became enabled
            if self.controller_previous_pose is None:
                self.controller.set_robot_reference(self.robot.fk(self.arm))
            
            # Send pose to robot
            self.robot.go_to_pose(pose, self.arm)
            self.controller_previous_pose = pose
            
            # Handle gripper
            self._handle_gripper()
        
        # Update visualization
        if self.show_visualization:
            self._update_visualization()
    
    def _handle_paused_state(self) -> None:
        """Handle teleoperation while paused."""
        # Still update visualization but don't send commands
        self.hand_vision.update()
        
        if self.show_visualization:
            frame, _ = self.hand_vision.get_frame()
            if frame is not None:
                vis_frame = self.hand_vision.draw_landmarks(frame)
                self.cv2.putText(
                    vis_frame,
                    "PAUSED - Press 'p' to resume",
                    (10, 30),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                self.cv2.imshow("Hand Teleoperation", vis_frame)
                self.cv2.waitKey(1)
    
    def _handle_no_detection(self) -> None:
        """Handle case when no hand is detected."""
        if self.show_visualization:
            frame, _ = self.hand_vision.get_frame()
            if frame is not None:
                self.cv2.putText(
                    frame,
                    "No hand detected",
                    (10, 30),
                    self.cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2,
                )
                self.cv2.imshow("Hand Teleoperation", frame)
                self.cv2.waitKey(1)
    
    def _handle_gripper(self) -> None:
        """Handle gripper commands based on hand gestures."""
        gripper_command = self.controller.get_gripper_command()
        
        if gripper_command is not None:
            # Convert to joint command (0-100 range)
            if gripper_command == 0:  # Close
                self.robot.move_gripper(self.arm, with_joint_command=False, command=0)
            elif gripper_command == 1:  # Open
                self.robot.move_gripper(self.arm, with_joint_command=False, command=1)
        else:
            # Proportional gripper control based on pinch distance
            gripper_value = self.controller.get_gripper_value() * 100  # Convert to 0-100
            self.robot.move_gripper(self.arm, with_joint_command=True, command=gripper_value)
    
    def _update_visualization(self) -> None:
        """Update the visualization window."""
        frame, _ = self.hand_vision.get_frame()
        if frame is None:
            return
        
        vis_frame = self.hand_vision.draw_landmarks(frame)
        
        # Add status information
        status = "ENABLED" if self.controller.is_control_enabled() else "DISABLED"
        gesture = self.controller.get_gesture().name
        gripper = self.controller.get_gripper_value()
        
        # Status text
        self.cv2.putText(
            vis_frame,
            f"Control: {status} | Gesture: {gesture}",
            (10, 30),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0) if status == "ENABLED" else (0, 0, 255),
            2,
        )
        
        # Gripper text
        self.cv2.putText(
            vis_frame,
            f"Gripper: {gripper:.2f}",
            (10, 60),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
        )
        
        # Position text
        if self.controller_previous_pose is not None:
            pos = self.controller_previous_pose[:3, 3]
            self.cv2.putText(
                vis_frame,
                f"Pos: [{pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f}]",
                (10, 90),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (200, 200, 200),
                1,
            )
        
        # Scaling info
        self.cv2.putText(
            vis_frame,
            f"Scale: pos={self.controller_config.position_scale:.1f}, rot={self.controller_config.rotation_scale:.1f}",
            (10, vis_frame.shape[0] - 10),
            self.cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
        )
        
        self.cv2.imshow("Hand Teleoperation", vis_frame)
        self.cv2.waitKey(1)
    
    def _listen_keyboard(self) -> None:
        """Listen for keyboard events in a separate thread."""
        with keyboard.Listener(on_press=self._on_key_press) as listener:
            listener.join()
    
    def _on_key_press(self, key) -> None:
        """Handle keyboard key press events.
        
        Args:
            key: The key that was pressed
        """
        try:
            char = key.char if hasattr(key, 'char') else None
            
            if char == 'p':
                # Toggle pause
                self.is_paused = not self.is_paused
                if self.is_paused:
                    print("Teleoperation PAUSED")
                else:
                    print("Teleoperation RESUMED")
                    # Reset reference when resuming
                    self._reset_references()
            
            elif char == 'c':
                # Calibrate
                print("Calibrating hand tracker...")
                self.is_paused = True
                self.hand_vision.calibrate()
                self.is_paused = False
                print("Calibration complete")
            
            elif char == 'r':
                # Reset references
                print("Resetting reference poses...")
                self._reset_references()
            
            elif char == 'q':
                # Quit
                print("Quitting teleoperation...")
                self.is_running = False
            
            elif char == '+' or char == '=':
                # Increase position scale
                self.controller_config.position_scale += 0.1
                self.controller.config.position_scale = self.controller_config.position_scale
                print(f"Position scale: {self.controller_config.position_scale:.1f}")
            
            elif char == '-':
                # Decrease position scale
                self.controller_config.position_scale = max(0.1, self.controller_config.position_scale - 0.1)
                self.controller.config.position_scale = self.controller_config.position_scale
                print(f"Position scale: {self.controller_config.position_scale:.1f}")
            
            elif char == ']':
                # Increase rotation scale
                self.controller_config.rotation_scale += 0.1
                print(f"Rotation scale: {self.controller_config.rotation_scale:.1f}")
            
            elif char == '[':
                # Decrease rotation scale
                self.controller_config.rotation_scale = max(0.1, self.controller_config.rotation_scale - 0.1)
                print(f"Rotation scale: {self.controller_config.rotation_scale:.1f}")
            
            elif char == 'v':
                # Toggle visualization
                self.show_visualization = not self.show_visualization
                print(f"Visualization: {'ON' if self.show_visualization else 'OFF'}")
        
        except AttributeError:
            pass  # Special key pressed
    
    def _reset_references(self) -> None:
        """Reset the reference poses for delta control."""
        self.robot_reference_pose = self.robot.fk(self.arm)
        self.controller.set_robot_reference(self.robot_reference_pose)
        self.controller.reset()
        print("References reset")
    
    def run(self, frequency: float = 30.0) -> None:
        """Run the teleoperation loop.
        
        Args:
            frequency: Loop frequency in Hz
        """
        period = 1.0 / frequency
        
        print(f"Starting teleoperation loop at {frequency} Hz")
        
        try:
            while self.is_running:
                start_time = time.time()
                
                self.step()
                
                # Maintain loop frequency
                elapsed = time.time() - start_time
                if elapsed < period:
                    time.sleep(period - elapsed)
        
        except KeyboardInterrupt:
            print("\nKeyboard interrupt received")
        
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop the teleoperation and cleanup."""
        print("Stopping teleoperation...")
        
        self.is_running = False
        
        # Stop robot
        if self.robot is not None:
            self.robot.stop()
        
        # Stop controller
        if self.controller is not None:
            self.controller.stop()
        
        # Close visualization
        self.cv2.destroyAllWindows()
        
        print("Teleoperation stopped")


class TeleoperationHandDual(Teleoperation):
    """Dual arm teleoperation using both hands.
    
    This class extends hand teleoperation to support controlling
    two arms simultaneously using both hands.
    
    Note: This requires a robot with two arms (e.g., Reachy2).
    For SO-101 single arm, use TeleoperationHand instead.
    """
    
    def __init__(
        self,
        robot_ip: str = "localhost",
        camera_id: int = 0,
        mirror_mode: bool = False,
    ) -> None:
        """Initialize dual arm hand teleoperation.
        
        Args:
            robot_ip: IP address of the robot
            camera_id: Camera device ID
            mirror_mode: If True, mirror hand movements
        """
        super().__init__()
        
        self.mirror_mode = mirror_mode
        
        # Initialize camera
        self.camera = RGBCamera(camera_id=camera_id)
        self.cv2 = self.camera.cv2
        
        # Tracker configuration for two hands
        self.tracker_config = HandTrackerConfig(
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5,
            use_delta_control=True,
            position_scale=2.0,
        )
        
        # Controller configuration
        self.controller_config = HandControllerConfig(
            use_delta_control=True,
            position_scale=1.5,
            rotation_scale=1.0,
            max_step_distance=0.05,
            smoothing_factor=0.7,
        )
        
        # Initialize hand vision
        self.hand_vision = HandVision(self.camera, self.tracker_config)
        
        # Initialize controllers for both arms
        self.controllers = {
            LEFT_ARM: ArmHandController(self.hand_vision, arm=LEFT_ARM, config=self.controller_config),
            RIGHT_ARM: ArmHandController(self.hand_vision, arm=RIGHT_ARM, config=self.controller_config),
        }
        
        # State
        self.is_initialized = False
        self.is_paused = False
        self.is_running = True
        
        # Previous poses
        self.controller_previous_pose = {
            LEFT_ARM: None,
            RIGHT_ARM: None,
        }
        
        print("Dual Hand Teleoperation initialized")
    
    def init_teleoperation(self) -> None:
        """Initialize dual arm teleoperation."""
        print("Initializing dual arm teleoperation...")
        
        # Initialize robot
        self.robot.init_robot()
        
        # Get initial robot poses
        for arm in [LEFT_ARM, RIGHT_ARM]:
            robot_pose = self.robot.fk(arm)
            self.controllers[arm].set_robot_reference(robot_pose)
            self.controller_previous_pose[arm] = robot_pose
        
        # Start keyboard listener
        keyboard_thread = threading.Thread(target=self._listen_keyboard, daemon=True)
        keyboard_thread.start()
        
        self.is_initialized = True
        print("Dual arm teleoperation initialized")
    
    def step(self) -> None:
        """Execute one step of dual arm teleoperation."""
        if not self.is_running or self.is_paused:
            return
        
        # Update hand vision
        if not self.hand_vision.update():
            return
        
        # Process each arm
        for arm, controller in self.controllers.items():
            pose = controller.get_controller_pose()
            
            if pose is not None and controller.is_control_enabled():
                self.robot.go_to_pose(pose, arm)
                self.controller_previous_pose[arm] = pose
                
                # Handle gripper
                gripper_command = controller.get_gripper_command()
                if gripper_command is not None:
                    self.robot.move_gripper(arm, with_joint_command=False, command=gripper_command)
        
        # Update visualization
        self._update_visualization()
    
    def _update_visualization(self) -> None:
        """Update visualization for dual arm control."""
        frame, _ = self.hand_vision.get_frame()
        if frame is None:
            return
        
        vis_frame = self.hand_vision.draw_landmarks(frame)
        
        # Add status for each arm
        y_offset = 30
        for arm, controller in self.controllers.items():
            status = "ON" if controller.is_control_enabled() else "OFF"
            color = (0, 255, 0) if status == "ON" else (0, 0, 255)
            
            self.cv2.putText(
                vis_frame,
                f"{arm}: {status} | Grip: {controller.get_gripper_value():.2f}",
                (10, y_offset),
                self.cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
            )
            y_offset += 25
        
        self.cv2.imshow("Dual Hand Teleoperation", vis_frame)
        self.cv2.waitKey(1)
    
    def _listen_keyboard(self) -> None:
        """Listen for keyboard events."""
        with keyboard.Listener(on_press=self._on_key_press) as listener:
            listener.join()
    
    def _on_key_press(self, key) -> None:
        """Handle key press events."""
        try:
            char = key.char if hasattr(key, 'char') else None
            
            if char == 'p':
                self.is_paused = not self.is_paused
                print(f"Teleoperation {'PAUSED' if self.is_paused else 'RESUMED'}")
            
            elif char == 'q':
                self.is_running = False
            
            elif char == 'r':
                for arm in [LEFT_ARM, RIGHT_ARM]:
                    robot_pose = self.robot.fk(arm)
                    self.controllers[arm].set_robot_reference(robot_pose)
                    self.controllers[arm].reset()
                print("References reset")
        
        except AttributeError:
            pass
    
    def run(self, frequency: float = 30.0) -> None:
        """Run the dual arm teleoperation loop."""
        period = 1.0 / frequency
        
        try:
            while self.is_running:
                start_time = time.time()
                self.step()
                elapsed = time.time() - start_time
                if elapsed < period:
                    time.sleep(period - elapsed)
        
        except KeyboardInterrupt:
            pass
        
        finally:
            self.stop()
    
    def stop(self) -> None:
        """Stop dual arm teleoperation."""
        self.is_running = False
        
        if self.robot is not None:
            self.robot.stop()
        
        for controller in self.controllers.values():
            controller.stop()
        
        self.cv2.destroyAllWindows()


# Main entry point for testing
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Hand Teleoperation for SO-101")
    parser.add_argument("--robot-ip", type=str, default="localhost", help="Robot IP address")
    parser.add_argument("--camera-id", type=int, default=0, help="Camera device ID")
    parser.add_argument("--arm", type=str, default="r_arm", choices=["r_arm", "l_arm"], help="Arm to control")
    parser.add_argument("--mirror", action="store_true", help="Enable mirror mode")
    parser.add_argument("--frequency", type=float, default=30.0, help="Control loop frequency")
    
    args = parser.parse_args()
    
    print("=" * 60)
    print("SO-101 Hand Teleoperation")
    print("=" * 60)
    print(f"Robot IP: {args.robot_ip}")
    print(f"Camera ID: {args.camera_id}")
    print(f"Arm: {args.arm}")
    print(f"Mirror Mode: {args.mirror}")
    print(f"Frequency: {args.frequency} Hz")
    print("=" * 60)
    
    # Create teleoperation instance
    teleop = TeleoperationHand(
        robot_ip=args.robot_ip,
        camera_id=args.camera_id,
        arm=args.arm,
        mirror_mode=args.mirror,
    )
    
    # Initialize and run
    teleop.init_teleoperation()
    teleop.run(frequency=args.frequency)
