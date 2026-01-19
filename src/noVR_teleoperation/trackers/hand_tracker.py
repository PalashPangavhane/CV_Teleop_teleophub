"""
Hand Tracker Module for RGB-based Teleoperation.

This module provides hand tracking capabilities using MediaPipe Hands
for controlling robot arms through hand gestures and movements.

IMPORTANT LIMITATIONS:
- MediaPipe's z-coordinate is NOT real depth - it's relative depth in normalized image space
- This tracker is suitable for DELTA/RELATIVE control, NOT absolute positioning
- For precise absolute positioning, use RGBD camera with depth sensor
"""

import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Optional, Tuple

import numpy as np

from trackers.cameras.camera import Camera  # type: ignore
from trackers.filters.filters import KalmanFilter3D, MedianFilter, RotationSmoother  # type: ignore
from trackers.tracker import Tracker, TrackerType  # type: ignore
from utils import make_homogenous_matrix_from_rotation_matrix  # type: ignore


# MediaPipe Hand Landmark indices
class HandLandmark:
    """MediaPipe Hand Landmark indices."""
    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


class Handedness(Enum):
    """Hand side enumeration."""
    LEFT = auto()
    RIGHT = auto()


class GestureType(Enum):
    """Recognized gesture types for control."""
    NONE = auto()
    PINCH = auto()           # Thumb + Index pinch for gripper
    FIST = auto()            # Closed fist - stop/disable
    OPEN_PALM = auto()       # Open palm - enable control
    POINT = auto()           # Pointing gesture
    THUMBS_UP = auto()       # Confirmation gesture
    THUMBS_DOWN = auto()     # Cancel gesture


@dataclass
class HandState:
    """State container for a tracked hand.
    
    Note: landmarks_3d z-values are MediaPipe's relative depth estimation,
    NOT actual metric depth. Suitable for relative/delta control only.
    """
    detected: bool = False
    handedness: Optional[Handedness] = None
    landmarks_2d: Optional[np.ndarray] = None  # Shape: (21, 2)
    landmarks_3d: Optional[np.ndarray] = None  # Shape: (21, 3) - Z is RELATIVE depth
    wrist_position: Optional[np.ndarray] = None  # 3D position (approximate)
    palm_position: Optional[np.ndarray] = None  # 3D position (approximate)
    palm_normal: Optional[np.ndarray] = None  # Palm facing direction
    hand_orientation: Optional[np.ndarray] = None  # 3x3 rotation matrix
    pose_matrix: Optional[np.ndarray] = None  # 4x4 homogeneous transform (approximate)
    gripper_opening: float = 1.0  # 0.0 = closed, 1.0 = open
    gesture: GestureType = GestureType.NONE
    confidence: float = 0.0
    timestamp: float = field(default_factory=time.time)


@dataclass  
class HandTrackerConfig:
    """Configuration for hand tracker."""
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5
    model_complexity: int = 1  # 0 = lite, 1 = full
    
    # Workspace scaling (converts normalized coords to approximate meters)
    # WARNING: This is approximate since MediaPipe z is not real depth
    workspace_scale: float = 0.5  # meters (approximate)
    workspace_offset: np.ndarray = field(default_factory=lambda: np.array([0.3, 0.0, 0.0]))
    
    # Gripper thresholds (in normalized MediaPipe coordinates)
    pinch_threshold_close: float = 0.05  # Distance for closed gripper
    pinch_threshold_open: float = 0.12   # Distance for open gripper
    
    # Smoothing parameters
    use_kalman_filter: bool = True
    use_rotation_smoothing: bool = True
    median_filter_size: int = 5
    
    # Control mode - MUST be True for RGB-only (no real depth)
    use_delta_control: bool = True  # Recommended True since z is not real depth
    
    # Camera intrinsics (optional, for future PnP-based pose estimation)
    use_camera_intrinsics: bool = False
    
    # Position scaling for delta control
    position_scale: float = 2.0  # Scale hand movements to robot movements


class HandVision:
    """Computer vision class for hand detection using MediaPipe.
    
    Uses RGB camera only with MediaPipe Hands for hand detection and tracking.
    
    LIMITATIONS:
    - MediaPipe z is relative depth, not metric depth
    - Best suited for delta/relative control
    - Absolute positioning accuracy is limited without depth sensor
    """
    
    def __init__(self, camera: Camera, config: Optional[HandTrackerConfig] = None) -> None:
        """Initialize hand vision processing.
        
        Args:
            camera: Camera instance for frame capture (should be RGB camera)
            config: Configuration for hand tracking
        """
        self.camera = camera
        self.config = config or HandTrackerConfig()
        self.image_shape = self.camera.image_shape
        
        # Import OpenCV
        self.cv2 = self.camera.cv2
        
        # Camera intrinsics (optional, for future improvements)
        self.camera_matrix: Optional[np.ndarray] = None
        self.dist_coeffs: Optional[np.ndarray] = None
        if self.config.use_camera_intrinsics:
            self._load_camera_intrinsics()
        
        # Initialize MediaPipe Hands
        import mediapipe as mp  # type: ignore
        self.mp = mp
        self.mp_hands = mp.solutions.hands
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self.config.max_num_hands,
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
            model_complexity=self.config.model_complexity,
        )
        
        # Hand states
        self.left_hand = HandState()
        self.right_hand = HandState()
        
        # Calibration data
        self.reference_hand_size: Optional[float] = None
        self.is_calibrated = False
        
        print("Hand Vision initialized (RGB-only mode)")
        print("NOTE: Using MediaPipe relative depth - suitable for delta control only")
    
    def _load_camera_intrinsics(self) -> None:
        """Load camera intrinsics if available.
        
        This enables potential future improvements like PnP-based pose estimation.
        """
        try:
            if hasattr(self.camera, 'camera_matrix') and self.camera.camera_matrix is not None:
                self.camera_matrix = self.camera.camera_matrix
            if hasattr(self.camera, 'dist_coeffs') and self.camera.dist_coeffs is not None:
                self.dist_coeffs = self.camera.dist_coeffs
            
            if self.camera_matrix is not None:
                print("Camera intrinsics loaded for potential PnP estimation")
            else:
                # Use default intrinsics based on image shape
                fx = fy = self.image_shape[1]  # Approximate focal length
                cx, cy = self.image_shape[1] / 2, self.image_shape[0] / 2
                self.camera_matrix = np.array([
                    [fx, 0, cx],
                    [0, fy, cy],
                    [0, 0, 1]
                ], dtype=np.float32)
                self.dist_coeffs = np.zeros(5, dtype=np.float32)
                print("Using default camera intrinsics (approximate)")
        except Exception as e:
            print(f"Could not load camera intrinsics: {e}")
            self.camera_matrix = None
            self.dist_coeffs = None
    
    def get_frame(self) -> Tuple[Optional[np.ndarray], float]:
        """Get the current color frame from camera.
        
        Returns:
            Tuple of (color_frame, timestamp)
        """
        if len(self.camera.color_frame) == 0:
            return None, time.time()
        return self.camera.color_frame[0], time.time()
    
    def process_frame(self, color_frame: np.ndarray) -> Any:
        """Process frame with MediaPipe Hands.
        
        Args:
            color_frame: BGR color frame
            
        Returns:
            MediaPipe hands results
        """
        rgb_frame = self.cv2.cvtColor(color_frame, self.cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.hands.process(rgb_frame)
        rgb_frame.flags.writeable = True
        return results
    
    def _extract_landmarks_2d(self, hand_landmarks) -> np.ndarray:
        """Extract 2D landmarks in pixel coordinates.
        
        Args:
            hand_landmarks: MediaPipe hand landmarks
            
        Returns:
            Array of shape (21, 2) with pixel coordinates
        """
        landmarks = np.array([
            (lm.x * self.image_shape[1], lm.y * self.image_shape[0])
            for lm in hand_landmarks.landmark
        ])
        return landmarks
    
    def _extract_landmarks_3d(self, hand_landmarks) -> np.ndarray:
        """Extract 3D landmarks (normalized coordinates from MediaPipe).
        
        WARNING: The z-coordinate is NOT real metric depth.
        It is relative depth in normalized image space.
        
        Args:
            hand_landmarks: MediaPipe hand landmarks
            
        Returns:
            Array of shape (21, 3) with normalized 3D coordinates
            (z is relative depth, not metric)
        """
        landmarks = np.array([
            (lm.x, lm.y, lm.z)
            for lm in hand_landmarks.landmark
        ])
        return landmarks
    
    def _compute_hand_orientation(self, landmarks_3d: np.ndarray) -> np.ndarray:
        """Compute hand orientation as a rotation matrix.
        
        Uses wrist, index MCP, and pinky MCP to define hand coordinate frame.
        
        Args:
            landmarks_3d: 3D hand landmarks
            
        Returns:
            3x3 rotation matrix
        """
        wrist = landmarks_3d[HandLandmark.WRIST]
        index_mcp = landmarks_3d[HandLandmark.INDEX_MCP]
        pinky_mcp = landmarks_3d[HandLandmark.PINKY_MCP]
        middle_mcp = landmarks_3d[HandLandmark.MIDDLE_MCP]
        
        # X-axis: from pinky to index (across palm)
        x_axis = index_mcp - pinky_mcp
        x_axis = x_axis / (np.linalg.norm(x_axis) + 1e-8)
        
        # Temporary Y-axis: from wrist to middle MCP
        y_temp = middle_mcp - wrist
        y_temp = y_temp / (np.linalg.norm(y_temp) + 1e-8)
        
        # Z-axis: palm normal (cross product)
        z_axis = np.cross(x_axis, y_temp)
        z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)
        
        # Recompute Y-axis to ensure orthogonality
        y_axis = np.cross(z_axis, x_axis)
        y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-8)
        
        rotation_matrix = np.column_stack([x_axis, y_axis, z_axis])
        return rotation_matrix
    
    def _compute_palm_position(self, landmarks_3d: np.ndarray) -> np.ndarray:
        """Compute palm center position.
        
        Args:
            landmarks_3d: 3D hand landmarks
            
        Returns:
            3D palm center position (z is approximate)
        """
        # Average of wrist and MCP joints
        palm_landmarks = [
            HandLandmark.WRIST,
            HandLandmark.INDEX_MCP,
            HandLandmark.MIDDLE_MCP,
            HandLandmark.RING_MCP,
            HandLandmark.PINKY_MCP,
        ]
        palm_center = np.mean([landmarks_3d[i] for i in palm_landmarks], axis=0)
        return palm_center
    
    def _compute_gripper_opening(self, landmarks_3d: np.ndarray) -> float:
        """Compute gripper opening from thumb-index pinch distance.
        
        Args:
            landmarks_3d: 3D hand landmarks (normalized coordinates)
            
        Returns:
            Gripper opening value (0.0 = closed, 1.0 = open)
        """
        thumb_tip = landmarks_3d[HandLandmark.THUMB_TIP]
        index_tip = landmarks_3d[HandLandmark.INDEX_TIP]
        
        # Compute distance in normalized space
        pinch_distance = np.linalg.norm(thumb_tip - index_tip)
        
        # Normalize to [0, 1] range
        opening = (pinch_distance - self.config.pinch_threshold_close) / (
            self.config.pinch_threshold_open - self.config.pinch_threshold_close
        )
        opening = np.clip(opening, 0.0, 1.0)
        
        return float(opening)
    
    def _detect_gesture(self, landmarks_3d: np.ndarray, gripper_opening: float) -> GestureType:
        """Detect hand gesture from landmarks.
        
        Args:
            landmarks_3d: 3D hand landmarks
            gripper_opening: Current gripper opening value
            
        Returns:
            Detected gesture type
        """
        # Get finger tip and MCP positions
        finger_tips = [
            landmarks_3d[HandLandmark.THUMB_TIP],
            landmarks_3d[HandLandmark.INDEX_TIP],
            landmarks_3d[HandLandmark.MIDDLE_TIP],
            landmarks_3d[HandLandmark.RING_TIP],
            landmarks_3d[HandLandmark.PINKY_TIP],
        ]
        
        finger_mcps = [
            landmarks_3d[HandLandmark.THUMB_MCP],
            landmarks_3d[HandLandmark.INDEX_MCP],
            landmarks_3d[HandLandmark.MIDDLE_MCP],
            landmarks_3d[HandLandmark.RING_MCP],
            landmarks_3d[HandLandmark.PINKY_MCP],
        ]
        
        wrist = landmarks_3d[HandLandmark.WRIST]
        
        # Check if fingers are extended (tip further from wrist than MCP)
        fingers_extended = []
        for i in range(5):
            tip_dist = np.linalg.norm(finger_tips[i] - wrist)
            mcp_dist = np.linalg.norm(finger_mcps[i] - wrist)
            fingers_extended.append(tip_dist > mcp_dist * 0.9)
        
        # Pinch gesture
        if gripper_opening < 0.3:
            return GestureType.PINCH
        
        # Open palm (all fingers extended)
        if all(fingers_extended):
            return GestureType.OPEN_PALM
        
        # Fist (no fingers extended)
        if not any(fingers_extended[1:]):  # Exclude thumb
            return GestureType.FIST
        
        # Point (only index extended)
        if fingers_extended[1] and not any(fingers_extended[2:]):
            return GestureType.POINT
        
        # Thumbs up (only thumb extended, hand roughly vertical)
        if fingers_extended[0] and not any(fingers_extended[1:]):
            thumb_vec = finger_tips[0] - finger_mcps[0]
            if thumb_vec[1] < -0.05:  # Thumb pointing up (negative Y in image coords)
                return GestureType.THUMBS_UP
            elif thumb_vec[1] > 0.05:  # Thumb pointing down
                return GestureType.THUMBS_DOWN
        
        return GestureType.NONE
    
    def _convert_to_workspace(self, landmarks_3d: np.ndarray) -> np.ndarray:
        """Convert normalized landmarks to approximate workspace coordinates.
        
        WARNING: MediaPipe's z-coordinate is NOT real metric depth.
        It represents relative depth in normalized image space.
        
        This conversion provides APPROXIMATE workspace coordinates suitable for:
        - Delta/relative control (recommended)
        - Gesture recognition
        - Relative hand movements
        
        NOT suitable for:
        - Absolute positioning without calibration
        - Precise metric measurements
        
        Args:
            landmarks_3d: Normalized 3D landmarks from MediaPipe
            
        Returns:
            Landmarks in approximate workspace coordinates (meters, approximate)
        """
        workspace_landmarks = landmarks_3d.copy()
        
        # Center around (0.5, 0.5) and scale
        # NOTE: Z scaling is approximate since MediaPipe z is relative
        workspace_landmarks[:, 0] = (landmarks_3d[:, 0] - 0.5) * self.config.workspace_scale
        workspace_landmarks[:, 1] = (landmarks_3d[:, 1] - 0.5) * self.config.workspace_scale
        workspace_landmarks[:, 2] = landmarks_3d[:, 2] * self.config.workspace_scale  # Approximate!
        
        # Apply offset
        workspace_landmarks += self.config.workspace_offset
        
        # Flip Y axis (image Y is down, robot Y is typically up or to the side)
        workspace_landmarks[:, 1] = -workspace_landmarks[:, 1]
        
        return workspace_landmarks
    
    def update(self) -> bool:
        """Update hand tracking from current camera frame.
        
        Returns:
            True if at least one hand was detected
        """
        color_frame, timestamp = self.get_frame()
        if color_frame is None:
            return False
        
        results = self.process_frame(color_frame)
        
        # Reset hand states
        self.left_hand = HandState(timestamp=timestamp)
        self.right_hand = HandState(timestamp=timestamp)
        
        if not results.multi_hand_landmarks:
            return False
        
        # Process each detected hand
        for hand_landmarks, handedness_info in zip(
            results.multi_hand_landmarks, 
            results.multi_handedness
        ):
            # Determine handedness
            hand_label = handedness_info.classification[0].label
            confidence = handedness_info.classification[0].score
            
            # Note: MediaPipe returns mirrored labels for selfie camera
            # "Left" in MediaPipe means user's right hand when using front camera
            is_left = hand_label == "Right"  # Flip for front-facing camera
            handedness = Handedness.LEFT if is_left else Handedness.RIGHT
            
            # Extract landmarks
            landmarks_2d = self._extract_landmarks_2d(hand_landmarks)
            landmarks_3d = self._extract_landmarks_3d(hand_landmarks)
            
            # Convert to workspace coordinates (approximate)
            workspace_landmarks = self._convert_to_workspace(landmarks_3d)
            
            # Compute hand properties
            wrist_position = workspace_landmarks[HandLandmark.WRIST]
            palm_position = self._compute_palm_position(workspace_landmarks)
            hand_orientation = self._compute_hand_orientation(workspace_landmarks)
            palm_normal = hand_orientation[:, 2]  # Z-axis is palm normal
            
            # Compute gripper and gesture (use normalized landmarks for consistency)
            gripper_opening = self._compute_gripper_opening(landmarks_3d)
            gesture = self._detect_gesture(landmarks_3d, gripper_opening)
            
            # Build pose matrix
            pose_matrix = make_homogenous_matrix_from_rotation_matrix(
                hand_orientation, palm_position
            )
            
            # Create hand state
            hand_state = HandState(
                detected=True,
                handedness=handedness,
                landmarks_2d=landmarks_2d,
                landmarks_3d=workspace_landmarks,
                wrist_position=wrist_position,
                palm_position=palm_position,
                palm_normal=palm_normal,
                hand_orientation=hand_orientation,
                pose_matrix=pose_matrix,
                gripper_opening=gripper_opening,
                gesture=gesture,
                confidence=confidence,
                timestamp=timestamp,
            )
            
            # Assign to appropriate hand
            if handedness == Handedness.LEFT:
                self.left_hand = hand_state
            else:
                self.right_hand = hand_state
        
        return True
    
    def calibrate(self, num_frames: int = 30) -> bool:
        """Calibrate hand tracking by measuring reference hand size.
        
        Args:
            num_frames: Number of frames to average for calibration
            
        Returns:
            True if calibration succeeded
        """
        hand_sizes = []
        
        print("Calibrating hand tracker... Please show your open hand.")
        
        for _ in range(num_frames):
            if self.update():
                for hand in [self.left_hand, self.right_hand]:
                    if hand.detected and hand.landmarks_3d is not None:
                        # Measure hand size as wrist to middle fingertip distance
                        wrist = hand.landmarks_3d[HandLandmark.WRIST]
                        middle_tip = hand.landmarks_3d[HandLandmark.MIDDLE_TIP]
                        hand_size = np.linalg.norm(middle_tip - wrist)
                        hand_sizes.append(hand_size)
            time.sleep(0.033)  # ~30 FPS
        
        if len(hand_sizes) < num_frames // 2:
            print("Calibration failed: not enough hand detections")
            return False
        
        self.reference_hand_size = np.median(hand_sizes)
        self.is_calibrated = True
        print(f"Calibration complete. Reference hand size: {self.reference_hand_size:.3f}")
        return True
    
    def draw_landmarks(
        self, 
        frame: np.ndarray,
        draw_connections: bool = True,
        draw_info: bool = True,
    ) -> np.ndarray:
        """Draw hand landmarks on frame for visualization.
        
        Args:
            frame: Color frame to draw on
            draw_connections: Whether to draw finger connections
            draw_info: Whether to draw text info
            
        Returns:
            Frame with landmarks drawn
        """
        output = frame.copy()
        
        for hand_state, color in [(self.left_hand, (0, 255, 0)), (self.right_hand, (0, 0, 255))]:
            if not hand_state.detected or hand_state.landmarks_2d is None:
                continue
            
            landmarks = hand_state.landmarks_2d
            
            # Draw landmarks
            for i, (x, y) in enumerate(landmarks):
                self.cv2.circle(output, (int(x), int(y)), 4, color, -1)
            
            # Draw connections
            if draw_connections:
                connections = [
                    # Thumb
                    (0, 1), (1, 2), (2, 3), (3, 4),
                    # Index
                    (0, 5), (5, 6), (6, 7), (7, 8),
                    # Middle
                    (0, 9), (9, 10), (10, 11), (11, 12),
                    # Ring
                    (0, 13), (13, 14), (14, 15), (15, 16),
                    # Pinky
                    (0, 17), (17, 18), (18, 19), (19, 20),
                    # Palm
                    (5, 9), (9, 13), (13, 17),
                ]
                for start, end in connections:
                    pt1 = (int(landmarks[start][0]), int(landmarks[start][1]))
                    pt2 = (int(landmarks[end][0]), int(landmarks[end][1]))
                    self.cv2.line(output, pt1, pt2, color, 2)
            
            # Draw info
            if draw_info:
                hand_name = "Left" if hand_state.handedness == Handedness.LEFT else "Right"
                wrist = landmarks[HandLandmark.WRIST]
                
                info_text = f"{hand_name}: {hand_state.gesture.name}"
                self.cv2.putText(
                    output, info_text,
                    (int(wrist[0]) - 50, int(wrist[1]) - 20),
                    self.cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
                )
                
                gripper_text = f"Grip: {hand_state.gripper_opening:.2f}"
                self.cv2.putText(
                    output, gripper_text,
                    (int(wrist[0]) - 50, int(wrist[1]) - 5),
                    self.cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1
                )
        
        return output
    
    def stop(self) -> None:
        """Release resources."""
        self.hands.close()
        self.camera.stop()


class HandTracker(Tracker):
    """Hand tracker for teleoperation using RGB camera.
    
    This class provides filtered hand pose tracking suitable for
    controlling a robot arm through hand movements.
    
    IMPORTANT: This tracker uses RGB-only input with MediaPipe.
    - Best suited for DELTA/RELATIVE control
    - Absolute positioning is approximate only
    - For precise absolute control, use RGBD tracker
    """
    
    def __init__(
        self, 
        hand_vision: HandVision,
        arm: str = "r_arm",
        use_palm_position: bool = True,
    ) -> None:
        """Initialize hand tracker.
        
        Args:
            hand_vision: HandVision instance for hand detection
            arm: Which arm to control ("l_arm" or "r_arm")
            use_palm_position: If True, use palm center; if False, use wrist
        """
        super().__init__()
        self.hand_vision = hand_vision
        self.arm = arm
        self.use_palm_position = use_palm_position
        
        # Use appropriate tracker type for RGB-only
        # Check if RGB type exists, otherwise document the limitation
        if hasattr(TrackerType, 'RGB'):
            self.tracker_type = TrackerType.RGB
        elif hasattr(TrackerType, 'HAND'):
            self.tracker_type = TrackerType.HAND
        else:
            # Fallback - should update tracker.py to add RGB/HAND type
            self.tracker_type = TrackerType.RGBD
            print("WARNING: TrackerType.RGB not found in tracker.py")
            print("Consider adding: RGB = auto() or HAND = auto() to TrackerType enum")
        
        # Determine which hand to track based on arm
        self.target_handedness = Handedness.LEFT if arm == "l_arm" else Handedness.RIGHT
        
        # Filters for smoothing
        config = hand_vision.config
        if config.use_kalman_filter:
            self.position_filter = KalmanFilter3D()
        else:
            self.position_filter = None
        
        if config.use_rotation_smoothing:
            self.rotation_smoother = RotationSmoother()
        else:
            self.rotation_smoother = None
        
        self.gripper_filter = MedianFilter(size=config.median_filter_size)
        
        # State
        self.tracker_pose: Optional[np.ndarray] = None
        self.gripper_opening: float = 1.0
        self.gesture: GestureType = GestureType.NONE
        self.is_enabled: bool = False
        self.confidence: float = 0.0
        
        # Reference poses for delta computation (REQUIRED for RGB-only mode)
        self.reference_pose: Optional[np.ndarray] = None  # Hand reference when enabled
        self.robot_reference_pose: Optional[np.ndarray] = None  # Robot EE pose when enabled
        self.use_delta_mode: bool = config.use_delta_control
        
        # Position scaling
        self.position_scale: float = config.position_scale
        
        if not self.use_delta_mode:
            print("WARNING: Absolute positioning mode with RGB-only has limited accuracy")
            print("Recommend setting use_delta_control=True in config")
    
    def get_hand_state(self) -> HandState:
        """Get the current state of the tracked hand.
        
        Returns:
            HandState for the target hand
        """
        if self.target_handedness == Handedness.LEFT:
            return self.hand_vision.left_hand
        else:
            return self.hand_vision.right_hand
    
    def update_tracker_pose(self) -> bool:
        """Update tracker pose from hand vision.
        
        Returns:
            True if pose was successfully updated
        """
        hand_state = self.get_hand_state()
        
        if not hand_state.detected:
            return False
        
        # Get position
        if self.use_palm_position:
            position = hand_state.palm_position
        else:
            position = hand_state.wrist_position
        
        if position is None:
            return False
        
        # Apply position filter
        if self.position_filter is not None:
            position = self.position_filter.update(position)
        
        # Get orientation
        orientation = hand_state.hand_orientation
        if orientation is None:
            return False
        
        # Apply rotation smoothing
        if self.rotation_smoother is not None:
            orientation = self.rotation_smoother.update(orientation)
        
        # Build pose matrix
        self.tracker_pose = make_homogenous_matrix_from_rotation_matrix(orientation, position)
        
        # Update gripper
        gripper_raw = hand_state.gripper_opening
        self.gripper_opening = self.gripper_filter.update(gripper_raw)
        
        # Update gesture and control state
        self.gesture = hand_state.gesture
        self.confidence = hand_state.confidence
        
        # Enable/disable based on gesture
        if self.gesture == GestureType.OPEN_PALM:
            if not self.is_enabled:
                # Latch reference pose when enabling
                self.reference_pose = self.tracker_pose.copy()
                # Note: robot_reference_pose should be set by controller
            self.is_enabled = True
        elif self.gesture == GestureType.FIST:
            self.is_enabled = False
            self.reference_pose = None
            self.robot_reference_pose = None
        
        return True
    
    def set_robot_reference(self, robot_pose: np.ndarray) -> None:
        """Set the robot reference pose for delta control.
        
        MUST be called by the controller when control is enabled.
        
        Args:
            robot_pose: Current robot end-effector pose (4x4 matrix)
        """
        self.robot_reference_pose = robot_pose.copy()
    
    def get_delta_pose(self) -> Optional[np.ndarray]:
        """Get pose delta from reference (for relative control).
        
        This is the RECOMMENDED way to use this tracker since
        MediaPipe z is not real depth.
        
        Returns:
            4x4 delta transformation matrix, or None if not available
        """
        if self.tracker_pose is None or self.reference_pose is None:
            return None
        
        # Compute delta: T_delta = T_ref^(-1) * T_current
        ref_inv = np.linalg.inv(self.reference_pose)
        delta = ref_inv @ self.tracker_pose
        
        # Scale position delta
        delta[:3, 3] *= self.position_scale
        
        return delta
    
    def get_target_pose(self, robot_reference: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Get target pose for robot by applying delta to robot reference.
        
        Args:
            robot_reference: Current robot end-effector pose (4x4 matrix)
                           If None, uses stored robot_reference_pose
            
        Returns:
            Target robot pose (4x4 matrix), or None if not available
        """
        if not self.use_delta_mode:
            # Direct mapping (NOT RECOMMENDED for RGB-only)
            return self.tracker_pose
        
        # Use provided reference or stored reference
        ref = robot_reference if robot_reference is not None else self.robot_reference_pose
        if ref is None:
            return None
        
        delta = self.get_delta_pose()
        if delta is None:
            return None
        
        # Apply delta to robot reference
        target = ref @ delta
        return target
    
    def reset_reference(self) -> None:
        """Reset reference pose to current pose."""
        if self.tracker_pose is not None:
            self.reference_pose = self.tracker_pose.copy()
    
    def get_gripper_command(self, as_percentage: bool = True) -> float:
        """Get gripper command value.
        
        Args:
            as_percentage: If True, return 0-100; if False, return 0-1
            
        Returns:
            Gripper command value
        """
        if as_percentage:
            return self.gripper_opening * 100.0
        return self.gripper_opening


class DualHandTracker:
    """Tracker for both hands simultaneously."""
    
    def __init__(self, hand_vision: HandVision) -> None:
        """Initialize dual hand tracker.
        
        Args:
            hand_vision: HandVision instance for hand detection
        """
        self.hand_vision = hand_vision
        
        self.left_tracker = HandTracker(hand_vision, arm="l_arm")
        self.right_tracker = HandTracker(hand_vision, arm="r_arm")
    
    def update(self) -> bool:
        """Update both hand trackers.
        
        Returns:
            True if at least one hand was updated
        """
        # Update vision first
        vision_updated = self.hand_vision.update()
        
        if not vision_updated:
            return False
        
        # Update individual trackers
        left_updated = self.left_tracker.update_tracker_pose()
        right_updated = self.right_tracker.update_tracker_pose()
        
        return left_updated or right_updated
    
    def get_tracker(self, arm: str) -> HandTracker:
        """Get tracker for specified arm.
        
        Args:
            arm: "l_arm" or "r_arm"
            
        Returns:
            HandTracker for the specified arm
        """
        if arm == "l_arm":
            return self.left_tracker
        return self.right_tracker


# Standalone test
if __name__ == "__main__":
    import cv2  # type: ignore
    from trackers.cameras.rgb import RGBCamera  # type: ignore
    
    # Initialize RGB camera (USB webcam)
    camera = RGBCamera()
    
    # Initialize hand vision
    config = HandTrackerConfig(
        max_num_hands=2,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.5,
        use_delta_control=True,  # REQUIRED for RGB-only (no real depth)
        position_scale=2.0,
    )
    hand_vision = HandVision(camera, config)
    
    # Initialize dual hand tracker
    dual_tracker = DualHandTracker(hand_vision)
    
    print("=" * 60)
    print("Hand Tracking Test (RGB-only)")
    print("=" * 60)
    print("Controls:")
    print("  - Open palm: Enable control")
    print("  - Closed fist: Disable control")
    print("  - Pinch (thumb+index): Close gripper")
    print("  - 'q': Quit")
    print("  - 'c': Calibrate")
    print("=" * 60)
    print("NOTE: Using delta control mode (RGB has no real depth)")
    print("=" * 60)
    
    time.sleep(2)  # Wait for camera to warm up
    
    while True:
        # Update tracking
        if dual_tracker.update():
            # Get frame and draw
            frame, _ = hand_vision.get_frame()
            if frame is not None:
                vis_frame = hand_vision.draw_landmarks(frame)
                
                # Draw tracker info
                for arm, tracker in [("Left", dual_tracker.left_tracker), 
                                      ("Right", dual_tracker.right_tracker)]:
                    if tracker.tracker_pose is not None:
                        pos = tracker.tracker_pose[:3, 3]
                        enabled = "ON" if tracker.is_enabled else "OFF"
                        y_offset = 30 if arm == "Left" else 60
                        cv2.putText(
                            vis_frame,
                            f"{arm}: pos={pos.round(3)}, grip={tracker.gripper_opening:.2f}, {enabled}",
                            (10, y_offset),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                        )
                
                # Add mode indicator
                cv2.putText(
                    vis_frame,
                    "Mode: DELTA (RGB-only, approximate depth)",
                    (10, vis_frame.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1
                )
                
                cv2.imshow("Hand Tracking", vis_frame)
        else:
            # Show raw frame if no hands detected
            frame, _ = hand_vision.get_frame()
            if frame is not None:
                cv2.putText(frame, "No hands detected", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                cv2.imshow("Hand Tracking", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('c'):
            hand_vision.calibrate()
    
    hand_vision.stop()
    cv2.destroyAllWindows()
