# Hand Teleoperation System for SO-101

This document explains the RGB-based hand teleoperation system for controlling the SO-101 robot arm using MediaPipe hand tracking.

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [File Descriptions](#file-descriptions)
  - [hand_tracker.py](#hand_trackerpy---vision--tracking-layer)
  - [hand_controller.py](#hand_controllerpy---control-logic-bridge)
  - [teleoperation_hand.py](#teleoperation_handpy---main-orchestrator)
- [Data Flow](#data-flow)
- [Important Limitations](#important-limitations)
- [Control Gestures](#control-gestures)
- [Keyboard Controls](#keyboard-controls)
- [Configuration](#configuration)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)

---

## Overview

This system enables teleoperation of the SO-101 robot arm using only an RGB camera (USB webcam) and hand tracking via MediaPipe. The system uses **delta/relative control** mode, which maps hand movements relative to a reference pose to robot movements.

### Key Features

- **RGB-only tracking**: No depth sensor required
- **Gesture-based control**: Open palm to enable, fist to disable
- **Pinch-based gripper**: Thumb-index distance controls gripper
- **Real-time visualization**: See hand landmarks and status
- **Safety features**: Workspace limits, step size limits, smoothing

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                    teleoperation_hand.py                            │
│                   (Main Orchestrator)                               │
│  - Initializes all components                                       │
│  - Runs the main control loop                                       │
│  - Handles keyboard input                                           │
│  - Manages visualization                                            │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    hand_controller.py                               │
│                   (Control Logic Bridge)                            │
│  - Converts hand poses to robot commands                            │
│  - Applies safety limits & smoothing                                │
│  - Manages delta/relative control                                   │
│  - Handles gripper commands                                         │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    hand_tracker.py                                  │
│                   (Vision & Tracking)                               │
│  - Captures RGB camera frames                                       │
│  - Detects hands using MediaPipe                                    │
│  - Extracts hand pose & orientation                                 │
│  - Detects gestures (pinch, fist, open palm)                        │
│  - Computes gripper opening from pinch distance                     │
└─────────────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
┌─────────────────────────────────────────────────────────────────────┐
│                    robot.py (SO101 class)                           │
│                   (Robot Interface)                                 │
│  - Forward/Inverse Kinematics                                       │
│  - Sends joint commands to hardware                                 │
│  - Gripper control                                                  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## File Descriptions

### hand_tracker.py - Vision & Tracking Layer

**Location**: `trackers/hand_tracker.py`

**Purpose**: Handles all computer vision tasks - captures frames from RGB camera and uses MediaPipe to detect and track hands.

#### Key Classes

| Class | Description |
|-------|-------------|
| `HandTrackerConfig` | Configuration dataclass for MediaPipe and workspace settings |
| `HandVision` | Main vision processing - MediaPipe integration, landmark extraction |
| `HandTracker` | Wraps HandVision with filtering and delta control logic |
| `DualHandTracker` | Manages tracking for both hands simultaneously |
| `HandState` | Data container for tracked hand state |
| `GestureType` | Enum for recognized gestures |

#### Key Methods in HandVision

```python
def update(self) -> bool:
    """Update hand tracking from current camera frame."""
    # 1. Get frame from camera
    # 2. Process with MediaPipe
    # 3. Extract 21 landmarks per hand
    # 4. Compute hand pose, orientation, gripper opening
    # 5. Detect gesture
    # Returns True if hand detected
```

#### Hand Landmark Indices

```
WRIST = 0
THUMB_TIP = 4
INDEX_TIP = 8
MIDDLE_TIP = 12
RING_TIP = 16
PINKY_TIP = 20
```

---

### hand_controller.py - Control Logic Bridge

**Location**: `controllers/hand_controller.py`

**Purpose**: Converts raw hand tracking data into safe, usable robot commands. Bridges vision (hand_tracker) and execution (robot).

#### Key Classes

| Class | Description |
|-------|-------------|
| `HandControllerConfig` | Configuration for safety limits, scaling, smoothing |
| `ArmHandController` | Main controller - maps hand to robot arm |
| `DualArmHandController` | Manages two arm controllers |
| `HeadHandController` | Optional head control via gestures |

#### Processing Pipeline

```python
def get_controller_pose(self):
    # Step 1: Update tracking
    self.tracker.update_tracker_pose()
    
    # Step 2: Check enable state (via gesture)
    if not self.tracker.is_enabled:
        return self.former_pose  # Keep last safe pose
    
    # Step 3: Get raw pose from tracker
    raw_pose = self.tracker.get_target_pose()
    
    # Step 4: Convert frames (hand → robot coordinates)
    pose = self.convert_pose(raw_pose)
    
    # Step 5: Safety - workspace bounds
    if not self._is_pose_safe(pose):
        pose = self._clamp_to_workspace(pose)
    
    # Step 6: Safety - limit step size
    if self._is_too_far(pose, self.config.max_step_distance):
        pose = self._limit_step(pose)
    
    # Step 7: Apply smoothing
    pose = self._apply_smoothing(pose)
    
    return pose
```

#### Frame Transformation

```python
# Hand frame (MediaPipe): X=right, Y=down, Z=away from camera
# Robot frame (SO-101): Configured based on setup
T_hand_to_robot = np.array([
    [0, 0, -1],   # Robot X = -Hand Z (forward)
    [-1, 0, 0],   # Robot Y = -Hand X
    [0, 1, 0],    # Robot Z = Hand Y
])
```

---

### teleoperation_hand.py - Main Orchestrator

**Location**: `teleoperation_modes/teleoperation_hand.py`

**Purpose**: Top-level component that ties everything together. Manages teleoperation session, initialization, control loop, user input, and visualization.

#### Key Class: TeleoperationHand

```python
class TeleoperationHand(Teleoperation):
    def __init__(self, robot_ip, camera_id, arm, mirror_mode):
        # 1. Create robot instance
        self.robot = SO101(robot_ip, mirror_mode)
        
        # 2. Create camera
        self.camera = RGBCamera(camera_id)
        
        # 3. Create hand vision (tracker layer)
        self.hand_vision = HandVision(self.camera, tracker_config)
        
        # 4. Create controller (control layer)
        self.controller = ArmHandController(self.hand_vision, arm, config)
```

#### Main Control Loop

```python
def step(self):
    # 1. Handle pause state
    if self.is_paused:
        self._handle_paused_state()
        return
    
    # 2. Update hand tracking
    hand_detected = self.hand_vision.update()
    if not hand_detected:
        self._handle_no_detection()
        return
    
    # 3. Get controller pose (filtered, safe)
    pose = self.controller.get_controller_pose()
    
    # 4. Send to robot if enabled
    if pose is not None and self.controller.is_control_enabled():
        self.robot.go_to_pose(pose, self.arm)
        self._handle_gripper()
    
    # 5. Update visualization
    self._update_visualization()
```

---

## Data Flow

```
1. Camera captures frame
   └─→ hand_tracker.HandVision.update()
       └─→ MediaPipe detects hand
           └─→ Extracts 21 landmarks
               └─→ Computes pose, gripper, gesture

2. Controller requests pose
   └─→ hand_controller.ArmHandController.get_controller_pose()
       └─→ Calls tracker.update_tracker_pose()
           └─→ Applies Kalman filtering
               └─→ Converts to robot frame
                   └─→ Applies safety limits
                       └─→ Returns safe 4x4 matrix

3. Teleoperation sends to robot
   └─→ teleoperation_hand.TeleoperationHand.step()
       └─→ Gets pose from controller
           └─→ Calls robot.go_to_pose(pose, arm)
               └─→ Robot computes IK
                   └─→ Sends joint commands
```

---

## Important Limitations

### MediaPipe Z-Coordinate

> ⚠️ **CRITICAL**: MediaPipe's z-coordinate is **NOT real metric depth**. It is relative depth in normalized image space.

This means:
- ✅ **Suitable for**: Delta/relative control, gesture recognition
- ❌ **Not suitable for**: Absolute positioning without calibration

This is why `use_delta_control=True` is **required** for RGB-only tracking.

### Comparison with RGBD

| Feature | RGB Hand Tracking | RGBD Tracking |
|---------|-------------------|---------------|
| Depth accuracy | Approximate (relative) | Accurate (metric) |
| Control mode | Delta only | Delta or Absolute |
| Hardware cost | Low (webcam) | Higher (depth camera) |
| Setup complexity | Simple | More complex |

---

## Control Gestures

| Gesture | Action | Detection |
|---------|--------|-----------|
| **Open Palm** | Enable control | All 5 fingers extended |
| **Closed Fist** | Disable control | No fingers extended (except thumb) |
| **Pinch** | Close gripper | Thumb-index distance < threshold |
| **Release** | Open gripper | Thumb-index distance > threshold |
| **Thumbs Up** | Confirmation (optional) | Only thumb extended, pointing up |
| **Thumbs Down** | Stop signal (optional) | Only thumb extended, pointing down |

### Gripper Control

```
Gripper Opening = (pinch_distance - close_threshold) / (open_threshold - close_threshold)
```

- `pinch_distance < 0.05` → Gripper closed (0%)
- `pinch_distance > 0.12` → Gripper open (100%)

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `p` | Pause/Resume teleoperation |
| `c` | Calibrate hand tracker |
| `r` | Reset reference poses |
| `q` | Quit teleoperation |
| `+` / `-` | Increase/Decrease position scaling |
| `[` / `]` | Increase/Decrease rotation scaling |
| `v` | Toggle visualization |

---

## Configuration

### HandTrackerConfig

```python
HandTrackerConfig(
    max_num_hands=1,              # Single arm control
    min_detection_confidence=0.7, # MediaPipe confidence
    min_tracking_confidence=0.5,
    use_delta_control=True,       # REQUIRED for RGB
    position_scale=2.0,           # Hand movement amplification
    workspace_scale=0.5,          # Workspace size in meters
    pinch_threshold_close=0.05,   # Gripper close threshold
    pinch_threshold_open=0.12,    # Gripper open threshold
)
```

### HandControllerConfig

```python
HandControllerConfig(
    use_delta_control=True,       # REQUIRED for RGB
    position_scale=1.5,           # Movement amplification
    rotation_scale=1.0,           # Rotation amplification
    max_step_distance=0.05,       # Max 5cm per step (safety)
    smoothing_factor=0.7,         # Pose smoothing (0-1)
    workspace_min=[-0.5, -0.3, -0.3],  # Workspace bounds
    workspace_max=[0.5, 0.3, 0.3],
    gripper_close_threshold=0.3,  # Gripper hysteresis
    gripper_open_threshold=0.7,
)
```

---

## Usage

### Basic Usage

```bash
cd src/noVR_teleoperation
python -m teleoperation_modes.teleoperation_hand
```

### With Arguments

```bash
python -m teleoperation_modes.teleoperation_hand \
    --robot-ip localhost \
    --camera-id 0 \
    --arm r_arm \
    --frequency 30.0
```

### Programmatic Usage

```python
from teleoperation_modes.teleoperation_hand import TeleoperationHand

# Create teleoperation instance
teleop = TeleoperationHand(
    robot_ip="localhost",
    camera_id=0,
    arm="r_arm",
    mirror_mode=False,
)

# Initialize and run
teleop.init_teleoperation()
teleop.run(frequency=30.0)
```

---

## Troubleshooting

### Hand Not Detected

1. **Lighting**: Ensure adequate, even lighting
2. **Background**: Use contrasting background
3. **Distance**: Keep hand 30-80cm from camera
4. **Angle**: Face palm toward camera

### Jerky Robot Movement

1. Increase `smoothing_factor` (max 0.9)
2. Decrease `position_scale`
3. Check for tracking loss (occlusion)

### Robot Moves Too Slowly

1. Increase `position_scale`
2. Decrease `smoothing_factor`

### Gripper Not Responding

1. Check pinch thresholds in config
2. Ensure thumb and index are visible
3. Adjust `gripper_close_threshold` and `gripper_open_threshold`

### Control Feels Laggy

1. Reduce `smoothing_factor`
2. Increase control `frequency`
3. Check CPU usage (MediaPipe is CPU-intensive)

---

## Dependencies

```
numpy
opencv-python
mediapipe
scipy
pynput
```

---

## File Structure

```
noVR_teleoperation/
├── trackers/
│   ├── hand_tracker.py          # Vision & tracking layer
│   └── cameras/
│       └── rgb.py               # RGB camera interface
├── controllers/
│   └── hand_controller.py       # Control logic bridge
├── teleoperation_modes/
│   └── teleoperation_hand.py    # Main orchestrator
├── robots/
│   └── robot.py                 # SO101 robot class
└── docs/
    └── HAND_TELEOPERATION_README.md  # This file
```

---

## Contributing

When modifying this system:

1. **Tracker changes**: Modify `hand_tracker.py` for vision/detection changes
2. **Control logic**: Modify `hand_controller.py` for safety/conversion changes
3. **User interface**: Modify `teleoperation_hand.py` for UX changes
4. **Robot interface**: Modify `robot.py` for robot-specific changes

The layered architecture ensures changes in one layer don't affect others.

---

## License

See main repository LICENSE file.
