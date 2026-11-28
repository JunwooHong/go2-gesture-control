<div align="center">

# Vision-Based Gesture Control for Unitree Go2

**Control a quadruped with hand gestures, using a front-camera vision pipeline.**

A robotics research prototype combining MediaPipe gesture recognition, trajectory previews, and supervised high-level control through Unitree SDK 2.

[Demo videos](#demo-videos) · [How it works](#how-it-works) · [Safety and status](#safety-and-validation)

</div>

## Demo videos

Click a preview to watch the short demo.

| Version 3 | Version 4 |
|---|---|
| [![Watch Version 3](https://img.youtube.com/vi/0KPLzOxJmhk/hqdefault.jpg)](https://youtube.com/shorts/0KPLzOxJmhk) | [![Watch Version 4](https://img.youtube.com/vi/qXpzstQ1TF8/hqdefault.jpg)](https://youtube.com/shorts/qXpzstQ1TF8) |

Version 4 is also available as an [MP4 file in this repository](Version_4_video.mp4).

## About the project

This undergraduate robotics project explores a camera-based hand-gesture interface for supervised high-level control of a Unitree Go2 quadruped. The system recognizes selected gestures, stabilizes detections over time, and maps them to high-level commands or a previewed path.

### How it works

1. **See** — Read frames from the Go2 front camera.
2. **Recognize** — Use MediaPipe landmarks and gesture recognition to identify supported hand poses.
3. **Stabilize** — Debounce gesture detections and collect path points before showing a movement preview.
4. **Control** — Map approved gestures to high-level Go2 commands through the Unitree SDK 2 adapter.

The camera preview and path preview are separate from robot motion. Start with preview mode and inspect the printed command before enabling any physical movement.

### Project highlights

- Hand-gesture recognition with landmark-based fallbacks for selected poses.
- Debounced command selection and a recorded path preview.
- Posture-state telemetry and fail-closed checks.
- Offline regression tests and sample landmark data.

## Repository contents

| File | Purpose |
|---|---|
| [go2_camera_gesture_wsl_v10.py](go2_camera_gesture_wsl_v10.py) | Front-camera recognition adapter |
| [go2_gesture_camera_combined_v09.py](go2_gesture_camera_combined_v09.py) | Gesture rules, debounce logic, and path preview |
| [go2_real_gesture_move_v13.py](go2_real_gesture_move_v13.py) | Supervised high-level Go2 control |
| [test_go2_real_gesture_move.py](test_go2_real_gesture_move.py) | Offline regression tests |
| [gesture_recognizer.task](gesture_recognizer.task) | MediaPipe model bundle |
| [testdata/](testdata/) | Sample landmark data |
| [DEVELOPMENT_NOTES.md](DEVELOPMENT_NOTES.md) | Development status and safety notes |
| [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) | Model attribution and licensing |

## Safety and validation

This is an active research prototype, not safety-rated control software. Physical-robot validation is incomplete: posture-only changes still need another verification pass, and gesture-triggered recovery to standing has not yet been confirmed on the robot. Posture commands remain restricted following an observed abrupt descent and RPC timeouts.

For any physical test, use a clear area, keep an onsite operator at the robot, and maintain access to the hardware stop. Confirm your own network settings before connecting.

## Privacy and media

Local paths and machine-specific network details are excluded from the public copy. The demo thumbnails link to the videos on YouTube; the Version 4 MP4 is also included in this repository.
