# Security-patrol demo — component write-up

End-to-end pipeline that takes a Unitree G1 from a freshly-trained PPO
walking policy to an autonomous ROS 2 "security guard": the robot
patrols a mapped room in MuJoCo, looks at each person in turn, and
reports whether they are wearing an authorized ArUco badge.

Six components, in roughly the order they were built. Each lists the
key file paths so you can drop straight into the code.

## 1. Trained walking policy (PPO via rsl_rl)

Standard mjlab → rsl_rl training; nothing custom about the policy
itself. The G1 was trained on `Unitree-G1-Flat` for ~10 000 iterations
on a single RTX 3060 (~5 h wall-clock). The exported checkpoint is
loaded at sim start in [scripts/play_ros2.py](../scripts/play_ros2.py)
and inference runs each control step at 50 Hz.

```bash
python scripts/train.py Unitree-G1-Flat --env.scene.num-envs=4096
python scripts/play.py Unitree-G1-Flat --checkpoint_file=logs/.../model_10000.pt
```

## 2. ROS 2 ↔ mjlab UDP bridge

`rclpy` ships only for the Python version ROS 2 Humble was built
against (3.10) while mjlab's conda env is 3.11, so we don't try to
import rclpy in-process. Instead two processes talk over UDP on
localhost:

| Port | Direction | Topic | Wire format |
|------|-----------|-------|-------------|
| 9871 | ROS → sim | `/cmd_vel` | `<fff` (vx, vy, wz) |
| 9872 | sim → ROS | `/scan`    | `<I{N}f` (n_rays, ranges) |
| 9873 | sim → ROS | `/odom` + TF | `<13f` (pos[3], quat_wxyz[4], vb[3], wb[3]) |
| 9874 | sim → ROS | `/camera/image_raw/compressed` | `<I{N}B` (jpeg_len, jpeg bytes) |

- **Sim side**: [scripts/play_ros2.py](../scripts/play_ros2.py)
  subclasses `mjlab.viewer.NativeMujocoViewer` and overrides
  `_execute_step()` to inject the latest /cmd_vel into the velocity
  command term, then publish sensor data every 5th (scan/odom) or
  10th (camera) env step.
- **ROS side**: [scripts/ros_bridge.py](../scripts/ros_bridge.py) is a
  single rclpy node that listens on all four UDP ports, republishes
  as the corresponding `sensor_msgs` / `nav_msgs`, and broadcasts the
  full TF tree `map → odom → base_link → {lidar_link, camera_link}`.

Gotcha worth flagging: `StaticTransformBroadcaster.sendTransform()`
uses a latched topic and **overwrites** on each call — both static
TFs (lidar + camera) are sent in a single `sendTransform([t1, t2])`
call. Sending them separately silently drops the first.

## 3. Synthetic 2D LiDAR + SLAM + saved map

The G1 has no real LiDAR in MJCF, so we cast a horizontal ring of
180 rays from a point 1.0 m above the pelvis (~1.78 m off the ground —
above the robot's own torso) every 5 env steps using `mujoco.mj_ray`.
The result is published as `sensor_msgs/LaserScan` at 10 Hz.

The room geometry the lidar maps is injected via
`env_cfg.scene.spec_fn`. A small Python callback in
[`add_room_obstacles()`](../scripts/play_ros2.py) drops a 10 × 10 m
walled room with an L-shaped landmark in the NE corner and three
varied-size pillars. Asymmetry was added on purpose: the original
symmetric room caused AMCL to alias between rotationally-equivalent
poses.

SLAM uses [slam_toolbox](https://github.com/SteveMacenski/slam_toolbox)
in `mapping` mode with the config at
[ros/slam_toolbox.yaml](../ros/slam_toolbox.yaml). The resulting
occupancy grid is saved to [maps/room_v2.{pgm,yaml}](../maps/) and
re-used as the static layer at runtime.

## 4. Nav2 stack (AMCL + DWB + custom BT)

The full Nav2 navigation stack runs against the saved map. The
parameter file at [ros/nav2_params.yaml](../ros/nav2_params.yaml)
locks in three design decisions:

1. **Omni motion model + tight alphas for AMCL.** The G1 strafes via
   `(vx, vy, wz)`; the default differential motion model produces
   wrong motion updates whenever the robot steps sideways. `/odom`
   in sim is MuJoCo ground truth, so alphas are dialed down to 0.05
   — AMCL trusts the odometry and uses the scan only for correction.
2. **Forward-only DWB output.** `min_vel_x: 0.0`, `min_vel_y: 0.0`,
   `max_vel_y: 0.0`, `vy_samples: 1` — the robot rotates in place to
   face the next path segment, then drives forward. The `backup`
   recovery behavior is removed from `behavior_plugins`, so even
   the recovery stack never reverses.
3. **Custom BT XMLs.** Removing `backup` breaks the default Nav2 BTs
   (which reference the `BackUp` action server) — `bt_navigator`
   validates server availability at activation. The fix lives at
   [ros/bt_xml/navigate_to_pose_no_backup.xml](../ros/bt_xml/navigate_to_pose_no_backup.xml)
   (and the matching `_through_poses` variant); the default BTs are
   re-pointed at these files via `default_nav_to_pose_bt_xml`.

## 5. Security camera + ArUco detection

A forward-facing 640 × 480 RGB camera was added to the G1 MJCF
(`<camera name="rgb_front">` attached to `torso_link` — see
[src/assets/robots/unitree_g1/xmls/g1.xml](../src/assets/robots/unitree_g1/xmls/g1.xml)).
On each render tick (every 10 env steps ≈ 5 Hz),
`mujoco.Renderer.update_scene(data, camera="rgb_front")` produces a
host-side RGB frame which is JPEG-compressed with PIL and pushed over
UDP to the bridge.

The bridge republishes the frame as both
`sensor_msgs/CompressedImage` on `/camera/image_raw/compressed` and a
raw `sensor_msgs/Image` on `/camera/image_raw` (so RViz's built-in
display can show the stream without the `image_transport_plugins`
apt package). `CameraInfo` intrinsics are derived from MuJoCo's
fovy: `fx = fy = h / (2·tan(fovy/2))`.

Three humanoid placeholders are loaded from a single CC-BY mesh
([src/assets/humans/standing.obj](../src/assets/humans/), Marina
Kollmitz via OSRF, MakeHuman-generated, DAE→OBJ at build time) at
fixed equilateral positions around the room center. Each authorized
human wears a chest plate carrying a unique 4×4 ArUco marker, rendered
as a `plane` geom (boxes mis-map 2D textures in MuJoCo 3.x — the
texture collapses to a single texel) with
`mat.texuniform=False, texrepeat=[1, 1]` so exactly one marker copy
spans the geom. The unauthorized human has **no chest plate at all**
— the absence of a visible badge is itself the unauthorized signal.

[scripts/security_id_check.py](../scripts/security_id_check.py) is a
small rclpy node that subscribes to the compressed image stream,
runs `cv2.aruco.detectMarkers` (legacy 4.5.4 API), draws green/red
bounding boxes + labels around detected markers, and publishes:

- `/security/image_annotated` (raw, for RViz) + `/compressed` variant
- `/security/status` (`std_msgs/String`) of the form
  `authorized: [1, 2]; unauthorized: []` per frame.

## 6. Patrol mode + RViz status visualization

[scripts/patrol.py](../scripts/patrol.py) is the highest-level
component — a small rclpy node that ties the perception output to
autonomous navigation.

- For each fixed human position, the patrol computes a viewing pose
  2 m closer to origin than the human, oriented toward them.
- It sends those three poses in a single
  `nav2_msgs/action/FollowWaypoints` action goal. Nav2's waypoint
  follower handles the per-stop pause (2 s,
  `waypoint_pause_duration` in nav2_params.yaml).
- During each stop the patrol subscribes to `/security/status` and
  accumulates the marker IDs seen.
- After each stop completes (detected by the `current_waypoint`
  index advancing in `FollowWaypoints.Feedback`), the per-stop
  verdict is finalized and the RViz markers update.

The verdict map is intentionally narrow:

| Expected | Saw | Verdict |
|---|---|---|
| Badge K (authorized) | K detected | `AUTHORIZED ✓` (green) |
| Badge K | K seen but K ∉ AUTHORIZED_IDS | `BADGE REJECTED` (red) |
| Badge K | nothing | `NO BADGE SEEN` (gray — sensor/pose issue) |
| No badge | nothing | `UNAUTHORIZED ✗ (no badge)` (red) |
| No badge | any badge | `UNEXPECTED BADGE` (red) |

For RViz visualization the patrol publishes a
`visualization_msgs/MarkerArray` on `/security/markers` (latched via
`TRANSIENT_LOCAL` QoS so the display picks up the last state even
if RViz starts late). Each human gets a colored cylinder + a
`TEXT_VIEW_FACING` label hovering at z ≈ 2.4 m, updated live as
the patrol progresses. `--loop` reruns the patrol indefinitely,
resetting markers to gray at the start of each pass.

## Runtime layout (five terminals)

```bash
# 1) ROS bridge — system Python 3.10
source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=0
python3.10 scripts/ros_bridge.py

# 2) Sim — conda env (Python 3.11)
conda run -n unitree_rl_mjlab --no-capture-output \
  python scripts/play_ros2.py Unitree-G1-Flat \
  --checkpoint_file logs/rsl_rl/g1_velocity/<date>/model_<iter>.pt

# 3) Nav2
ros2 launch nav2_bringup bringup_launch.py \
  map:=$PWD/maps/room_v2.yaml \
  params_file:=$PWD/ros/nav2_params.yaml use_sim_time:=false

# 4) Security ID check
python3.10 scripts/security_id_check.py

# 5) Patrol (start whenever Nav2 is fully active)
python3.10 scripts/patrol.py        # one pass; --loop for forever
```

RViz (`rviz2 -d rviz/g1_teleop.rviz`) shows the map, the laser scan,
the annotated camera feed, and the per-human status markers.

## Three lists that must stay in sync

If you change the cast of humans, edit all three of these in lockstep:

- `HUMANS` in [scripts/play_ros2.py](../scripts/play_ros2.py) — what
  gets rendered in the world.
- `AUTHORIZED_IDS` in [scripts/security_id_check.py](../scripts/security_id_check.py)
  — which badge IDs the perception node calls authorized.
- `PATROL_STOPS` in [scripts/patrol.py](../scripts/patrol.py) — where
  the robot drives + how it interprets each stop.
