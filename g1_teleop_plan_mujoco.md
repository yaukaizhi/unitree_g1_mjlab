# Unitree G1 Teleop + SLAM + Nav2 in MuJoCo — Setup Plan

**Target stack:** Ubuntu 22.04 · MuJoCo (via mjlab + unitree_rl_mjlab) · ROS 2 Humble · Nav2 · slam_toolbox
**Hardware:** RTX 3060 Laptop, 6 GB VRAM (within spec — comfortable headroom for full stack)
**End state:** Drive a G1 humanoid around a MuJoCo scene, build a 2D occupancy map with SLAM, and send waypoint goals via Nav2.
**Estimated time:** 2–3 hours setup + 1–4 hours policy training + 2–4 hours of SLAM/Nav2 tuning.

The plan is staged: Phases 0–6 give you a walking G1 driven by ROS 2 teleop. Phases 7–11 add SLAM + Nav2.

---

## Architecture

```
                              ┌──────────────────────────────────┐
                              │     RViz2  /  Nav2 Goal pose     │
                              └─────────────────┬────────────────┘
                                                │
                                                v
   ┌───────────────────────┐         ┌──────────────────────────┐
   │  teleop_twist_keyboard│-/cmd_vel│   Nav2 (planner + ctrl)  │
   └───────────┬───────────┘         └────────────┬─────────────┘
               │                                  │ /cmd_vel
               └──────────────┬───────────────────┘
                              v
              ┌────────────────────────────────────┐
              │  play_ros2.py (Python script)      │
              │  - mujoco viewer + sim loop        │
              │  - subscribes /cmd_vel             │
              │  - publishes /scan /odom /tf /imu  │
              │  - runs trained PPO policy @ 50 Hz │
              └──────────────────┬─────────────────┘
                                 v
              ┌────────────────────────────────────┐
              │  MuJoCo physics + G1 model         │
              │  - joint targets → articulation    │
              │  - ray casts → 2D laser scan       │
              └────────────────────────────────────┘
                                 ^
                                 │ /scan
              ┌────────────────────────────────────┐
              │  slam_toolbox (online async mode)  │
              │  → /map, map→odom TF               │
              └────────────────────────────────────┘
```

---

## Phase 0 — System prerequisites

Quick verification.

```bash
# OS version — must be 22.04
lsb_release -a

# NVIDIA driver — needs 535+ for CUDA 12, which JAX/MJX requires
nvidia-smi

# CUDA toolkit (optional but recommended)
nvcc --version    # should report 12.x; if missing, JAX will fall back to bundled CUDA

# Free disk — needs ~15 GB for full setup
df -h ~

# Python 3.10 or 3.11 (mjlab supports both)
python3 --version
```

If `nvidia-smi` reports a driver older than 535:

```bash
sudo apt purge '*nvidia*'
sudo ubuntu-drivers autoinstall
sudo reboot
```

---

## Phase 1 — Install ROS 2 Humble

Standard install. Skip if already done.

```bash
sudo apt update && sudo apt install -y locales
sudo locale-gen en_US en_US.UTF-8
sudo update-locale LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8

sudo apt install -y software-properties-common curl
sudo add-apt-repository universe
sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
    -o /usr/share/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] \
    http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" \
    | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null

sudo apt update
sudo apt install -y ros-humble-desktop ros-dev-tools
sudo apt install -y ros-humble-teleop-twist-keyboard \
    ros-humble-rmw-fastrtps-cpp \
    ros-humble-slam-toolbox \
    ros-humble-navigation2 \
    ros-humble-nav2-bringup \
    ros-humble-tf-transformations

# Helper alias — DO NOT auto-source ROS 2 in .bashrc, it can conflict with mjlab's env
echo 'alias src_ros="source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=0"' >> ~/.bashrc
source ~/.bashrc
```

**Verify:**

```bash
src_ros
ros2 doctor    # should report mostly OK
```

---

## Phase 2 — Install uv and create a Python environment

mjlab uses `uv` for dependency management. It's much faster than pip and handles JAX/CUDA cleanly.

```bash
# Install uv
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.bashrc

# Create a project workspace
mkdir -p ~/g1_ws
cd ~/g1_ws

# Initialize a uv project with Python 3.11
uv init --python 3.11 g1_teleop
cd g1_teleop
```

---

## Phase 3 — Install unitree_rl_mjlab

```bash
cd ~/g1_ws
git clone https://github.com/unitreerobotics/unitree_rl_mjlab.git
cd unitree_rl_mjlab

# uv-based install (per the repo's setup.md)
uv sync
# This installs mjlab, MuJoCo, JAX with CUDA, rsl_rl, and all training deps
```

> If `uv sync` fails on JAX CUDA wheels, the fix is usually a CUDA version mismatch. Run `pip list | grep jax` after install and confirm `jax[cuda12]` or similar variant is installed. If not: `uv pip install --upgrade "jax[cuda12]"`.

**Verify install:**

```bash
cd ~/g1_ws/unitree_rl_mjlab
uv run python -c "import mujoco; import mjlab; import torch; print('OK', torch.cuda.is_available())"
# Should print: OK True
```

---

## Phase 4 — Train a G1 walking policy

This is the critical phase that was infeasible on Isaac Sim. On a 3060 with 6 GB VRAM, you should be able to run 2048 parallel envs (the mjlab maintainers report 4096 envs of a humanoid velocity task uses ~6.8 GB on an RTX 3080 Ti, so 2048 envs on a 3060 leaves headroom).

```bash
cd ~/g1_ws/unitree_rl_mjlab

# Headless training — DO NOT use the GUI during training, it competes for GPU
uv run python scripts/train.py Unitree-G1-Flat \
    --env.scene.num-envs=2048 \
    --headless
```

What to expect on a 3060 laptop:
- VRAM usage: 4–5 GB steady state
- Speed: roughly half of a 3080 Ti, so ~40–50k steps/s
- Convergence: G1 walks reliably around 1500 PPO iterations
- Wall clock: **2–4 hours**

Checkpoints land in `logs/rsl_rl/g1_velocity/<timestamp>/`. The most recent `model_<N>.pt` is what you want.

Monitor progress in another terminal:

```bash
cd ~/g1_ws/unitree_rl_mjlab
uv run tensorboard --logdir logs/rsl_rl/g1_velocity
# Open http://localhost:6006 — watch the "rew/mean_reward" curve
```

Stop training (`Ctrl-C`) when reward plateaus. You don't need perfect — "robot walks reliably under randomized velocity commands" is the bar.

### Verify the policy walks

```bash
uv run python scripts/play.py Unitree-G1-Flat \
    --checkpoint_file=logs/rsl_rl/g1_velocity/<timestamp>/model_<N>.pt
```

A MuJoCo window opens with the G1 walking under randomized velocity commands from the curriculum. **If the robot collapses immediately, train longer.** Don't move on until you see a stable walk.

---

## Phase 5 — Locate and copy the play script

We'll modify a copy of `play.py` to add ROS 2 integration.

```bash
cd ~/g1_ws/unitree_rl_mjlab
find . -name "play.py" -path "*scripts*"
# Likely: ./scripts/play.py

cp scripts/play.py scripts/play_ros2.py
```

Open `scripts/play_ros2.py` in your editor. You'll see roughly:
- Argparse setup
- Environment construction (`gym.make(...)` or similar mjlab API)
- Policy load from checkpoint
- A main rollout loop that calls `env.step(actions)` and renders

You'll add ROS 2 publishing/subscribing in three places: imports, before-loop setup, and inside the loop.

> **The exact attribute paths vary between mjlab versions.** Throughout the patches below, if an attribute access fails (e.g., `env.command_manager` doesn't exist), open a Python REPL after construction and run `dir(env)` / `dir(env.unwrapped)` to find the actual name. The patterns are the same; only the names shift.

---

## Phase 6 — Add ROS 2 cmd_vel teleop

### Step 6.1 — Imports and node setup

At the top of `play_ros2.py`, after the existing imports:

```python
# ===== ROS 2 teleop + state publishing =====
import math
import threading
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from geometry_msgs.msg import Twist, TransformStamped, Quaternion
from sensor_msgs.msg import LaserScan, Imu
from nav_msgs.msg import Odometry
from tf2_ros import TransformBroadcaster, StaticTransformBroadcaster

class G1RosBridge(Node):
    def __init__(self):
        super().__init__("g1_mujoco_bridge")
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        # Subscribers
        self.vx, self.vy, self.wz = 0.0, 0.0, 0.0
        self.create_subscription(Twist, "/cmd_vel", self._on_cmdvel, 10)
        # Publishers
        self.scan_pub = self.create_publisher(LaserScan, "/scan", qos)
        self.odom_pub = self.create_publisher(Odometry, "/odom", qos)
        self.imu_pub = self.create_publisher(Imu, "/imu", qos)
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_static_tf()
        self.get_logger().info("G1 ROS bridge up")

    def _on_cmdvel(self, msg):
        self.vx = float(msg.linear.x)
        self.vy = float(msg.linear.y)
        self.wz = float(msg.angular.z)

    def _publish_static_tf(self):
        # base_link -> base_footprint
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "base_link"
        t.child_frame_id = "base_footprint"
        t.transform.translation.z = -0.75  # approx G1 hip-to-ground
        self.static_tf.sendTransform(t)
        # base_link -> lidar_link
        t2 = TransformStamped()
        t2.header.stamp = self.get_clock().now().to_msg()
        t2.header.frame_id = "base_link"
        t2.child_frame_id = "lidar_link"
        t2.transform.translation.z = 0.5
        self.static_tf.sendTransform(t2)

# Spin ROS in a background thread so the sim loop is not blocked
rclpy.init()
_ros = G1RosBridge()
threading.Thread(target=rclpy.spin, args=(_ros,), daemon=True).start()
# ============================================
```

### Step 6.2 — Override the policy's velocity command

Find the main rollout loop. It typically looks like:

```python
while viewer.is_running():
    obs = env.get_observations()
    with torch.inference_mode():
        actions = policy(obs)
    obs, _, _, _ = env.step(actions)
```

Insert the override **before** `policy(obs)`:

```python
while viewer.is_running():
    # === ROS 2 cmd_vel override ===
    try:
        # Mjlab exposes the velocity command term via the command manager.
        # The exact path is typically env.unwrapped.command_manager
        cmd_term = env.unwrapped.command_manager.get_term("base_velocity")
        # vel_command_b is shape (num_envs, 3): [vx, vy, wz] in body frame
        cmd_term.vel_command_b[:, 0] = _ros.vx
        cmd_term.vel_command_b[:, 1] = _ros.vy
        cmd_term.vel_command_b[:, 2] = _ros.wz
    except Exception as e:
        if not hasattr(_ros, "_warned"):
            _ros.get_logger().warn(f"command override failed: {e}; introspect env to find correct attr")
            _ros._warned = True
    # ==============================
    obs = env.get_observations()
    with torch.inference_mode():
        actions = policy(obs)
    obs, _, _, _ = env.step(actions)
```

### Step 6.3 — Run it and verify teleop works first

Three terminals.

**Terminal 1 — patched play script:**
```bash
cd ~/g1_ws/unitree_rl_mjlab
export ROS_DOMAIN_ID=0
uv run python scripts/play_ros2.py Unitree-G1-Flat \
    --checkpoint_file=logs/rsl_rl/g1_velocity/<timestamp>/model_<N>.pt
```

**Terminal 2 — confirm topic:**
```bash
src_ros
ros2 topic list   # should include /cmd_vel after Terminal 3 starts publishing
```

**Terminal 3 — drive:**
```bash
src_ros
ros2 run teleop_twist_keyboard teleop_twist_keyboard
```

Use `i/,/j/l` to drive. The G1 walks where you direct it. **Stop here and confirm this works** before adding sensors.

---

## Phase 7 — Add a LiDAR via ray casting

MuJoCo's `mj_ray()` lets you cast rays through the scene from arbitrary positions — perfect for a synthetic 2D LiDAR without modifying the XML.

### Step 7.1 — Find the MuJoCo model and data objects

Inside `play_ros2.py`, after env construction, grab references:

```python
# === MuJoCo model handles ===
# Pattern depends on how mjlab wraps MuJoCo; one of these should work:
try:
    _mj_model = env.unwrapped.sim.model
    _mj_data = env.unwrapped.sim.data
except AttributeError:
    _mj_model = env.unwrapped.physics.model
    _mj_data = env.unwrapped.physics.data

# Find base body for LiDAR mounting
import mujoco
LIDAR_BODY = "pelvis"   # or "torso_link" / "waist_yaw_link" depending on G1 model
_lidar_body_id = mujoco.mj_name2id(_mj_model, mujoco.mjtObj.mjOBJ_BODY, LIDAR_BODY)
assert _lidar_body_id >= 0, f"Body '{LIDAR_BODY}' not found — check model"
# ============================
```

If `pelvis` doesn't exist, run `print([mujoco.mj_id2name(_mj_model, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(_mj_model.nbody)])` to list bodies.

### Step 7.2 — Ray-cast scan function

Add this helper before the main loop:

```python
def cast_2d_scan(model, data, body_id, n_rays=360, max_range=12.0, height_offset=0.5):
    """Cast a horizontal ring of rays from above the given body. Returns ranges array."""
    pos = data.xpos[body_id].copy()
    pos[2] += height_offset  # mount LiDAR at body+0.5m
    rot = data.xmat[body_id].reshape(3, 3).copy()

    ranges = np.full(n_rays, max_range, dtype=np.float32)
    geomid = np.zeros(1, dtype=np.int32)

    # Optional: exclude the robot's own bodies from hits
    # Build a geomgroup mask if you find self-hits in the scan
    for i in range(n_rays):
        angle = -math.pi + 2.0 * math.pi * i / n_rays  # -π to +π
        local_dir = np.array([math.cos(angle), math.sin(angle), 0.0])
        world_dir = rot @ local_dir
        dist = mujoco.mj_ray(
            model, data, pos, world_dir,
            None,    # geomgroup mask
            1,       # flg_static: include static geoms
            -1,      # bodyexclude: -1 = none
            geomid
        )
        if dist >= 0 and dist < max_range:
            ranges[i] = float(dist)
    return ranges
```

### Step 7.3 — Publish LaserScan in the loop

Inside the rollout loop, after `env.step(...)`:

```python
# === Publish LiDAR scan ===
ranges = cast_2d_scan(_mj_model, _mj_data, _lidar_body_id)
scan_msg = LaserScan()
scan_msg.header.stamp = _ros.get_clock().now().to_msg()
scan_msg.header.frame_id = "lidar_link"
scan_msg.angle_min = -math.pi
scan_msg.angle_max = math.pi
scan_msg.angle_increment = 2.0 * math.pi / len(ranges)
scan_msg.range_min = 0.15
scan_msg.range_max = 12.0
scan_msg.ranges = ranges.tolist()
_ros.scan_pub.publish(scan_msg)
# ==========================
```

> ⚠️ **Publish at ~10 Hz, not every physics step.** The sim runs at ~50 Hz; if you scan every step you'll burn CPU. Add a counter:

```python
# Before the loop:
_scan_decimator = 0

# Inside the loop, replace the scan block with:
_scan_decimator = (_scan_decimator + 1) % 5  # publish every 5th step ≈ 10 Hz
if _scan_decimator == 0:
    # ... cast_2d_scan and publish ...
```

### Step 7.4 — Verify

Restart Terminal 1. In a new terminal:

```bash
src_ros
ros2 topic hz /scan   # expect ~10 Hz
rviz2
```

In RViz: Fixed Frame `lidar_link`, add `LaserScan` display on `/scan`. You should see a 2D scan rotating around the G1.

---

## Phase 8 — Publish odometry and TF

Add this after the LiDAR section, still inside the rollout loop:

```python
# === Publish /odom and TF odom -> base_link ===
# Base free joint: qpos[0:7] = [x, y, z, qw, qx, qy, qz]
#                  qvel[0:6] = [vx, vy, vz, wx, wy, wz]
base_pos = _mj_data.qpos[0:3]
base_quat = _mj_data.qpos[3:7]   # (w, x, y, z) in MuJoCo
base_lin = _mj_data.qvel[0:3]
base_ang = _mj_data.qvel[3:6]

now = _ros.get_clock().now().to_msg()

# Dynamic TF: odom -> base_link
tf_msg = TransformStamped()
tf_msg.header.stamp = now
tf_msg.header.frame_id = "odom"
tf_msg.child_frame_id = "base_link"
tf_msg.transform.translation.x = float(base_pos[0])
tf_msg.transform.translation.y = float(base_pos[1])
tf_msg.transform.translation.z = float(base_pos[2])
tf_msg.transform.rotation.x = float(base_quat[1])
tf_msg.transform.rotation.y = float(base_quat[2])
tf_msg.transform.rotation.z = float(base_quat[3])
tf_msg.transform.rotation.w = float(base_quat[0])
_ros.tf.sendTransform(tf_msg)

# Odom message (publish at lower rate to save CPU)
if _scan_decimator == 0:
    odom = Odometry()
    odom.header.stamp = now
    odom.header.frame_id = "odom"
    odom.child_frame_id = "base_link"
    odom.pose.pose.position.x = float(base_pos[0])
    odom.pose.pose.position.y = float(base_pos[1])
    odom.pose.pose.position.z = float(base_pos[2])
    odom.pose.pose.orientation = tf_msg.transform.rotation
    odom.twist.twist.linear.x = float(base_lin[0])
    odom.twist.twist.linear.y = float(base_lin[1])
    odom.twist.twist.angular.z = float(base_ang[2])
    _ros.odom_pub.publish(odom)
# =============================================
```

> **Honest caveat:** this publishes **ground-truth odometry** from the simulator, not what a real G1 would estimate from leg kinematics + IMU. That's fine for testing Nav2 against a baseline. For sim-to-real, you'd replace this with a state estimator (Unitree's SDK provides one).

**Verify TF tree:**

```bash
src_ros
ros2 run tf2_tools view_frames
# Generates frames.pdf — expect: odom -> base_link -> {base_footprint, lidar_link}
```

---

## Phase 9 — Run SLAM with slam_toolbox

Create `~/g1_ws/config/slam_toolbox.yaml`:

```yaml
slam_toolbox:
  ros__parameters:
    mode: mapping
    use_sim_time: false

    odom_frame: odom
    map_frame: map
    base_frame: base_footprint
    scan_topic: /scan

    resolution: 0.05
    minimum_travel_distance: 0.3
    minimum_travel_heading: 0.3
    transform_publish_period: 0.05
    map_update_interval: 2.0

    do_loop_closing: true
    loop_search_maximum_distance: 3.0
    loop_match_minimum_response_coarse: 0.4
    loop_match_minimum_response_fine: 0.45

    min_laser_range: 0.15
    max_laser_range: 12.0
```

**Launch SLAM** in its own terminal (keep Terminal 1 with the sim running):

```bash
src_ros
ros2 launch slam_toolbox online_async_launch.py \
    slam_params_file:=$HOME/g1_ws/config/slam_toolbox.yaml
```

In RViz: add `Map` (topic `/map`) and `LaserScan` (topic `/scan`), set Fixed Frame to `map`.

**Drive the G1 around** with `teleop_twist_keyboard`. Move slowly at first — humanoid gait introduces base oscillation that's noisier for scan matching than a wheeled robot. The map will fill in as you explore.

**Save the map** when satisfied:

```bash
mkdir -p ~/g1_ws/maps
ros2 run nav2_map_server map_saver_cli -f ~/g1_ws/maps/my_room
# produces my_room.yaml and my_room.pgm
```

---

## Phase 10 — Configure Nav2

Create `~/g1_ws/config/nav2_params.yaml`. Full Nav2 default + these humanoid-specific overrides:

```yaml
amcl:
  ros__parameters:
    use_sim_time: false
    base_frame_id: "base_footprint"
    odom_frame_id: "odom"
    global_frame_id: "map"
    scan_topic: /scan

controller_server:
  ros__parameters:
    use_sim_time: false
    controller_frequency: 10.0
    FollowPath:
      plugin: "dwb_core::DWBLocalPlanner"
      max_vel_x: 0.6                    # match what your policy can actually achieve
      max_vel_y: 0.3
      max_vel_theta: 1.0
      acc_lim_x: 1.0
      acc_lim_y: 0.5
      acc_lim_theta: 2.0
      vx_samples: 20
      vy_samples: 5
      vtheta_samples: 20

local_costmap:
  local_costmap:
    ros__parameters:
      use_sim_time: false
      global_frame: odom
      robot_base_frame: base_footprint
      rolling_window: true
      width: 4
      height: 4
      resolution: 0.05
      robot_radius: 0.30
      plugins: ["obstacle_layer", "inflation_layer"]
      obstacle_layer:
        plugin: "nav2_costmap_2d::ObstacleLayer"
        observation_sources: scan
        scan: {topic: /scan, data_type: "LaserScan"}
      inflation_layer:
        plugin: "nav2_costmap_2d::InflationLayer"
        inflation_radius: 0.45

global_costmap:
  global_costmap:
    ros__parameters:
      use_sim_time: false
      global_frame: map
      robot_base_frame: base_footprint
      robot_radius: 0.30
      resolution: 0.05
      plugins: ["static_layer", "obstacle_layer", "inflation_layer"]

planner_server:
  ros__parameters:
    use_sim_time: false
    GridBased:
      plugin: "nav2_navfn_planner/NavfnPlanner"
      tolerance: 0.5

waypoint_follower:
  ros__parameters:
    use_sim_time: false
    loop_rate: 20
    stop_on_failure: false
    waypoint_task_executor_plugin: "wait_at_waypoint"
    wait_at_waypoint:
      plugin: "nav2_waypoint_follower::WaitAtWaypoint"
      enabled: true
      waypoint_pause_duration: 2000
```

> Stop slam_toolbox before launching Nav2 with a saved map — both can't publish `map → odom`. To do SLAM during navigation, run slam_toolbox in `mode: localization` with `map_file_name` set.

**Launch Nav2 with the saved map:**

```bash
src_ros
ros2 launch nav2_bringup bringup_launch.py \
    use_sim_time:=false \
    autostart:=true \
    map:=$HOME/g1_ws/maps/my_room.yaml \
    params_file:=$HOME/g1_ws/config/nav2_params.yaml
```

In RViz: add `Map`, `LaserScan`, `Path`. Fixed frame `map`. You should see the saved map with the robot localized and costmaps updating around it.

---

## Phase 11 — Send waypoint goals

### Option A — RViz (interactive)

In RViz2's toolbar, click **Nav2 Goal**, then click on the map. Nav2 plans, publishes `/cmd_vel`, your `play_ros2.py` consumes it, the policy walks the robot there.

### Option B — Programmatic waypoints

Create `~/g1_ws/scripts/send_waypoints.py`:

```python
import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from nav2_msgs.action import FollowWaypoints
from geometry_msgs.msg import PoseStamped

WAYPOINTS = [
    (2.0, 0.0, 0.0),
    (2.0, 2.0, math.pi/2),
    (0.0, 2.0, math.pi),
    (0.0, 0.0, -math.pi/2),
]

def make_pose(node, x, y, yaw):
    p = PoseStamped()
    p.header.frame_id = "map"
    p.header.stamp = node.get_clock().now().to_msg()
    p.pose.position.x = x
    p.pose.position.y = y
    p.pose.orientation.z = math.sin(yaw / 2.0)
    p.pose.orientation.w = math.cos(yaw / 2.0)
    return p

def main():
    rclpy.init()
    node = Node("g1_waypoint_sender")
    client = ActionClient(node, FollowWaypoints, "follow_waypoints")
    client.wait_for_server()

    goal = FollowWaypoints.Goal()
    goal.poses = [make_pose(node, x, y, yaw) for (x, y, yaw) in WAYPOINTS]

    node.get_logger().info(f"Sending {len(goal.poses)} waypoints...")
    future = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, future)
    result_future = future.result().get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    node.get_logger().info(f"Missed waypoints: {result_future.result().result.missed_waypoints}")
    rclpy.shutdown()

if __name__ == "__main__":
    main()
```

Run it:

```bash
src_ros
python3 ~/g1_ws/scripts/send_waypoints.py
```

The G1 visits each waypoint in order, pausing 2 seconds at each.

---

## Phase 12 — Optional next steps

- **Gamepad teleop:** `ros2 run joy joy_node` + `ros2 run teleop_twist_joy teleop_twist_joy_node`
- **Add cameras:** MuJoCo XML supports cameras; render frames each step and publish via `cv_bridge`. Useful for RTAB-Map VSLAM.
- **Custom scenes:** Edit the G1's MuJoCo XML to add walls, furniture, obstacles. MuJoCo XML is plain-text and easy to author.
- **Sim-to-real:** This is the strongest part of the MuJoCo path. The exact policy you trained deploys onto a real G1 via Unitree's official deployment pipeline (`unitree_rl_mjlab/deploy/robots/g1`). They use `unitree_mujoco` as the sim2real validation step — same DDS interface as the real robot.
- **3D SLAM:** Swap slam_toolbox for `rtabmap_ros` or `lio_sam` if you want 3D maps.
- **Faster training:** If you free up VRAM by closing other apps, try `--env.scene.num-envs=4096`. Might fit.

---

## Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `uv sync` fails on jaxlib | CUDA version mismatch. Force install: `uv pip install "jax[cuda12]==0.4.30"` (or whatever mjlab pins). |
| OOM during training at 2048 envs | Drop to 1024 envs; close all other GPU apps including browsers (Chrome eats VRAM). |
| Training reward never improves | The PPO config may have an issue with the task; check the rew/* breakdown in TensorBoard — if termination rewards dominate, the robot is falling too much. Lower curriculum velocity or adjust action scaling. |
| `command_manager` AttributeError | mjlab version mismatch with the patch. In a Python REPL: `dir(env.unwrapped)` to find the actual command interface. |
| play_ros2.py runs but G1 ignores /cmd_vel | Either the command override never reaches the policy (debug with `print(cmd_term.vel_command_b)` in the loop) or `/cmd_vel` isn't being delivered (`ros2 topic echo /cmd_vel`). |
| `/scan` shows the G1's own body as hits | Use the `bodyexclude` parameter of `mj_ray` to exclude the robot's bodies, or set the ray origin further from the body (increase `height_offset`). |
| `mj_ray` is slow / drops sim FPS | Reduce `n_rays` (try 180 instead of 360), or move scan publishing to a separate thread. |
| slam_toolbox map is fragmented | Robot moves too fast. Lower `max_vel_x` in your teleop, drive more slowly. |
| Nav2 plans path but G1 doesn't move | Check `ros2 topic echo /cmd_vel` — if Nav2's commands stream but the robot doesn't react, the override path in `play_ros2.py` is broken. |
| Nav2 oscillates / overshoots waypoints | DWB velocity limits exceed what the policy can track. Lower `max_vel_x` and `acc_lim_x` in nav2_params. |
| TF tree broken — map not reachable from base_link | slam_toolbox isn't publishing map→odom. Confirm it's running and `/scan` is being received at expected rate. |

---

## Reference repos

- mjlab (the framework): https://github.com/mujocolab/mjlab
- unitree_rl_mjlab: https://github.com/unitreerobotics/unitree_rl_mjlab
- unitree_mujoco (sim2real harness with DDS): https://github.com/unitreerobotics/unitree_mujoco
- unitree_ros2 (ROS 2 wrappers for Unitree DDS, if you want closer sim2real): https://github.com/unitreerobotics/unitree_ros2
- MuJoCo Python docs: https://mujoco.readthedocs.io/
- Nav2 docs: https://docs.nav2.org/
- slam_toolbox: https://github.com/SteveMacenski/slam_toolbox

---

*Plan generated for: Ubuntu 22.04 · RTX 3060 Laptop 6 GB · MuJoCo (mjlab + unitree_rl_mjlab) · ROS 2 Humble · Nav2 · slam_toolbox*
