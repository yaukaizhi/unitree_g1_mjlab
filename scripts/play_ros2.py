"""Script to play RL agent with RSL-RL, driven by ROS 2 via UDP bridge.

The ROS 2 side runs as a separate Python 3.10 process (scripts/ros_bridge.py) because
rclpy ships only for the Python version ROS 2 was built against (3.10 on Humble), while
this script runs in a Python 3.11 conda env.

UDP wire protocol (all little-endian):
  127.0.0.1:9871 — ROS -> sim    /cmd_vel     <fff           (vx, vy, wz)
  127.0.0.1:9872 — sim -> ROS    /scan        <I{N}f         (n_rays, ranges...)
  127.0.0.1:9873 — sim -> ROS    /odom        <13f           (pos, quat_wxyz, vb, wb)
"""

import io
import math
import os
import random
import socket
import struct
import sys
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import tyro
from PIL import Image

import mujoco
import mujoco_warp as mjwarp

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import list_tasks, load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.tracking.mdp import MotionCommandCfg
from mjlab.utils.os import get_wandb_checkpoint_path
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer


CMDVEL_UDP_HOST = "127.0.0.1"
CMDVEL_UDP_PORT = 9871
CMDVEL_PACKET_FMT = "<fff"  # vx, vy, wz as little-endian float32

SCAN_UDP_HOST = "127.0.0.1"
SCAN_UDP_PORT = 9872
LIDAR_BODY_NAME = "robot/pelvis"
LIDAR_N_RAYS = 180
LIDAR_MAX_RANGE = 12.0
LIDAR_MIN_RANGE = 0.15
LIDAR_HEIGHT_OFFSET = 1.0  # above the pelvis; ~1.8 m off ground, clears torso/arms
SCAN_DECIMATION = 5  # publish every 5th env step (~10 Hz at 50 Hz control)

ODOM_UDP_HOST = "127.0.0.1"
ODOM_UDP_PORT = 9873
ODOM_PACKET_FMT = "<13f"  # pos[3], quat_wxyz[4], body_lin_vel[3], body_ang_vel[3]
ODOM_BODY_NAME = "robot/pelvis"  # the base link used by /odom and TF

CAMERA_UDP_HOST = "127.0.0.1"
CAMERA_UDP_PORT = 9874
CAMERA_NAME = "robot/rgb_front"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_DECIMATION = 10  # publish every 10th env step (~5 Hz at 50 Hz control)
CAMERA_JPEG_QUALITY = 75

HUMAN_MARKER_IDS = (1, 2, 3)
HUMAN_MARKER_DIR = Path(__file__).resolve().parent.parent / "src" / "assets" / "markers"
HUMAN_BOUNDS = (-4.0, 4.0)            # sample positions in this square
HUMAN_KEEPOUT_ROBOT = 1.5             # min distance from robot spawn (0, 0)
HUMAN_KEEPOUT_OBSTACLE = 0.8          # extra clearance around room obstacles
HUMAN_MIN_SEPARATION = 1.2            # min distance between humans


def add_room_obstacles(spec):
  """Inject a 10x10 m walled room with asymmetric features into the scene MjSpec.

  Geometry is intentionally non-symmetric (L-shape in the NE corner + varied
  pillar sizes) so AMCL/SLAM scan-matching has unambiguous landmarks. A bare
  rectangle with identical pillars caused AMCL to drift after sustained
  motion. Called as scene.spec_fn after entities/sensors are added but
  before compilation; play_ros2-only (training uses the bare plane).
  """
  half_x = 5.0
  half_y = 5.0
  wall_thickness = 0.1
  wall_height = 2.0
  walls = [
    # (name, hx, hy, hz, x, y)
    ("wall_north", half_x + wall_thickness, wall_thickness, wall_height,  0.0,  half_y),
    ("wall_south", half_x + wall_thickness, wall_thickness, wall_height,  0.0, -half_y),
    ("wall_east",  wall_thickness, half_y + wall_thickness, wall_height,  half_x, 0.0),
    ("wall_west",  wall_thickness, half_y + wall_thickness, wall_height, -half_x, 0.0),
    # L-shaped landmark in the NE corner — unique orientation cue for SLAM.
    ("l_stub_v",   wall_thickness, 1.0, wall_height,  3.0, 4.0),
    ("l_stub_h",   1.0, wall_thickness, wall_height,  4.0, 3.0),
  ]
  for name, hx, hy, hz, x, y in walls:
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [hx, hy, hz]
    g.pos = [x, y, hz]
    g.rgba = [0.6, 0.6, 0.7, 1.0]

  # Varied pillars — different sizes/aspect ratios so scans distinguish them.
  # (name, hx, hy, x, y)
  pillars = [
    ("pillar_large_sw", 0.5, 0.5, -3.0, -3.0),  # 1.0 m square — SW
    ("pillar_slab",     0.8, 0.2,  1.5,  0.0),  # 1.6 x 0.4 m slab — center
    ("pillar_small_nw", 0.2, 0.2, -2.0,  2.5),  # 0.4 m square — NW
  ]
  for name, hx, hy, x, y in pillars:
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.size = [hx, hy, 1.0]
    g.pos = [x, y, 1.0]
    g.rgba = [0.5, 0.35, 0.25, 1.0]


def _sample_human_positions(seed: int, n: int) -> list[tuple[float, float]]:
  """Rejection-sample n positions inside HUMAN_BOUNDS, avoiding room obstacles,
  the robot spawn, and other humans. Obstacle list MUST mirror add_room_obstacles.
  """
  obstacles = [
    # (x, y, radius)
    (-3.0, -3.0, 0.71),   # pillar_large_sw (0.5√2)
    ( 1.5,  0.0, 0.83),   # pillar_slab (0.8 long-axis)
    (-2.0,  2.5, 0.29),   # pillar_small_nw (0.2√2)
    ( 3.0,  4.0, 1.10),   # L-stub vertical (envelope of 2 m span)
    ( 4.0,  3.0, 1.10),   # L-stub horizontal
  ]
  rng = random.Random(seed)
  out: list[tuple[float, float]] = []
  for _ in range(2000):
    if len(out) >= n:
      break
    x = rng.uniform(*HUMAN_BOUNDS)
    y = rng.uniform(*HUMAN_BOUNDS)
    if math.hypot(x, y) < HUMAN_KEEPOUT_ROBOT:
      continue
    if any(math.hypot(x - ox, y - oy) < orad + HUMAN_KEEPOUT_OBSTACLE
           for ox, oy, orad in obstacles):
      continue
    if any(math.hypot(x - px, y - py) < HUMAN_MIN_SEPARATION for px, py in out):
      continue
    out.append((x, y))
  if len(out) < n:
    raise RuntimeError(
      f"Failed to sample {n} human positions (got {len(out)}); loosen constraints?"
    )
  return out


def add_humans(spec, seed: int = 0):
  """Inject 3 humanoid placeholders with ArUco chest plates.

  Each human is a vertical cylinder body + sphere head + thin square chest
  plate carrying a unique ArUco marker. The body is yawed so the plate
  faces the room center (0, 0) — gives the robot's camera a clear shot
  from any approach toward origin. Marker IDs map to authorization in
  scripts/security_id_check.py; keep both lists in sync.
  """
  if not HUMAN_MARKER_DIR.exists():
    raise FileNotFoundError(
      f"ArUco marker dir missing: {HUMAN_MARKER_DIR}. Regenerate with the "
      f"snippet in scripts/security_id_check.py docstring."
    )

  # ArUco texture + material assets (one per marker ID).
  for marker_id in HUMAN_MARKER_IDS:
    png_path = HUMAN_MARKER_DIR / f"aruco_4x4_{marker_id}.png"
    if not png_path.exists():
      raise FileNotFoundError(f"Missing ArUco PNG: {png_path}")
    tex = spec.add_texture()
    tex.name = f"aruco_tex_{marker_id}"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.file = str(png_path)
    mat = spec.add_material()
    mat.name = f"aruco_mat_{marker_id}"
    mat.textures[int(mujoco.mjtTextureRole.mjTEXROLE_RGB)] = f"aruco_tex_{marker_id}"
    mat.texuniform = False
    mat.rgba = [1.0, 1.0, 1.0, 1.0]

  positions = _sample_human_positions(seed, len(HUMAN_MARKER_IDS))
  for (x, y), marker_id in zip(positions, HUMAN_MARKER_IDS):
    # Yaw so body's +x axis points at origin (room center).
    yaw = math.atan2(-y, -x)
    body = spec.worldbody.add_body()
    body.name = f"human_{marker_id}"
    body.pos = [x, y, 0.0]
    body.quat = [math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)]

    # Torso — vertical cylinder, ~0.9 m tall.
    torso = body.add_geom()
    torso.name = f"human_{marker_id}_torso"
    torso.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    torso.size = [0.16, 0.45, 0.0]  # (radius, half_length, unused)
    torso.pos = [0.0, 0.0, 0.45]
    torso.rgba = [0.6, 0.45, 0.4, 1.0]

    # Head — sphere on top.
    head = body.add_geom()
    head.name = f"human_{marker_id}_head"
    head.type = mujoco.mjtGeom.mjGEOM_SPHERE
    head.size = [0.12, 0.0, 0.0]
    head.pos = [0.0, 0.0, 1.05]
    head.rgba = [0.95, 0.78, 0.62, 1.0]

    # Chest plate carrying the ArUco marker (square face, 0.32×0.32 m).
    # Thin in body-local x; pos.x = torso radius + small offset so it sits
    # just in front of the cylinder.
    plate = body.add_geom()
    plate.name = f"human_{marker_id}_chest"
    plate.type = mujoco.mjtGeom.mjGEOM_BOX
    plate.size = [0.005, 0.16, 0.16]
    plate.pos = [0.17, 0.0, 0.65]
    plate.material = f"aruco_mat_{marker_id}"


def populate_scene(spec):
  """Combined scene.spec_fn — room obstacles + 3 humans with ArUco markers."""
  add_room_obstacles(spec)
  add_humans(spec, seed=HUMAN_SEED)


# Set at module load; can be overridden by CLI via main().
HUMAN_SEED = 0


class CmdVelReceiver:
  """UDP receiver for /cmd_vel forwarded by the ROS bridge process."""

  def __init__(self, host: str = CMDVEL_UDP_HOST, port: int = CMDVEL_UDP_PORT):
    self.vx = 0.0
    self.vy = 0.0
    self.wz = 0.0
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self._sock.bind((host, port))
    self._sock.settimeout(0.5)
    self._stop = threading.Event()
    self._thread = threading.Thread(target=self._loop, daemon=True)
    self._thread.start()
    print(f"[play_ros2] CmdVel UDP receiver listening on {host}:{port}")

  def _loop(self) -> None:
    pkt_size = struct.calcsize(CMDVEL_PACKET_FMT)
    while not self._stop.is_set():
      try:
        data, _ = self._sock.recvfrom(pkt_size)
      except socket.timeout:
        continue
      except OSError:
        break
      if len(data) != pkt_size:
        continue
      self.vx, self.vy, self.wz = struct.unpack(CMDVEL_PACKET_FMT, data)

  def close(self) -> None:
    self._stop.set()
    try:
      self._sock.close()
    except OSError:
      pass


class ScanSender:
  """Packs a ranges array into a UDP packet and sends to the ROS bridge."""

  def __init__(self, host: str = SCAN_UDP_HOST, port: int = SCAN_UDP_PORT):
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._addr = (host, port)

  def send(self, ranges: np.ndarray) -> None:
    pkt = struct.pack(f"<I{len(ranges)}f", len(ranges), *ranges.astype(np.float32))
    self._sock.sendto(pkt, self._addr)

  def close(self) -> None:
    try:
      self._sock.close()
    except OSError:
      pass


class CameraSender:
  """Sends a JPEG-encoded RGB frame as a single UDP datagram to the ROS bridge.

  Packet format: `<I{N}s` — 4-byte little-endian length, then N JPEG bytes.
  A typical 640x480 indoor scene compresses to ~30-60 KB, well below the
  ~65 KB practical UDP payload limit on localhost.
  """

  def __init__(self, host: str = CAMERA_UDP_HOST, port: int = CAMERA_UDP_PORT):
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._addr = (host, port)

  def send(self, jpeg_bytes: bytes) -> None:
    pkt = struct.pack("<I", len(jpeg_bytes)) + jpeg_bytes
    try:
      self._sock.sendto(pkt, self._addr)
    except OSError:
      pass  # best-effort: drop frame if buffer full / unreachable

  def close(self) -> None:
    try:
      self._sock.close()
    except OSError:
      pass


class OdomSender:
  """Packs base body pose + body-frame velocities and sends to the ROS bridge."""

  def __init__(self, host: str = ODOM_UDP_HOST, port: int = ODOM_UDP_PORT):
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._addr = (host, port)

  def send(
    self,
    pos: np.ndarray,        # shape (3,)
    quat_wxyz: np.ndarray,  # shape (4,) in MuJoCo order (w, x, y, z)
    lin_vel_b: np.ndarray,  # shape (3,) body frame
    ang_vel_b: np.ndarray,  # shape (3,) body frame
  ) -> None:
    pkt = struct.pack(
      ODOM_PACKET_FMT,
      *pos.astype(np.float32),
      *quat_wxyz.astype(np.float32),
      *lin_vel_b.astype(np.float32),
      *ang_vel_b.astype(np.float32),
    )
    self._sock.sendto(pkt, self._addr)

  def close(self) -> None:
    try:
      self._sock.close()
    except OSError:
      pass


def cast_2d_scan(
  model: mujoco.MjModel,
  data: mujoco.MjData,
  body_id: int,
  n_rays: int = LIDAR_N_RAYS,
  max_range: float = LIDAR_MAX_RANGE,
  height_offset: float = LIDAR_HEIGHT_OFFSET,
  body_exclude: int = -1,
) -> np.ndarray:
  """Horizontal ring of rays from above the given body. Returns ranges (n_rays,) float32.

  Rays span [-pi, pi) in the body frame, sweeping counter-clockwise.
  Hits closer than 0 or further than max_range are reported as max_range.
  """
  pos = data.xpos[body_id].copy()
  pos[2] += height_offset
  rot = data.xmat[body_id].reshape(3, 3).copy()

  ranges = np.full(n_rays, max_range, dtype=np.float32)
  geomid = np.zeros(1, dtype=np.int32)
  for i in range(n_rays):
    angle = -math.pi + 2.0 * math.pi * i / n_rays
    local_dir = np.array([math.cos(angle), math.sin(angle), 0.0])
    world_dir = rot @ local_dir
    dist = mujoco.mj_ray(
      model, data, pos, world_dir,
      None,           # geomgroup mask: include all
      1,              # flg_static: include static geoms
      body_exclude,   # exclude this body from hits
      geomid,
    )
    if 0.0 <= dist < max_range:
      ranges[i] = float(dist)
  return ranges


class RosNativeMujocoViewer(NativeMujocoViewer):
  """Native viewer that bridges /cmd_vel, /scan, and /odom with ROS over UDP."""

  def __init__(
    self,
    env,
    policy,
    cmd_vel: CmdVelReceiver,
    scan_sender: ScanSender | None,
    odom_sender: OdomSender | None,
    camera_sender: CameraSender | None = None,
    **kwargs,
  ):
    super().__init__(env, policy, **kwargs)
    self._cmd = cmd_vel
    self._twist = env.unwrapped.command_manager.get_term("twist")

    self._scan_sender = scan_sender
    self._odom_sender = odom_sender
    self._camera_sender = camera_sender
    needs_mj = (
      scan_sender is not None or odom_sender is not None or camera_sender is not None
    )
    if needs_mj:
      sim = env.unwrapped.sim
      self._mj_model = sim.mj_model
      self._mj_data = sim.mj_data
      self._wp_data = sim.wp_data
      if scan_sender is not None:
        lidar_body_id = mujoco.mj_name2id(
          self._mj_model, mujoco.mjtObj.mjOBJ_BODY, LIDAR_BODY_NAME
        )
        if lidar_body_id < 0:
          raise RuntimeError(f"LiDAR body '{LIDAR_BODY_NAME}' not found in model")
        self._lidar_body_id = lidar_body_id
      if odom_sender is not None:
        odom_body_id = mujoco.mj_name2id(
          self._mj_model, mujoco.mjtObj.mjOBJ_BODY, ODOM_BODY_NAME
        )
        if odom_body_id < 0:
          raise RuntimeError(f"Odom body '{ODOM_BODY_NAME}' not found in model")
        self._odom_body_id = odom_body_id
      if camera_sender is not None:
        cam_id = mujoco.mj_name2id(
          self._mj_model, mujoco.mjtObj.mjOBJ_CAMERA, CAMERA_NAME
        )
        if cam_id < 0:
          raise RuntimeError(f"Camera '{CAMERA_NAME}' not found in compiled model")
        self._camera_id = cam_id
        self._renderer = mujoco.Renderer(
          self._mj_model, height=CAMERA_HEIGHT, width=CAMERA_WIDTH
        )
      self._sensor_counter = 0
      self._camera_counter = 0

  def _execute_step(self) -> bool:
    # Inject /cmd_vel into vel_command_b BEFORE get_observations() reads it.
    # Disable heading/standing logic so _update_command doesn't override our values.
    self._twist.vel_command_b[:, 0] = self._cmd.vx
    self._twist.vel_command_b[:, 1] = self._cmd.vy
    self._twist.vel_command_b[:, 2] = self._cmd.wz
    self._twist.is_standing_env[:] = False
    self._twist.is_heading_env[:] = False

    ok = super()._execute_step()

    # Publish /scan and /odom at ~10 Hz (every SCAN_DECIMATION steps).
    # Both share a single GPU->CPU state copy.
    synced_this_step = False
    if ok and (self._scan_sender is not None or self._odom_sender is not None):
      self._sensor_counter += 1
      if self._sensor_counter >= SCAN_DECIMATION:
        self._sensor_counter = 0
        mjwarp.get_data_into(self._mj_data, self._mj_model, self._wp_data, world_id=0)
        mujoco.mj_kinematics(self._mj_model, self._mj_data)
        synced_this_step = True

        if self._scan_sender is not None:
          ranges = cast_2d_scan(
            self._mj_model,
            self._mj_data,
            self._lidar_body_id,
            body_exclude=self._lidar_body_id,
          )
          self._scan_sender.send(ranges)

        if self._odom_sender is not None:
          pos = self._mj_data.xpos[self._odom_body_id].copy()
          quat_wxyz = self._mj_data.xquat[self._odom_body_id].copy()
          # mj_objectVelocity returns [wx, wy, wz, vx, vy, vz] in local (body) frame
          # when flg_local=1. Splitting into ang_vel_b + lin_vel_b for ROS twist.
          vel6 = np.zeros(6, dtype=np.float64)
          mujoco.mj_objectVelocity(
            self._mj_model, self._mj_data,
            mujoco.mjtObj.mjOBJ_BODY, self._odom_body_id, vel6, 1,
          )
          ang_vel_b = vel6[0:3]
          lin_vel_b = vel6[3:6]
          self._odom_sender.send(pos, quat_wxyz, lin_vel_b, ang_vel_b)

    # Camera at its own (slower) cadence — every CAMERA_DECIMATION steps.
    # Renderer needs synced host MjData; reuse the sync from the /scan branch
    # if it just happened this step, otherwise sync now.
    if ok and self._camera_sender is not None:
      self._camera_counter += 1
      if self._camera_counter >= CAMERA_DECIMATION:
        self._camera_counter = 0
        if not synced_this_step:
          mjwarp.get_data_into(self._mj_data, self._mj_model, self._wp_data, world_id=0)
          mujoco.mj_kinematics(self._mj_model, self._mj_data)
        self._renderer.update_scene(self._mj_data, camera=self._camera_id)
        frame = self._renderer.render()  # (H, W, 3) uint8 RGB
        buf = io.BytesIO()
        Image.fromarray(frame).save(buf, format="JPEG", quality=CAMERA_JPEG_QUALITY)
        self._camera_sender.send(buf.getvalue())
    return ok


@dataclass(frozen=True)
class PlayConfig:
  agent: Literal["zero", "random", "trained"] = "trained"
  checkpoint_file: str | None = None
  motion_file: str | None = None
  num_envs: int | None = None
  device: str | None = None
  video: bool = False
  video_length: int = 200
  video_height: int | None = None
  video_width: int | None = None
  camera: int | str | None = None
  viewer: Literal["auto", "native", "viser"] = "auto"
  no_terminations: bool = False
  """Disable all termination conditions (useful for viewing motions with dummy agents)."""
  no_camera: bool = False
  """Skip the onboard RGB camera render + UDP stream (saves GPU/CPU)."""
  humans_seed: int = 0
  """RNG seed for the 3 ArUco-marker humans' positions."""

  # Internal flag used by demo script.
  _demo_mode: tyro.conf.Suppress[bool] = False


def run_play(task_id: str, cfg: PlayConfig):
  configure_torch_backends()

  device = cfg.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

  env_cfg = load_env_cfg(task_id, play=True)
  agent_cfg = load_rl_cfg(task_id)

  DUMMY_MODE = cfg.agent in {"zero", "random"}
  TRAINED_MODE = not DUMMY_MODE

  # Disable terminations if requested (useful for viewing motions).
  if cfg.no_terminations:
    env_cfg.terminations = {}
    print("[INFO]: Terminations disabled")

  # Check if this is a tracking task by checking for motion command.
  is_tracking_task = "motion" in env_cfg.commands and isinstance(
    env_cfg.commands["motion"], MotionCommandCfg
  )

  if is_tracking_task and cfg._demo_mode:
    # Demo mode: use uniform sampling to see more diversity with num_envs > 1.
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)
    motion_cmd.sampling_mode = "uniform"

  if is_tracking_task:
    motion_cmd = env_cfg.commands["motion"]
    assert isinstance(motion_cmd, MotionCommandCfg)

    # Check for local motion file first (works for both dummy and trained modes).
    if cfg.motion_file is not None and Path(cfg.motion_file).exists():
      print(f"[INFO]: Using local motion file: {cfg.motion_file}")
      motion_cmd.motion_file = cfg.motion_file
    elif DUMMY_MODE:
      if not cfg.registry_name:
        raise ValueError(
          "Tracking tasks require either:\n"
          "  --motion-file /path/to/motion.npz (local file)\n"
          "  --registry-name your-org/motions/motion-name (download from WandB)"
        )
  log_dir: Path | None = None
  resume_path: Path | None = None
  if TRAINED_MODE:
    log_root_path = (Path("logs") / "rsl_rl" / agent_cfg.experiment_name).resolve()
    if cfg.checkpoint_file is not None:
      resume_path = Path(cfg.checkpoint_file)
      if not resume_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {resume_path}")
      print(f"[INFO]: Loading checkpoint: {resume_path.name}")
    else:
      if cfg.wandb_run_path is None:
        raise ValueError(
          "`wandb_run_path` is required when `checkpoint_file` is not provided."
        )
      resume_path, was_cached = get_wandb_checkpoint_path(
        log_root_path, Path(cfg.wandb_run_path)
      )
      # Extract run_id and checkpoint name from path for display.
      run_id = resume_path.parent.name
      checkpoint_name = resume_path.name
      cached_str = "cached" if was_cached else "downloaded"
      print(
        f"[INFO]: Loading checkpoint: {checkpoint_name} (run: {run_id}, {cached_str})"
      )
    log_dir = resume_path.parent

  if cfg.num_envs is not None:
    env_cfg.scene.num_envs = cfg.num_envs
  if cfg.video_height is not None:
    env_cfg.viewer.height = cfg.video_height
  if cfg.video_width is not None:
    env_cfg.viewer.width = cfg.video_width

  # Inject a 10x10 m walled room so SLAM has something to map.
  global HUMAN_SEED
  HUMAN_SEED = cfg.humans_seed
  env_cfg.scene.spec_fn = populate_scene

  # Deterministic spawn at (0, 0, yaw=0) so /odom and the saved map align.
  if "reset_base" in env_cfg.events:
    env_cfg.events["reset_base"].params["pose_range"] = {
      "x": (0.0, 0.0),
      "y": (0.0, 0.0),
      "z": (0.0, 0.0),
      "yaw": (0.0, 0.0),
    }

  render_mode = "rgb_array" if (TRAINED_MODE and cfg.video) else None
  if cfg.video and DUMMY_MODE:
    print(
      "[WARN] Video recording with dummy agents is disabled (no checkpoint/log_dir)."
    )
  env = ManagerBasedRlEnv(cfg=env_cfg, device=device, render_mode=render_mode)

  if TRAINED_MODE and cfg.video:
    print("[INFO] Recording videos during play")
    assert log_dir is not None  # log_dir is set in TRAINED_MODE block
    env = VideoRecorder(
      env,
      video_folder=log_dir / "videos" / "play",
      step_trigger=lambda step: step == 0,
      video_length=cfg.video_length,
      disable_logger=True,
    )

  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  if DUMMY_MODE:
    action_shape: tuple[int, ...] = env.unwrapped.action_space.shape
    if cfg.agent == "zero":

      class PolicyZero:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return torch.zeros(action_shape, device=env.unwrapped.device)

      policy = PolicyZero()
    else:

      class PolicyRandom:
        def __call__(self, obs) -> torch.Tensor:
          del obs
          return 2 * torch.rand(action_shape, device=env.unwrapped.device) - 1

      policy = PolicyRandom()
  else:
    runner_cls = load_runner_cls(task_id) or MjlabOnPolicyRunner
    runner = runner_cls(env, asdict(agent_cfg), device=device)
    runner.load(
      str(resume_path), load_cfg={"actor": True}, strict=True, map_location=device
    )
    policy = runner.get_inference_policy(device=device)

  if cfg.viewer == "viser":
    raise RuntimeError("play_ros2.py only supports the native viewer.")

  cmd_vel = CmdVelReceiver()
  scan_sender = ScanSender()
  odom_sender = OdomSender()
  camera_sender = None if cfg.no_camera else CameraSender()
  try:
    RosNativeMujocoViewer(
      env, policy,
      cmd_vel=cmd_vel,
      scan_sender=scan_sender,
      odom_sender=odom_sender,
      camera_sender=camera_sender,
    ).run()
  finally:
    cmd_vel.close()
    scan_sender.close()
    odom_sender.close()
    if camera_sender is not None:
      camera_sender.close()

  env.close()


def main():
  # Parse first argument to choose the task.
  # Import tasks to populate the registry.
  import mjlab.tasks  # noqa: F401
  import src.tasks

  all_tasks = list_tasks()
  chosen_task, remaining_args = tyro.cli(
    tyro.extras.literal_type_from_choices(all_tasks),
    add_help=False,
    return_unknown_args=True,
    config=mjlab.TYRO_FLAGS,
  )

  # Parse the rest of the arguments + allow overriding env_cfg and agent_cfg.
  agent_cfg = load_rl_cfg(chosen_task)

  args = tyro.cli(
    PlayConfig,
    args=remaining_args,
    default=PlayConfig(),
    prog=sys.argv[0] + f" {chosen_task}",
    config=mjlab.TYRO_FLAGS,
  )
  del remaining_args, agent_cfg

  run_play(chosen_task, args)


if __name__ == "__main__":
  main()
