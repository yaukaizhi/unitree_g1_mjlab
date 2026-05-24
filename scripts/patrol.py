#!/usr/bin/env python3.10
"""Security patrol: drive the G1 to a viewing pose in front of each ArUco-
tagged human in sequence, capture detections during the pause, then print
a per-stop summary.

Run from a ROS-sourced shell (system Python 3.10) after Nav2 is fully up:

    source /opt/ros/humble/setup.bash && export ROS_DOMAIN_ID=0
    python3.10 scripts/patrol.py            # one pass
    python3.10 scripts/patrol.py --loop     # patrol forever

Depends on:
  /follow_waypoints  (nav2_msgs/action/FollowWaypoints — provided by Nav2)
  /security/status   (std_msgs/String  — provided by security_id_check.py)

Marker IDs + positions must match HUMAN_POSITIONS in scripts/play_ros2.py
and AUTHORIZED_IDS in scripts/security_id_check.py.
"""

import argparse
import math
import re
import sys
from collections import defaultdict

import rclpy
from rclpy.action import ActionClient
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile, QoSReliabilityPolicy
from builtin_interfaces.msg import Duration as DurationMsg
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import FollowWaypoints
from std_msgs.msg import ColorRGBA, String
from visualization_msgs.msg import Marker, MarkerArray


# (expected_badge_id_or_None, (world_x, world_y))
# `None` means we expect the human at this stop to have no badge — the
# absence of a detected ArUco IS the unauthorized signal.
# Mirrors HUMANS in scripts/play_ros2.py and AUTHORIZED_IDS in
# scripts/security_id_check.py.
PATROL_STOPS: list[tuple[int | None, tuple[float, float]]] = [
  (1,    ( 0.0,  3.5)),   # N  — authorized
  (2,    (-3.2, -1.8)),   # SW — authorized
  (None, ( 3.2, -1.8)),   # SE — unauthorized (no badge)
]

VIEW_STANDOFF_M = 2.0   # how far in front of each human the robot stops
LOOP_INTER_STOP_SEC = 3.0   # pause between full patrol passes when --loop

# /security/markers MarkerArray frame + topic. Hovers a colored cylinder
# and a text label above each human so the unauthorized one is visually
# flagged in RViz even though they carry no ArUco.
MARKER_FRAME = "map"
MARKER_TOPIC = "/security/markers"
MARKER_HEIGHT = 2.2     # cylinder center above floor (top of head ≈ 1.95 m)
MARKER_TEXT_HEIGHT = 2.55

# Status colors (RGBA, 0-1).
COLOR_PENDING = (0.55, 0.55, 0.55, 1.0)    # gray
COLOR_AUTHORIZED = (0.0, 0.85, 0.0, 1.0)   # green
COLOR_UNAUTHORIZED = (0.95, 0.05, 0.05, 1.0)  # red

_STATUS_RE = re.compile(r"authorized:\s*\[([^\]]*)\];\s*unauthorized:\s*\[([^\]]*)\]")


def _parse_status(text: str) -> tuple[set[int], set[int]]:
  """Parse a `/security/status` payload into (authorized_ids, unauthorized_ids).
  Tolerates the empty-list form `authorized: []; unauthorized: []`."""
  m = _STATUS_RE.search(text)
  if not m:
    return set(), set()

  def _ids(s: str) -> set[int]:
    return {int(tok) for tok in s.split(",") if tok.strip().isdigit()}

  return _ids(m.group(1)), _ids(m.group(2))


def _view_pose(hx: float, hy: float, standoff: float) -> tuple[float, float, float]:
  """Pose for the robot 'standoff' meters closer to origin than the human,
  oriented so its +x (forward) points at the human."""
  r = math.hypot(hx, hy)
  vx = hx * (1.0 - standoff / r)
  vy = hy * (1.0 - standoff / r)
  yaw = math.atan2(hy - vy, hx - vx)
  return vx, vy, yaw


def _yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
  return (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0))


class PatrolNode(Node):
  def __init__(self):
    super().__init__("g1_patrol")
    self._client = ActionClient(self, FollowWaypoints, "/follow_waypoints")
    self.create_subscription(String, "/security/status", self._on_status, 10)

    # Latched (TRANSIENT_LOCAL) marker publisher — RViz picks up the last
    # state even if it starts after the patrol.
    marker_qos = QoSProfile(
      depth=1,
      reliability=QoSReliabilityPolicy.RELIABLE,
      durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
    )
    self._marker_pub = self.create_publisher(MarkerArray, MARKER_TOPIC, marker_qos)

    # Track which waypoint feedback last reported; collect detections per stop.
    self._current_wp = -1
    self._seen_auth: dict[int, set[int]] = defaultdict(set)
    self._seen_unauth: dict[int, set[int]] = defaultdict(set)
    # Per-stop status string: "pending" / "authorized" / "unauthorized" /
    # "rejected" / "missing" / "extra".
    self._status: dict[int, str] = {i: "pending" for i in range(len(PATROL_STOPS))}
    self._publish_markers()

  def _on_status(self, msg: String) -> None:
    if self._current_wp < 0 or self._current_wp >= len(PATROL_STOPS):
      return
    a, u = _parse_status(msg.data)
    if a:
      self._seen_auth[self._current_wp] |= a
    if u:
      self._seen_unauth[self._current_wp] |= u

  def _on_feedback(self, fb) -> None:
    idx = int(fb.feedback.current_waypoint)
    if idx == self._current_wp:
      return
    # Finalize the just-completed stop (if any) before moving on.
    if 0 <= self._current_wp < len(PATROL_STOPS):
      self._finalize_stop(self._current_wp)
    self._current_wp = idx
    if 0 <= idx < len(PATROL_STOPS):
      badge, (hx, hy) = PATROL_STOPS[idx]
      label = f"badge #{badge}" if badge is not None else "no badge expected"
      self.get_logger().info(
        f"[stop {idx + 1}/{len(PATROL_STOPS)}] checking human at "
        f"({hx:+.2f}, {hy:+.2f}) — {label}"
      )

  def _finalize_stop(self, idx: int) -> None:
    """Decide the per-stop verdict, log it, and refresh the RViz markers."""
    badge, _ = PATROL_STOPS[idx]
    auth = self._seen_auth.get(idx, set())
    unauth = self._seen_unauth.get(idx, set())
    if badge is None:
      if not (auth or unauth):
        self._status[idx] = "unauthorized"
      else:
        self._status[idx] = "extra"
    else:
      if badge in auth:
        self._status[idx] = "authorized"
      elif badge in unauth:
        self._status[idx] = "rejected"
      else:
        self._status[idx] = "missing"
    self._publish_markers()

  def _build_goal(self) -> FollowWaypoints.Goal:
    goal = FollowWaypoints.Goal()
    now = self.get_clock().now().to_msg()
    for _, (hx, hy) in PATROL_STOPS:
      vx, vy, yaw = _view_pose(hx, hy, VIEW_STANDOFF_M)
      qw, _qx, _qy, qz = _yaw_to_quat(yaw)
      ps = PoseStamped()
      ps.header.frame_id = "map"
      ps.header.stamp = now
      ps.pose.position.x = float(vx)
      ps.pose.position.y = float(vy)
      ps.pose.orientation.w = float(qw)
      ps.pose.orientation.z = float(qz)
      goal.poses.append(ps)
    return goal

  def patrol_once(self) -> bool:
    if not self._client.wait_for_server(timeout_sec=10.0):
      self.get_logger().error("/follow_waypoints action server unavailable")
      return False
    # Reset per-pass state and push initial pending markers.
    self._current_wp = -1
    self._seen_auth.clear()
    self._seen_unauth.clear()
    self._status = {i: "pending" for i in range(len(PATROL_STOPS))}
    self._publish_markers()

    self.get_logger().info(
      f"starting patrol — {len(PATROL_STOPS)} stops, standoff {VIEW_STANDOFF_M:.1f} m"
    )
    send_future = self._client.send_goal_async(
      self._build_goal(), feedback_callback=self._on_feedback
    )
    rclpy.spin_until_future_complete(self, send_future)
    handle = send_future.result()
    if handle is None or not handle.accepted:
      self.get_logger().error("FollowWaypoints goal REJECTED")
      return False

    result_future = handle.get_result_async()
    rclpy.spin_until_future_complete(self, result_future)
    # Final stop's feedback wouldn't trigger another _on_feedback transition,
    # so finalize the last waypoint here.
    if 0 <= self._current_wp < len(PATROL_STOPS):
      self._finalize_stop(self._current_wp)
    self._print_report()
    return True

  def _publish_markers(self) -> None:
    """Publish two markers per human (status cylinder + text label) so the
    3D RViz view shows AUTHORIZED / UNAUTHORIZED / PENDING above each."""
    arr = MarkerArray()
    now = self.get_clock().now().to_msg()
    for idx, (badge, (hx, hy)) in enumerate(PATROL_STOPS):
      status = self._status.get(idx, "pending")
      if status == "authorized":
        color = COLOR_AUTHORIZED
        text = f"AUTHORIZED #{badge}"
      elif status == "unauthorized":
        color = COLOR_UNAUTHORIZED
        text = "UNAUTHORIZED\n(no badge)"
      elif status == "rejected":
        color = COLOR_UNAUTHORIZED
        text = f"BADGE #{badge}\nREJECTED"
      elif status == "missing":
        color = COLOR_PENDING
        text = f"NO BADGE SEEN\n(expected #{badge})"
      elif status == "extra":
        color = COLOR_UNAUTHORIZED
        text = "UNEXPECTED BADGE"
      else:
        color = COLOR_PENDING
        text = "pending..."

      # Cylinder (status indicator above head)
      cyl = Marker()
      cyl.header.frame_id = MARKER_FRAME
      cyl.header.stamp = now
      cyl.ns = "security_status"
      cyl.id = idx * 2
      cyl.type = Marker.CYLINDER
      cyl.action = Marker.ADD
      cyl.pose.position.x = float(hx)
      cyl.pose.position.y = float(hy)
      cyl.pose.position.z = float(MARKER_HEIGHT)
      cyl.pose.orientation.w = 1.0
      cyl.scale.x = 0.30
      cyl.scale.y = 0.30
      cyl.scale.z = 0.30
      cyl.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
      cyl.lifetime = DurationMsg(sec=0)  # forever (until overwritten)
      arr.markers.append(cyl)

      # Text label
      txt = Marker()
      txt.header.frame_id = MARKER_FRAME
      txt.header.stamp = now
      txt.ns = "security_status_text"
      txt.id = idx * 2 + 1
      txt.type = Marker.TEXT_VIEW_FACING
      txt.action = Marker.ADD
      txt.pose.position.x = float(hx)
      txt.pose.position.y = float(hy)
      txt.pose.position.z = float(MARKER_TEXT_HEIGHT)
      txt.pose.orientation.w = 1.0
      txt.scale.z = 0.22  # text height in meters
      txt.color = ColorRGBA(r=color[0], g=color[1], b=color[2], a=color[3])
      txt.text = text
      txt.lifetime = DurationMsg(sec=0)
      arr.markers.append(txt)

    self._marker_pub.publish(arr)

  def _print_report(self) -> None:
    print("\n" + "=" * 60)
    print(" PATROL REPORT".center(60))
    print("=" * 60)
    for idx, (badge, (hx, hy)) in enumerate(PATROL_STOPS):
      auth = self._seen_auth.get(idx, set())
      unauth = self._seen_unauth.get(idx, set())
      detected = sorted(auth | unauth)

      if badge is None:
        # Expecting no badge — that's how "unauthorized" is declared.
        if not detected:
          outcome = "UNAUTHORIZED ✗  (no badge detected)"
        else:
          outcome = f"UNEXPECTED BADGE(S) {detected}  (was supposed to be unbadged!)"
      else:
        # Expecting a specific authorized badge.
        if badge in auth:
          outcome = f"AUTHORIZED ✓  (badge #{badge})"
        elif badge in unauth:
          outcome = f"BADGE #{badge} REJECTED  (id not in authorized list)"
        else:
          outcome = f"NO BADGE SEEN  (expected #{badge}; sensor or pose issue?)"

      print(f" stop {idx + 1}: ({hx:+.2f}, {hy:+.2f})  ->  {outcome}")
      extras = [d for d in detected if d != badge]
      if extras:
        print(f"           (also saw badges: {extras})")
    print("=" * 60 + "\n")


def main(argv=None):
  ap = argparse.ArgumentParser()
  ap.add_argument("--loop", action="store_true", help="patrol forever")
  args = ap.parse_args(argv)

  rclpy.init()
  node = PatrolNode()
  try:
    if args.loop:
      while rclpy.ok():
        node.patrol_once()
        node.get_logger().info(
          f"loop: sleeping {LOOP_INTER_STOP_SEC:.0f}s before next pass"
        )
        # Spin briefly so the node stays responsive.
        deadline = node.get_clock().now().nanoseconds + int(LOOP_INTER_STOP_SEC * 1e9)
        while node.get_clock().now().nanoseconds < deadline and rclpy.ok():
          rclpy.spin_once(node, timeout_sec=0.1)
    else:
      node.patrol_once()
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  sys.exit(main())
