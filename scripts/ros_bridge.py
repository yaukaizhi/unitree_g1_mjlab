#!/usr/bin/env python3.10
"""ROS 2 <-> mjlab UDP bridge.

Run from a ROS-sourced shell with system Python 3.10:
    source /opt/ros/humble/setup.bash
    python3.10 scripts/ros_bridge.py

Bridges in both directions because rclpy isn't installed in the mjlab conda env
(rclpy ships only for Python 3.10; the env is Python 3.11):

  /cmd_vel                        (ROS)  -> UDP 127.0.0.1:9871 -> play_ros2 CmdVelReceiver
  /scan                           (ROS)  <- UDP 127.0.0.1:9872 <- play_ros2 ScanSender
  /odom + odom->base_link TF      (ROS)  <- UDP 127.0.0.1:9873 <- play_ros2 OdomSender
  /camera/image_raw/compressed +  (ROS)  <- UDP 127.0.0.1:9874 <- play_ros2 CameraSender
  /camera/camera_info

Static TFs published once: base_link -> lidar_link, base_link -> camera_link.
"""

import socket
import struct
import threading

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist, TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import CameraInfo, CompressedImage, LaserScan
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

import math


CMDVEL_UDP_HOST = "127.0.0.1"
CMDVEL_UDP_PORT = 9871
CMDVEL_PACKET_FMT = "<fff"

SCAN_UDP_HOST = "127.0.0.1"
SCAN_UDP_PORT = 9872
SCAN_HEADER_FMT = "<I"       # leading uint32 = number of rays
SCAN_HEADER_SIZE = struct.calcsize(SCAN_HEADER_FMT)
SCAN_LIDAR_FRAME = "lidar_link"
SCAN_BASE_FRAME = "base_link"
SCAN_LIDAR_Z = 1.0           # must match LIDAR_HEIGHT_OFFSET in play_ros2.py
SCAN_RANGE_MIN = 0.15
SCAN_RANGE_MAX = 12.0

ODOM_UDP_HOST = "127.0.0.1"
ODOM_UDP_PORT = 9873
ODOM_PACKET_FMT = "<13f"     # pos[3], quat_wxyz[4], lin_vel_b[3], ang_vel_b[3]
ODOM_PACKET_SIZE = struct.calcsize(ODOM_PACKET_FMT)
ODOM_FRAME = "odom"

CAMERA_UDP_HOST = "127.0.0.1"
CAMERA_UDP_PORT = 9874
CAMERA_HEADER_FMT = "<I"     # leading uint32 = JPEG byte count
CAMERA_HEADER_SIZE = struct.calcsize(CAMERA_HEADER_FMT)
CAMERA_FRAME = "camera_link"
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOVY_DEG = 60.0        # must match the rgb_front fovy in g1*.xml
# Approximate static pose of the head-mounted camera in base_link (pelvis)
# frame, with the robot standing upright. Exact value drifts with torso/waist
# joints; close enough for RViz visualization & CameraInfo.
CAMERA_OFFSET_X = 0.08
CAMERA_OFFSET_Z = 0.95


class RosBridge(Node):
  def __init__(self):
    super().__init__("mjlab_ros_bridge")

    # /cmd_vel -> UDP
    self._cmdvel_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._cmdvel_addr = (CMDVEL_UDP_HOST, CMDVEL_UDP_PORT)
    self.create_subscription(Twist, "/cmd_vel", self._on_cmdvel, 10)

    # UDP -> /scan
    self._scan_pub = self.create_publisher(LaserScan, "/scan", 10)
    self._scan_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._scan_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self._scan_sock.bind((SCAN_UDP_HOST, SCAN_UDP_PORT))
    self._scan_sock.settimeout(0.5)
    self._stop = threading.Event()
    self._scan_thread = threading.Thread(target=self._scan_loop, daemon=True)
    self._scan_thread.start()

    # Static TFs (lidar + camera) are batched into a single sendTransform()
    # call. StaticTransformBroadcaster uses a latched/transient_local topic,
    # so each call to sendTransform OVERWRITES the published set — separate
    # calls clobber each other. Build them once and send together.
    self._static_tf = StaticTransformBroadcaster(self)
    static_stamp = self.get_clock().now().to_msg()

    lidar_tf = TransformStamped()
    lidar_tf.header.stamp = static_stamp
    lidar_tf.header.frame_id = SCAN_BASE_FRAME
    lidar_tf.child_frame_id = SCAN_LIDAR_FRAME
    lidar_tf.transform.translation.z = SCAN_LIDAR_Z
    lidar_tf.transform.rotation.w = 1.0

    # UDP -> /odom + dynamic TF odom -> base_link
    self._odom_pub = self.create_publisher(Odometry, "/odom", 10)
    self._tf_bcast = TransformBroadcaster(self)
    self._odom_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._odom_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self._odom_sock.bind((ODOM_UDP_HOST, ODOM_UDP_PORT))
    self._odom_sock.settimeout(0.5)
    self._odom_thread = threading.Thread(target=self._odom_loop, daemon=True)
    self._odom_thread.start()

    # UDP -> /camera/image_raw/compressed + /camera/camera_info
    self._image_pub = self.create_publisher(
      CompressedImage, "/camera/image_raw/compressed", 10
    )
    self._caminfo_pub = self.create_publisher(CameraInfo, "/camera/camera_info", 10)
    self._caminfo_msg = self._build_camera_info()
    self._camera_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._camera_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    self._camera_sock.bind((CAMERA_UDP_HOST, CAMERA_UDP_PORT))
    self._camera_sock.settimeout(0.5)
    self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
    self._camera_thread.start()

    # Static TF base_link -> camera_link (approximate; head-mounted forward cam).
    camera_tf = TransformStamped()
    camera_tf.header.stamp = static_stamp
    camera_tf.header.frame_id = SCAN_BASE_FRAME
    camera_tf.child_frame_id = CAMERA_FRAME
    camera_tf.transform.translation.x = CAMERA_OFFSET_X
    camera_tf.transform.translation.z = CAMERA_OFFSET_Z
    camera_tf.transform.rotation.w = 1.0

    # Publish both static transforms in a single message.
    self._static_tf.sendTransform([lidar_tf, camera_tf])

    self.get_logger().info(
      f"bridge up: /cmd_vel -> UDP {CMDVEL_UDP_PORT}, "
      f"UDP {SCAN_UDP_PORT} -> /scan ({SCAN_BASE_FRAME} -> {SCAN_LIDAR_FRAME}), "
      f"UDP {ODOM_UDP_PORT} -> /odom + TF ({ODOM_FRAME} -> {SCAN_BASE_FRAME}), "
      f"UDP {CAMERA_UDP_PORT} -> /camera/image_raw/compressed ({CAMERA_FRAME})"
    )

  def _on_cmdvel(self, msg: Twist) -> None:
    pkt = struct.pack(
      CMDVEL_PACKET_FMT, float(msg.linear.x), float(msg.linear.y), float(msg.angular.z)
    )
    self._cmdvel_sock.sendto(pkt, self._cmdvel_addr)

  def _scan_loop(self) -> None:
    while not self._stop.is_set():
      try:
        data, _ = self._scan_sock.recvfrom(65535)
      except socket.timeout:
        continue
      except OSError:
        break
      if len(data) < SCAN_HEADER_SIZE:
        continue
      (n,) = struct.unpack(SCAN_HEADER_FMT, data[:SCAN_HEADER_SIZE])
      expected = SCAN_HEADER_SIZE + n * 4
      if len(data) != expected:
        self.get_logger().warn(
          f"bad scan packet: header n={n} expected {expected} bytes, got {len(data)}"
        )
        continue
      ranges = struct.unpack(f"<{n}f", data[SCAN_HEADER_SIZE:])
      self._publish_scan(ranges)

  def _odom_loop(self) -> None:
    while not self._stop.is_set():
      try:
        data, _ = self._odom_sock.recvfrom(ODOM_PACKET_SIZE)
      except socket.timeout:
        continue
      except OSError:
        break
      if len(data) != ODOM_PACKET_SIZE:
        continue
      vals = struct.unpack(ODOM_PACKET_FMT, data)
      self._publish_odom(vals)

  def _publish_odom(self, vals) -> None:
    px, py, pz, qw, qx, qy, qz, vx, vy, vz, wx, wy, wz = vals
    now = self.get_clock().now().to_msg()

    odom = Odometry()
    odom.header.stamp = now
    odom.header.frame_id = ODOM_FRAME
    odom.child_frame_id = SCAN_BASE_FRAME
    odom.pose.pose.position.x = px
    odom.pose.pose.position.y = py
    odom.pose.pose.position.z = pz
    odom.pose.pose.orientation.x = qx
    odom.pose.pose.orientation.y = qy
    odom.pose.pose.orientation.z = qz
    odom.pose.pose.orientation.w = qw
    odom.twist.twist.linear.x = vx
    odom.twist.twist.linear.y = vy
    odom.twist.twist.linear.z = vz
    odom.twist.twist.angular.x = wx
    odom.twist.twist.angular.y = wy
    odom.twist.twist.angular.z = wz
    self._odom_pub.publish(odom)

    tf = TransformStamped()
    tf.header.stamp = now
    tf.header.frame_id = ODOM_FRAME
    tf.child_frame_id = SCAN_BASE_FRAME
    tf.transform.translation.x = px
    tf.transform.translation.y = py
    tf.transform.translation.z = pz
    tf.transform.rotation.x = qx
    tf.transform.rotation.y = qy
    tf.transform.rotation.z = qz
    tf.transform.rotation.w = qw
    self._tf_bcast.sendTransform(tf)

  def _camera_loop(self) -> None:
    while not self._stop.is_set():
      try:
        data, _ = self._camera_sock.recvfrom(131072)  # 128 KB, plenty for one JPEG
      except socket.timeout:
        continue
      except OSError:
        break
      if len(data) < CAMERA_HEADER_SIZE:
        continue
      (n,) = struct.unpack(CAMERA_HEADER_FMT, data[:CAMERA_HEADER_SIZE])
      expected = CAMERA_HEADER_SIZE + n
      if len(data) != expected:
        self.get_logger().warn(
          f"bad camera packet: header n={n} expected {expected} bytes, got {len(data)}"
        )
        continue
      self._publish_image(data[CAMERA_HEADER_SIZE:])

  def _build_camera_info(self) -> CameraInfo:
    msg = CameraInfo()
    msg.header.frame_id = CAMERA_FRAME
    msg.width = CAMERA_WIDTH
    msg.height = CAMERA_HEIGHT
    fy = CAMERA_HEIGHT / (2.0 * math.tan(math.radians(CAMERA_FOVY_DEG) / 2.0))
    fx = fy  # square pixels, same fov on both axes (MuJoCo cameras)
    cx = CAMERA_WIDTH / 2.0
    cy = CAMERA_HEIGHT / 2.0
    msg.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
    msg.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
    msg.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    msg.distortion_model = "plumb_bob"
    msg.d = [0.0, 0.0, 0.0, 0.0, 0.0]
    return msg

  def _publish_image(self, jpeg_bytes: bytes) -> None:
    now = self.get_clock().now().to_msg()
    img = CompressedImage()
    img.header.stamp = now
    img.header.frame_id = CAMERA_FRAME
    img.format = "jpeg"
    img.data = list(jpeg_bytes)  # CompressedImage.data is uint8[]
    self._image_pub.publish(img)
    self._caminfo_msg.header.stamp = now
    self._caminfo_pub.publish(self._caminfo_msg)

  def _publish_scan(self, ranges) -> None:
    n = len(ranges)
    msg = LaserScan()
    msg.header.stamp = self.get_clock().now().to_msg()
    msg.header.frame_id = SCAN_LIDAR_FRAME
    msg.angle_min = -math.pi
    msg.angle_max = math.pi
    msg.angle_increment = 2.0 * math.pi / n
    msg.range_min = SCAN_RANGE_MIN
    msg.range_max = SCAN_RANGE_MAX
    msg.ranges = list(ranges)
    msg.intensities = [1.0] * n  # constant; satisfies RViz "Intensity" color mode
    self._scan_pub.publish(msg)

  def destroy_node(self):
    self._stop.set()
    for sock in (self._scan_sock, self._cmdvel_sock, self._odom_sock, self._camera_sock):
      try:
        sock.close()
      except OSError:
        pass
    super().destroy_node()


def main():
  rclpy.init()
  node = RosBridge()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  main()
