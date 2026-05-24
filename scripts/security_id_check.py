#!/usr/bin/env python3.10
"""Security-guard ID check: detect ArUco markers in the G1's RGB stream and
classify each detection as AUTHORIZED or UNAUTHORIZED.

Run from a ROS-sourced shell:
    source /opt/ros/humble/setup.bash
    python3.10 scripts/security_id_check.py

Subscribes to:
  /camera/image_raw/compressed   (sensor_msgs/CompressedImage, format=jpeg)

Publishes:
  /security/image_annotated/compressed   (CompressedImage)  — frames with
      green boxes around authorized markers, red boxes around unauthorized.
  /security/status   (std_msgs/String)  — once per detected frame, e.g.
      "authorized: [1, 2]; unauthorized: [3]"

Marker ↔ authorization mapping is hardcoded for the demo; in a real
deployment this would come from a YAML config or a credentials database.
"""

import sys

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


# IDs in this set are AUTHORIZED. All others are UNAUTHORIZED. Keep this in
# sync with HUMAN_MARKER_IDS in scripts/play_ros2.py.
AUTHORIZED_IDS = {1, 2}
ALL_KNOWN_IDS = {1, 2, 3}


# cv2 4.5.4 (Ubuntu 22.04 / ROS Humble system Python) still uses the legacy
# aruco API. ArucoDetector class appeared in cv2 4.7.
ARUCO_DICT = cv2.aruco.Dictionary_get(cv2.aruco.DICT_4X4_50)
ARUCO_PARAMS = cv2.aruco.DetectorParameters_create()


class SecurityIdCheckNode(Node):
  def __init__(self):
    super().__init__("security_id_check")
    self._sub = self.create_subscription(
      CompressedImage, "/camera/image_raw/compressed", self._on_image, 10
    )
    self._image_pub = self.create_publisher(
      CompressedImage, "/security/image_annotated/compressed", 10
    )
    # Raw publisher so RViz's built-in Image display works without the
    # ros-humble-image-transport-plugins apt package.
    self._raw_pub = self.create_publisher(Image, "/security/image_annotated", 10)
    self._status_pub = self.create_publisher(String, "/security/status", 10)
    self.get_logger().info(
      f"security_id_check up: AUTHORIZED_IDS={sorted(AUTHORIZED_IDS)}"
    )

  def _on_image(self, msg: CompressedImage) -> None:
    arr = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
      self.get_logger().warn("could not decode incoming JPEG")
      return

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = cv2.aruco.detectMarkers(
      gray, ARUCO_DICT, parameters=ARUCO_PARAMS
    )

    authorized: list[int] = []
    unauthorized: list[int] = []
    if ids is not None:
      for marker_corners, marker_id in zip(corners, ids.flatten().tolist()):
        is_auth = marker_id in AUTHORIZED_IDS
        color = (0, 200, 0) if is_auth else (0, 0, 220)  # BGR
        label = f"{'AUTHORIZED' if is_auth else 'UNAUTHORIZED'} #{marker_id}"
        pts = marker_corners.reshape(-1, 2).astype(int)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=3)
        top_left = tuple(pts[0])
        cv2.putText(
          frame, label,
          (top_left[0], max(top_left[1] - 8, 16)),
          cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA,
        )
        (authorized if is_auth else unauthorized).append(int(marker_id))

    self._publish_annotated(frame, msg.header)
    self._publish_status(authorized, unauthorized)

  def _publish_annotated(self, frame_bgr: np.ndarray, header) -> None:
    # Compressed (for downstream tools / bandwidth-sensitive consumers).
    ok, jpeg = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    if ok:
      out = CompressedImage()
      out.header = header
      out.format = "jpeg"
      out.data = jpeg.tobytes()
      self._image_pub.publish(out)

    # Raw (for RViz built-in Image display).
    raw = Image()
    raw.header = header
    raw.height, raw.width = frame_bgr.shape[:2]
    raw.encoding = "bgr8"
    raw.is_bigendian = 0
    raw.step = frame_bgr.shape[1] * 3
    raw.data = frame_bgr.tobytes()
    self._raw_pub.publish(raw)

  def _publish_status(self, authorized: list[int], unauthorized: list[int]) -> None:
    msg = String()
    msg.data = (
      f"authorized: {sorted(set(authorized))}; "
      f"unauthorized: {sorted(set(unauthorized))}"
    )
    self._status_pub.publish(msg)


def main():
  rclpy.init()
  node = SecurityIdCheckNode()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  sys.exit(main())
