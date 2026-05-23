#!/usr/bin/env python3.10
"""Bridge ROS 2 /cmd_vel -> UDP for play_ros2.py.

Run from a ROS-sourced shell with system Python 3.10:
    source /opt/ros/humble/setup.bash
    python3.10 scripts/ros_cmd_vel_bridge.py

The conda env (Python 3.11) running play_ros2.py cannot import rclpy because ROS 2 Humble
ships rclpy only for Python 3.10. This script subscribes to /cmd_vel and forwards each
twist as a 12-byte UDP packet (vx, vy, wz as little-endian float32) to 127.0.0.1:9871.
"""

import socket
import struct

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist


UDP_HOST = "127.0.0.1"
UDP_PORT = 9871
PACKET_FMT = "<fff"


class CmdVelToUdp(Node):
  def __init__(self):
    super().__init__("cmd_vel_to_udp_bridge")
    self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    self._addr = (UDP_HOST, UDP_PORT)
    self.create_subscription(Twist, "/cmd_vel", self._on_cmdvel, 10)
    self.get_logger().info(
      f"cmd_vel -> UDP bridge up; forwarding /cmd_vel to {UDP_HOST}:{UDP_PORT}"
    )

  def _on_cmdvel(self, msg: Twist) -> None:
    pkt = struct.pack(PACKET_FMT, float(msg.linear.x), float(msg.linear.y), float(msg.angular.z))
    self._sock.sendto(pkt, self._addr)


def main():
  rclpy.init()
  node = CmdVelToUdp()
  try:
    rclpy.spin(node)
  except KeyboardInterrupt:
    pass
  finally:
    node.destroy_node()
    rclpy.shutdown()


if __name__ == "__main__":
  main()
