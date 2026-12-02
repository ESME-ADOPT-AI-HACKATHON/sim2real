import os
from dataclasses import dataclass
from typing import List
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


@dataclass(frozen=True)
class DisplayConfig:
    package_name: str = "g1_d_description"
    urdf_rel_path: str = "urdf/g1_d_with_dex1_1.urdf"


def _build_robot_description(cfg: DisplayConfig) -> str:
    pkg_share: str = get_package_share_directory(cfg.package_name)
    urdf_file: str = os.path.join(pkg_share, cfg.urdf_rel_path)
    with open(urdf_file, "r", encoding="utf-8") as handle:
        return handle.read()


def generate_launch_description() -> LaunchDescription:
    cfg: DisplayConfig = DisplayConfig()
    robot_desc: str = _build_robot_description(cfg)
    nodes: List[Node] = [
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            name="g1_d_state_publisher",
            output="screen",
            parameters=[{"robot_description": robot_desc}],
        ),
        Node(
            package="rviz2",
            executable="rviz2",
            name="g1_d_rviz2",
            output="screen",
        ),
    ]
    return LaunchDescription(nodes)
