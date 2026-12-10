import os
from glob import glob

from setuptools import find_packages, setup

package_name = "aeronav_ros2"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools", "numpy"],
    zip_safe=True,
    maintainer="AeroNav Maintainer",
    maintainer_email="dev@ehrdev.my.id",
    description=(
        "ROS 2 Humble nodes for AeroNav A* planning, VIO EKF localisation, "
        "and PX4 offboard control."
    ),
    license="MIT",
    entry_points={
        "console_scripts": [
            "a_star_planner_node = aeronav_ros2.a_star_planner_node:main",
            "px4_offboard_bridge = aeronav_ros2.px4_offboard_bridge:main",
            "vio_ekf_node = aeronav_ros2.vio_ekf_node:main",
        ],
    },
)
