"""Launch the whole voice-driven cell as ROS 2 nodes.

  source /opt/ros/jazzy/setup.bash
  ros2 launch /mnt/c/Users/SEC/Desktop/vla/ros/vla_cell.launch.py                 # mic + viewer
  ros2 launch /mnt/c/Users/SEC/Desktop/vla/ros/vla_cell.launch.py voice:=false view:=false
     then: ros2 topic pub --once /operator/utterance std_msgs/msg/String "{data: 'put the red block in the tray'}"

The nodes are plain Python scripts run with the project venv, so no colcon/ament build is needed.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.environ.get("VLA_PY", "/root/vla-venv/bin/python")


def node(script, *args, condition=None):
    return ExecuteProcess(cmd=[PY, os.path.join(HERE, script), *args], output="screen",
                          additional_env={"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"},
                          condition=condition)


def generate_launch_description():
    view = LaunchConfiguration("view")
    voice = LaunchConfiguration("voice")
    return LaunchDescription([
        DeclareLaunchArgument("view", default_value="true", description="open the MuJoCo viewer"),
        DeclareLaunchArgument("voice", default_value="true", description="microphone + speech output"),
        DeclareLaunchArgument("seed", default_value="7"),
        DeclareLaunchArgument("level", default_value="0.75"),
        node("perception_node.py"),
        node("planner_node.py"),
        node("cell_node.py", "--seed", LaunchConfiguration("seed"), "--level", LaunchConfiguration("level"),
             "--view", condition=IfCondition(view)),
        node("cell_node.py", "--seed", LaunchConfiguration("seed"), "--level", LaunchConfiguration("level"),
             condition=UnlessCondition(view)),
        node("voice_node.py", condition=IfCondition(voice)),
        node("voice_node.py", "--mute", "--text", condition=UnlessCondition(voice)),
    ])
