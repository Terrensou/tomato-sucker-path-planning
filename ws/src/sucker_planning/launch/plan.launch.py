"""Launch SVO replay, mapping, planning and RViz for a saved recording."""
from pathlib import Path
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    # Load the gantry descriptions and locate the ZED replay launch file.
    share = Path(get_package_share_directory('sucker_planning'))
    root = Path(__file__).resolve().parents[4]
    robot = xacro.process_file(str(share / 'urdf/gantry.urdf.xacro')).toxml()
    semantic = (share / 'config/gantry.srdf').read_text()
    zed_launch = Path(get_package_share_directory('zed_wrapper')) / 'launch/zed_camera.launch.py'
    svo = LaunchConfiguration('svo')
    # Replay once with depth, tracking, point clouds, and mapping enabled.
    replay = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(zed_launch)), launch_arguments={
        'camera_model': 'zedxm', 'svo_path': svo,
        'publish_tf': 'true', 'publish_map_tf': 'true', 'publish_svo_clock': 'true',
        'param_overrides': 'depth.depth_mode:=NEURAL_PLUS;pos_tracking.pos_tracking_enabled:=true;pos_tracking.imu_fusion:=true;depth.publish_point_cloud:=true;svo.use_svo_timestamps:=true;svo.svo_realtime:=false;svo.svo_loop:=false;depth.point_cloud_res:=REDUCED;mapping.mapping_enabled:=true;mapping.resolution:=0.01;mapping.max_mapping_range:=2.0'
    }.items())
    # Start the planning and display nodes before replay begins.
    return LaunchDescription([
        DeclareLaunchArgument('svo', default_value=str(root / 'data/svo/2026-08-04T15_02_36P07.svo2')),
        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[{'robot_description': robot, 'use_sim_time': True}]),
        Node(package='joint_state_publisher', executable='joint_state_publisher', parameters=[{'robot_description': robot, 'use_sim_time': True}]),
        Node(package='sucker_planning', executable='plan_to_sucker.py', parameters=[{'svo': svo}], output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(share / 'config/planning.rviz')],
             parameters=[{'robot_description': robot, 'robot_description_semantic': semantic, 'use_sim_time': False}], output='screen'),
        TimerAction(period=5.0, actions=[replay]),
    ])
