"""Launch live detection and one-shot planning from a camera or SVO."""
from datetime import datetime
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def start(context):
    share = Path(get_package_share_directory('sucker_planning'))
    root = Path(__file__).resolve().parents[4]
    svo = LaunchConfiguration('svo').perform(context)
    model = LaunchConfiguration('model').perform(context)
    output = root / 'outputs' / (Path(svo).stem + '_live' if svo else datetime.now().strftime('live_%Y%m%d_%H%M%S'))
    robot = xacro.process_file(str(share / 'urdf/gantry.urdf.xacro')).toxml()
    semantic = (share / 'config/gantry.srdf').read_text()
    # Replay or capture with tracking, depth, and mapping enabled.
    overrides = 'depth.depth_mode:=NEURAL_PLUS;pos_tracking.pos_tracking_enabled:=true;pos_tracking.imu_fusion:=true;depth.publish_point_cloud:=true;depth.point_cloud_res:=REDUCED;mapping.mapping_enabled:=true;mapping.resolution:=0.01;mapping.max_mapping_range:=2.0'
    if svo:
        overrides += ';svo.use_svo_timestamps:=true;svo.svo_realtime:=false;svo.svo_loop:=false'
    zed_launch = Path(get_package_share_directory('zed_wrapper')) / 'launch/zed_camera.launch.py'
    zed = IncludeLaunchDescription(PythonLaunchDescriptionSource(str(zed_launch)), launch_arguments={
        'camera_model': 'zedxm', 'svo_path': svo or 'live',
        'publish_tf': 'true', 'publish_map_tf': 'true', 'publish_svo_clock': 'true' if svo else 'false',
        'param_overrides': overrides}.items())
    return [
        Node(package='robot_state_publisher', executable='robot_state_publisher', parameters=[{'robot_description': robot, 'use_sim_time': bool(svo)}]),
        Node(package='joint_state_publisher', executable='joint_state_publisher', parameters=[{'robot_description': robot, 'use_sim_time': bool(svo)}]),
        Node(package='sucker_planning', executable='plan_to_sucker.py', parameters=[{'live': True, 'output': str(output)}], output='screen'),
        ExecuteProcess(cmd=[str(Path.home() / 'miniconda3/envs/ros/bin/python'), str(root / 'perception/detect_live.py'), model, str(output), svo], output='screen'),
        Node(package='rviz2', executable='rviz2', arguments=['-d', str(share / 'config/planning.rviz')],
             parameters=[{'robot_description': robot, 'robot_description_semantic': semantic, 'use_sim_time': False}], output='screen'),
        TimerAction(period=5.0, actions=[zed]),
    ]


def generate_launch_description():
    root = Path(__file__).resolve().parents[4]
    return LaunchDescription([
        DeclareLaunchArgument('svo', default_value=''),
        DeclareLaunchArgument('model', default_value=str(root / 'perception_model/onnx/M2G_FULL_yolo11m_heatmap_paf_bbox_batch2_seed71_best_b1_640_fp32_opset17.onnx')),
        OpaqueFunction(function=start),
    ])
