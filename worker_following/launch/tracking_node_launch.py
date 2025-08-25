from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'img_topic',
            default_value='/zed/zed_node/rgb/image_rect_color', 
            # default_value='/camera/color/image_raw',
            description='image topic name'
        ),
        DeclareLaunchArgument(
            'depth_img_topic',
            default_value='/zed/zed_node/depth/depth_registered',
            # default_value='/camera/depth/image_raw',
            description='depth image topic name'
        ),
        DeclareLaunchArgument(
            'camera_info_topic',
            default_value='/zed/zed_node/rgb/camera_info', 
            # default_value='/camera/depth/camera_info',
            description='camera info topic name'
        ),
        Node(
            package='worker_following',
            executable='tracking_node',
            name='tracking_node',
            output='screen',
            parameters=[
                {'detect_model': 'yolov8m.pt'},
                {'reid_model': 'osnet_x1_0'},
                {'device': 'cuda:0'},
                {'conf_threshold': 0.5},
                {'iou_threshold': 0.7},
                {'similarity_threshold': 0.8},
                {'sim_reacquire_delta': 0.1},
            ],
            remappings=[
                ('/image_raw', LaunchConfiguration('img_topic')),
                ('/depth/image_raw', LaunchConfiguration('depth_img_topic')),
                ('/depth/camera_info', LaunchConfiguration('camera_info_topic'))
            ]
        ), 
        
        Node(
            package='worker_following',
            executable='person_follower_node',
            name='person_follower_node',
            output='screen',
            parameters=[
                {'linear_speed_max': 0.2},
                {'kp_linear': 0.1},
                {'angular_speed_max': 0.5},
                {'reverse_enable' : True},
                {'reverse_linear' : 0.05},
                {'reverse_margin': 0.15},
                {'safety_dist': 1.2},
                {'max_dist' : 2.0},
                {'max_lost_counter': 30},
                {'max_search_steps': 60},
                {'lost_angular_speed': 0.1},
                {'hfov_deg': 110},
                {'deadband_deg_far' : 0.5},
                {'deadband_deg_close' : 3.0},
                {'fullscale_deg' : 12}
            ],
            remappings=[
                ('/tracking/result_data', '/tracking/result_data'),
                ('/cmd_vel', '/cmd_vel'),
                ('/depth/camera_info', LaunchConfiguration('camera_info_topic'))
            ]
        )
    ])
