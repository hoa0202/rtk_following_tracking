import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from tracking_msgs.msg import TrackingResult
from sensor_msgs.msg import CameraInfo
import time
import math

class PersonFollowerNode(Node) :
    def __init__(self) :
        super().__init__('person_follower_node')
        
        self.cmd_vel_publisher = self.create_publisher(Twist, '/cmd_vel', 10)
        self.tracking_subscription = self.create_subscription(TrackingResult, '/tracking/result_data', self.tracking_callback, 10)
        self.camera_info_subscription = self.create_subscription(CameraInfo, '/depth/camera_info', self.camera_info_callback, 10)
        
        self.frame_width = None
        self.frame_height = None
        self.fx = None
        self.fy = None
        self.cx = None
        self.cy = None
        self.bbox = None
        
        self.person_visible = False
        self.person_direction = None
        self.lost_counter = 0
        self.last_rotation_direction = 0

        self.declare_parameter('linear_speed_max', 0.2)
        self.declare_parameter('kp_linear', 0.1)
        self.declare_parameter('angular_speed_max', 0.2)
        self.declare_parameter('safety_dist', 0.6)
        self.declare_parameter('max_dist', 2.0)
        self.declare_parameter('max_lost_counter', 30)
        self.declare_parameter('max_search_steps', 60)
        self.declare_parameter('lost_angular_speed', 0.1)
        self.declare_parameter('hfov_deg', 0)
        self.declare_parameter('deadband_deg_far', 0.5)
        self.declare_parameter('deadband_deg_close', 3.0)
        self.declare_parameter('fullscale_deg', 12)

        self.declare_parameter('reverse_enable', True)
        self.declare_parameter('reverse_linear', 0.1)
        self.declare_parameter('reverse_margin', 0.10)
        
        self.linear_speed_max = self.get_parameter('linear_speed_max').get_parameter_value().double_value
        self.kp_linear = self.get_parameter('kp_linear').get_parameter_value().double_value
        self.angular_speed_max = self.get_parameter('angular_speed_max').get_parameter_value().double_value
        self.safety_dist = self.get_parameter('safety_dist').get_parameter_value().double_value
        self.max_dist = self.get_parameter('max_dist').get_parameter_value().double_value
        self.max_lost_counter = self.get_parameter('max_lost_counter').get_parameter_value().integer_value
        self.max_search_steps = self.get_parameter('max_search_steps').get_parameter_value().integer_value
        self.lost_angular_speed = self.get_parameter('lost_angular_speed').get_parameter_value().double_value
        self.hfov_deg = self.get_parameter('hfov_deg').get_parameter_value().integer_value
        self.deadband_deg_far = self.get_parameter('deadband_deg_far').get_parameter_value().double_value
        self.deadband_deg_close = self.get_parameter('deadband_deg_close').get_parameter_value().double_value
        self.fullscale_deg = self.get_parameter('fullscale_deg').get_parameter_value().integer_value

        self.reverse_enable = self.get_parameter('reverse_enable').get_parameter_value().bool_value
        self.reverse_linear = self.get_parameter('reverse_linear').get_parameter_value().double_value
        self.reverse_margin = self.get_parameter('reverse_margin').get_parameter_value().double_value


        self.search_timer = None
        self.search_step_count = 0

    def get_camera_intrinsics(self, camera_info_msg) :
        fx = camera_info_msg.k[0]
        fy = camera_info_msg.k[4]
        cx = camera_info_msg.k[2]
        cy = camera_info_msg.k[5]
        return fx, fy, cx, cy
    
    def camera_info_callback(self, msg) :
        self.frame_height = msg.height  
        self.frame_width = msg.width
        self.fx, self.fy, self.cx, self.cy = self.get_camera_intrinsics(msg)
    
    def tracking_callback(self, msg) :
        if self.frame_width is None or self.frame_height is None:
            self.get_logger().warn("Camera info not yet received. Skipping tracking callback.")
            return
        if msg.bbox.x_min != 0.0 and msg.bbox.x_max != 0.0 :
            self.person_visible = True
            self.lost_counter = 0
            
            center_x = (msg.bbox.x_min + msg.bbox.x_max) / 2
            
            if center_x > self.frame_width /2 :
                self.last_rotation_direction = -1
            else :
                self.last_rotation_direction = 1
            self.follow_person(msg.distance, center_x)
        else :
            self.person_visible = False
            self.lost_counter += 1
            if self.lost_counter >= self.max_lost_counter :
                self.initiate_search()
    
    def follow_person(self, distance, center_x) :
        speed = Twist()

        linear_speed = 0.0
        if distance is None or not math.isfinite(distance):
            linear_speed = 0.0
        
        else:
            if self.reverse_enable and distance < (self.safety_dist - self.reverse_margin):
                frac = (self.safety_dist - distance) / max(self.reverse_margin, 1e-6)
                frac = max(0.0, min(1.0, frac))
                linear_speed = - self.reverse_linear * frac

            elif distance > self.max_dist:
                linear_speed = self.linear_speed_max

            elif distance > self.safety_dist:
                linear_speed = self.linear_speed_max * (distance / self.max_dist)

            else:
                linear_speed = 0.0

        linear_speed = max(-self.reverse_linear, min(self.linear_speed_max, linear_speed))
        speed.linear.x = linear_speed

        frame_center_x = self.frame_width / 2
        x_offset = frame_center_x - center_x 

        if getattr(self, 'fx', None) :
            angle_to_target = math.atan(x_offset / self.fx) 
        elif getattr(self, 'hfov_deg', 0) :
            angle_to_target = (x_offset / self.frame_width) * math.radians(self.hfov_deg)
        else :
            angle_to_target = (x_offset / self.frame_width) * 0.8

        alpha = 1.0 - max(0.0, min(1.0, linear_speed / self.linear_speed_max))
        
        deadband_start_rad = math.radians(
            self.deadband_deg_far + (self.deadband_deg_close - self.deadband_deg_far) * alpha
        )
        
        if abs(angle_to_target) <= deadband_start_rad:
            w = 0.0
        else :
            fullscale_rad = math.radians(self.fullscale_deg)
            span = max(1e-6, fullscale_rad - deadband_start_rad)
            scale = (abs(angle_to_target) - deadband_start_rad) / span
            scale = max(0.0, min(1.0, scale))
            w = math.copysign(self.angular_speed_max * scale, angle_to_target)

        speed.angular.z = w
        
        self.cmd_vel_publisher.publish(speed)
    
    def initiate_search(self):
        if hasattr(self, "search_timer") and self.search_timer is not None:
            return
        
        self.search_timer = self.create_timer(0.1, self.search_step)
        self.get_logger().info("Search initiated.")
    
    def search_step(self):
        if self.person_visible:
            self.get_logger().info("Person detected during search. Stopping search.")
            if hasattr(self, "search_timer") and self.search_timer is not None:
                self.destroy_timer(self.search_timer)
                self.search_timer = None 
            return
        
        if self.search_step_count >= self.max_search_steps :
            self.get_logger().info("Max search steps reached. Stopping robot.")
            if hasattr(self, "search_timer") and self.search_timer is not None :
                self.destroy_timer(self.search_timer)
                self.search_timer = None
            self.stop_robot()
            return
        
        search_speed = Twist()
        search_speed.linear.x = 0.0
        angular_speed = max(-self.angular_speed_max, min(self.lost_angular_speed, self.angular_speed_max))
        search_speed.angular.z = self.last_rotation_direction * angular_speed
        self.cmd_vel_publisher.publish(search_speed)
        self.search_step_count += 1
        time.sleep(0.1)
    
    def stop_robot(self) :
        stop_speed = Twist()
        self.cmd_vel_publisher.publish(stop_speed)

def main() :
    rclpy.init()
    node = PersonFollowerNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__' :
    main()