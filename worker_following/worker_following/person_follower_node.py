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
        self.bbox = None
        
        self.person_visible = False
        self.person_direction = None
        self.lost_counter = 0

        self.declare_parameter('linear_speed_max', 0.2)
        self.declare_parameter('kp_linear', 0.1)
        self.declare_parameter('angular_speed_max', 0.2)
        self.declare_parameter('safety_dist', 0.6)
        self.declare_parameter('max_dist', 2.0)
        self.declare_parameter('max_lost_counter', 30)
        self.declare_parameter('max_search_steps', 60)
        self.declare_parameter('lost_angular_speed', 0.1)
        
        self.linear_speed_max = self.get_parameter('linear_speed_max').get_parameter_value().double_value
        self.kp_linear = self.get_parameter('kp_linear').get_parameter_value().double_value
        self.angular_speed_max = self.get_parameter('angular_speed_max').get_parameter_value().double_value
        self.safety_dist = self.get_parameter('safety_dist').get_parameter_value().double_value
        self.max_dist = self.get_parameter('max_dist').get_parameter_value().double_value
        self.max_lost_counter = self.get_parameter('max_lost_counter').get_parameter_value().integer_value
        self.max_search_steps = self.get_parameter('max_search_steps').get_parameter_value().integer_value
        self.lost_angular_speed = self.get_parameter('lost_angular_speed').get_parameter_value().double_value

        self.search_timer = None
        self.search_step_count = 0
    
    def camera_info_callback(self, msg) :
        self.frame_height = msg.height  
        self.frame_width = msg.width
    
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
        
        if distance > self.max_dist :
            linear_speed = self.linear_speed_max
        elif distance > self.safety_dist :
            linear_speed = self.linear_speed_max * (distance / self.max_dist)         
        else :
            linear_speed = 0.0
        
        speed.linear.x = linear_speed
        
        frame_center_x = self.frame_width / 2
        x_offset = center_x - frame_center_x
        
        angle_to_target = math.atan2(x_offset, distance)

        w = self.k_angular * angle_to_target
        w = max(-self.angular_speed_max, min(w, self.angular_speed_max))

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