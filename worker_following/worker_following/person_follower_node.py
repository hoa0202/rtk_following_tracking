import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from tracking_msgs.msg import TrackingResult
from sensor_msgs.msg import CameraInfo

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
        self.max_lost_counter = 1
        
        self.linear_speed_max = 1.0
        self.kp_linear = 0.0002
        self.angular_speed_max = 1.0
        self.safety_dist = 1.5
        
        self.search_timer = None
        self.search_step_count = 0
        self.max_search_steps = 1000
        self.last_rotation_direction = 0
    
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
        # print(distance)
        if distance > self.safety_dist :
            linear_speed = min(self.kp_linear * distance, self.linear_speed_max) * 100 * 1.8
            speed.linear.x = linear_speed
            print("go straight")
            print(linear_speed)
        else :
            speed.linear.x = 0.0
            print("stop linear")
        
        frame_center_x = self.frame_width/2
        speed.angular.z = (-1) * (self.angular_speed_max) * ((center_x - frame_center_x) / frame_center_x) * 0.1 * 1.8
        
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
        search_speed.angular.z = self.last_rotation_direction * self.angular_speed_max * 0.5 * 0
        self.cmd_vel_publisher.publish(search_speed)
        self.search_step_count += 1
    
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