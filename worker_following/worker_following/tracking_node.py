import rclpy
from rclpy.node import Node

import torch
import cv2
import torchreid
import numpy as np
from cv_bridge import CvBridge, CvBridgeError
from ultralytics import YOLO
from collections import deque
from PIL import Image as PILImage

from sensor_msgs.msg import Image, CameraInfo
from tracking_msgs.msg import BoundingBox, TrackingInfo, TrackingResult


class TrackingNode(Node) : 
    
    def __init__(self) :
        super().__init__('tracking_node')
        
        self.init_parameters()
        self.init_models()
        
        self.fx, self.fy, self.cx, self.cy = None, None, None, None
        
        self.bridge = CvBridge()
        self.img_subscription = self.create_subscription(Image, '/image_raw', self.image_callback, 10)
        self.img_publisher = self.create_publisher(Image, 'tracking/result_img', 10)
        self.tracking_publisher = self.create_publisher(TrackingResult, 'tracking/result_data', 10)
        self.depth_subscription = self.create_subscription(Image, '/depth/image_raw', self.depth_callback, 10)
        self.camera_info_sub = self.create_subscription(CameraInfo, '/depth/camera_info', self.camera_info_callback, 10)
        
        self.similarity_queue = deque(maxlen=5)
        self.init_reset()
        self.initialization_complete = False
        
        self.first_detection = True
        self.target_bbox = None
        self.target_features = None
        self.init_target_feature = None
        self.previous_boxes = deque(maxlen=10)
        self.lose = False
        self.depth_frame =None
    
    def init_parameters(self) :
        self.declare_parameter('detect_model', 'yolov8m.pt')
        self.declare_parameter('reid_model', 'osnet_x1_0')
        self.declare_parameter('device', 'cuda:0')
        self.declare_parameter('conf_threshold', 0.8)
        self.declare_parameter('iou_threshold', 0.7)
        self.declare_parameter('similarity_threshold', 0.8)

        self.declare_parameter('sim_reacquire_delta', 0.1)
        
        self.detect_model = self.get_parameter('detect_model').get_parameter_value().string_value
        self.reid_model = self.get_parameter('reid_model').get_parameter_value().string_value
        self.device = self.get_parameter('device').get_parameter_value().string_value
        self.conf_threshold = self.get_parameter('conf_threshold').get_parameter_value().double_value
        self.iou_threshold = self.get_parameter('iou_threshold').get_parameter_value().double_value
        self.similarity_threshold = self.get_parameter('similarity_threshold').get_parameter_value().double_value
    
        self.sim_reacquire_delta = self.get_parameter('sim_reacquire_delta').get_parameter_value().double_value

    def init_models(self) :
        self.model = YOLO(self.detect_model)
        
        self.reid = torchreid.models.build_model(self.reid_model, num_classes=1000, pretrained=True)
        self.reid.eval()
        self.reid.to(self.device)
        
        self.transform = torchreid.data.transforms.build_transforms(
            height = 256,
            width = 128,
            norm_mean = [0.485, 0.456, 0.406],
            norm_std = [0.229, 0.224, 0.225]
        )[1]
    
    def init_reset(self) :
        self.similarity_queue.clear()
        self.current_target_bbox = None
        self.best_candidate_bbox = None
        self.best_candidate_conf = 0.0
    
    def get_camera_intrinsics(self, camera_info_msg) :
        fx = camera_info_msg.k[0]
        fy = camera_info_msg.k[4]
        cx = camera_info_msg.k[2]
        cy = camera_info_msg.k[5]
        return fx, fy, cx, cy
    
    def camera_info_callback(self, msg) :
        self.fx, self.fy, self.cx, self.cy = self.get_camera_intrinsics(msg)
    
    def image_callback(self, msg) :
        frame = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
        
        results = self.model.predict(
            source = frame,
            conf = self.conf_threshold,
            iou = self.iou_threshold,
            device = self.device,
            verbose = False
        )
        
        if not self.initialization_complete :
            self.select_initial_target(results, frame)
        else :
            self.track_target(results, frame)
        
        self.publish_tracking_result(frame)
    
    def depth_callback(self, msg) :
        try :
            self.depth_frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough')
        except CvBridgeError as e :
            self.get_logger().error(f'Depth callback error: {e}')
    
    def select_initial_target(self, results, frame) :
        max_area = 0
        largest_bbox = None
        
        for result in results :
            for det in result.boxes :
                xmin, ymin, xmax, ymax = map(int, det.xyxy[0])
                cls = det.cls[0]
                conf = float(det.conf[0])
                
                if cls == 0 :
                    area = (xmax-xmin) * (ymax-ymin)
                    if area > max_area :
                        max_area = area
                        largest_bbox = (xmin, ymin, xmax, ymax)
                
                if conf > self.best_candidate_conf :
                    self.best_candidate_conf = conf
                    self.best_candidate_bbox = (xmin, ymin, xmax, ymax)
        
        if largest_bbox is not None :
            if self.current_target_bbox is None :
                self.current_target_bbox = largest_bbox
                self.target_features = self.extract_features(frame, largest_bbox[0], largest_bbox[1],
                                                             largest_bbox[2], largest_bbox[3])
                self.get_logger().info('Initial candidate target set')
                return
            current_features = self.extract_features(frame, largest_bbox[0], largest_bbox[1],
                                                        largest_bbox[2], largest_bbox[3])
            similarity = self.calculate_similarity(self.target_features, current_features)
            
            if similarity < self.similarity_threshold :
                self.get_logger().info('Similarity below threshold. Reinitializing target.')
                self.init_reset()
                return
            
            self.similarity_queue.append(similarity)
        
            if len(self.similarity_queue) == self.similarity_queue.maxlen :
                self.target_bbox = self.best_candidate_bbox
                self.target_features = self.extract_features(frame, self.target_bbox[0], self.target_bbox[1],
                                                             self.target_bbox[2], self.target_bbox[3])
                self.init_target_feature = self.target_features
                self.initialization_complete = True
                self.first_detection = False
                self.get_logger().info(f"Initial target selected: {self.target_bbox}")
                
                frame[:] = (0,255,0)
                self.init_reset()
        else :
            self.init_reset()
    
    def track_target(self, results, frame):
        max_similarity = 0.0
        largest_box = None
        largest_area = 0
        candidate_bboxes = []
        self.lose = False
        
        for result in results :
            for det in result.boxes:
                xmin, ymin, xmax, ymax = map(int, det.xyxy[0])
                cls = det.cls[0]
                
                if cls == 0 :
                    area = (xmax-xmin) * (ymax-ymin)
                    if area > largest_area :
                        largest_area = area
                        largest_box = (xmin, ymin, xmax, ymax)
                    candidate_bboxes.append((xmin, ymin, xmax, ymax))
        
        if largest_box is not None :
            xmin, ymin, xmax, ymax = largest_box
            current_features = self.extract_features(frame, xmin, ymin, xmax, ymax)
            similarity = self.calculate_similarity(self.target_features, current_features)
            
            if similarity >= self.similarity_threshold :
                self.target_bbox = largest_box
                self.target_features = current_features
                self.previous_boxes.append((self.target_bbox, self.target_features))
            
            else :
                best_alter_box = None
                best_alter_features = None
                
                for bbox in candidate_bboxes :
                    xmin, ymin, xmax, ymax = bbox
                    alter_features = self.extract_features(frame, xmin, ymin, xmax, ymax)
                    alter_similarity = self.calculate_similarity(self.target_features, alter_features)
                    
                    if alter_similarity > max_similarity :
                        max_similarity = alter_similarity
                        best_alter_box = bbox
                        best_alter_features = alter_features
                
                if best_alter_box is not None and max_similarity >= self.similarity_threshold :
                    self.target_bbox = best_alter_box
                    self.target_features = best_alter_features
                    self.previous_boxes.append((self.target_bbox, self.target_features))
                
                else :
                    if self.init_target_feature is not None and candidate_bboxes:
                        best_init_sim = -1.0
                        best_init_box = None
                        best_init_feat = None
                        for bbox in candidate_bboxes:
                            ix1, iy1, ix2, iy2 = bbox
                            feat = self.extract_features(frame, ix1, iy1, ix2, iy2)
                            s_init = self.calculate_similarity(self.init_target_feature, feat)
                            if s_init > best_init_sim:
                                best_init_sim = s_init
                                best_init_box = bbox
                                best_init_feat = feat

                        if best_init_box is not None and best_init_sim >= (self.similarity_threshold - self.sim_reacquire_delta):
                            self.target_bbox = best_init_box
                            self.target_features = best_init_feat
                            self.previous_boxes.append((self.target_bbox, self.target_features))
                            return
                    
                    self.target_bbox = best_alter_box
                    self.target_features = best_alter_features
                    if self.previous_boxes :
                        for _, prev_features in reversed(self.previous_boxes) :
                            prev_similarity = self.calculate_similarity(current_features, prev_features)
                            if prev_similarity >= self.similarity_threshold :
                                self.target_bbox = largest_box
                                self.target_features = current_features
                                self.previous_boxes.append((self.target_bbox, self.target_features))
                                return
                            prev_alter_similarity = self.calculate_similarity(self.target_features, prev_features)
                            if prev_alter_similarity >= self.similarity_threshold :
                                self.previous_boxes.append((self.target_bbox, self.target_features))
                                return
                    self.target_bbox = None
                    self.target_features = None
                    self.lose = True
    
    def extract_features(self, frame, xmin, ymin, xmax, ymax) :
        obj_img = frame[ymin:ymax, xmin:xmax]
        obj_img = cv2.resize(obj_img, (128,256))
        obj_img = PILImage.fromarray(obj_img)
        obj_img = self.transform(obj_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad() :
            return self.reid(obj_img).cpu().numpy()
    
    def calculate_similarity(self, features1, features2) :
        if features1 is None or features2 is None:
            return 0.0 
        return np.dot(features1, features2.T) / (
            np.linalg.norm(features1) * np.linalg.norm(features2)
        )
    
    def calculate_3d_coordinates(self, center_x, center_y, depth, fx, fy, cx, cy) :
        if depth is None or depth <= 0 :
            return None
        
        x = (center_x - cx) * depth / fx
        y = (center_y - cy) * depth / fy
        z = depth
        return x, y, z
    
    def get_depth_3d_coordinates(self, bbox) :
        if self.depth_frame is None :
            self.get_logger().warn('Depth frame is not available.')
            return None
        
        xmin, ymin, xmax, ymax = bbox
        center_x = (xmin+xmax) //2
        center_y = (ymin+ymax) //2
        
        depth_region = self.depth_frame[ymin:ymax, xmin:xmax]
        
        valid_depths = depth_region[depth_region > 0]
        
        if valid_depths.size == 0 :
            self.get_logger().warn('No valid depth values in the region.')
            return None
        
        # depth = valid_depths.min()
        depth = np.percentile(valid_depths, 10)
        
        if self.fx is None or self.fy is None or self.cx is None or self.cy is None :
            self.get_logger().error('Camera intrinsics are not available')
            return depth, None, None, None
        
        z_3d =self.depth_frame[center_y, center_x]
        x_3d = (center_x - self.cx) * z_3d / self.fx
        y_3d = (center_y - self.cy) * z_3d / self.fy

        return depth, x_3d, y_3d, z_3d
        
    def publish_tracking_result(self, frame) :
        if self.target_bbox and not self.lose :
            x1, y1, x2, y2 = self.target_bbox
            min_depth, x_3d, y_3d, z_3d = self.get_depth_3d_coordinates(self.target_bbox)
            
            cv2.rectangle(frame, (x1,y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(frame, 'Tracking Target', (x1, y1+10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            if min_depth is not None :
                cv2.putText(frame, f'Distance: {min_depth:.2f} m', (x1, y1+30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                result_msg = TrackingResult()
                result_msg.bbox = BoundingBox(x_min=float(x1), y_min=float(y1), x_max=float(x2), y_max=float(y2))
                result_msg.distance = float(min_depth)
                result_msg.center_x = float(x_3d)
                result_msg.center_y = float(y_3d)
                result_msg.center_z = float(z_3d)
                self.tracking_publisher.publish(result_msg)
        else :
            # cv2.putText(frame, 'No Detect', (100, 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
            font = cv2.FONT_HERSHEY_SIMPLEX
            text = 'No Detect'

            textsize = cv2.getTextSize(text, font, 1, 2)[0]

            textX = (frame.shape[1] - textsize[0]) // 2
            textY = (frame.shape[0] + textsize[1]) // 2

            cv2.putText(frame, text, (textX, textY), font, 1, (0, 0, 255), 2)
            
            result_msg = TrackingResult()
            result_msg.bbox.x_min = 0.0
            result_msg.bbox.y_min = 0.0
            result_msg.bbox.x_max = 0.0
            result_msg.bbox.y_max = 0.0
            self.tracking_publisher.publish(result_msg)
        
        result_msg = self.bridge.cv2_to_imgmsg(frame, 'bgr8')
        self.img_publisher.publish(result_msg)


def main():
    rclpy.init(args=None)
    node = TrackingNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()