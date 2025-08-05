# TrackingResult.msg
std_msgs/Header header            # Message header, usually including timestamp and frame_id
TrackingInfo[] tracks     # Array of tracking information for multiple objects
BoundingBox bbox
float32 distance
float32 center_x
float32 center_y
float32 center_z