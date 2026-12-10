# Review-only evidence, NOT additional canonical ObjectObservation inputs.
# All nested camera exposures share this same measured LiDAR acquisition.
# Multiple cameras never count as independent LiDAR captures.
sensor_msgs/PointCloud2 cloud
string world_frame
geometry_msgs/Transform world_from_cloud
string odometry_frame
geometry_msgs/Transform world_from_odometry
bool has_scan_quality
uint32 odometry_session
bool registration_consistent
float64 sensor_motion_bound -1.0
# The single camera chosen by the unchanged canonical export scheduler.
string primary_camera_frame
ObjectCameraEvidence[] cameras
