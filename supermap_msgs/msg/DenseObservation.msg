# One authoritative cloud and a bounded set of matched camera annotations.
# The explicit cloud pose and each camera pose share the declared world frame.
sensor_msgs/PointCloud2 cloud
string world_frame
geometry_msgs/Transform world_from_cloud
CameraAnnotations[] cameras
float32[] camera_weights
# Optional: continuous odometry frame, and the correction used to express
# the explicit cloud and camera poses in world_frame. Empty = no provenance.
string odometry_frame
geometry_msgs/Transform world_from_odometry
# Optional authoritative scan-end registration quality. When available,
# the cloud and camera poses must belong to this same odometry session.
# A negative motion bound means acquisition timing was unavailable.
bool has_scan_quality
uint32 odometry_session
bool registration_consistent
float64 sensor_motion_bound -1.0
