# An independently captured camera image and one matched LiDAR scan.
# Explicit poses share world_frame; the camera pose is at image capture time.
sensor_msgs/PointCloud2 cloud
string world_frame
geometry_msgs/Transform world_from_cloud
CameraAnnotations camera
sensor_msgs/CompressedImage image
float32 camera_weight
bool appearance_allowed
bool detections_evaluated
# Optional source-camera track IDs, aligned with camera.detections (-1 = none).
# IDs are local to the camera and unique within its running source epoch.
int64[] camera_track_ids
# Rectified robot silhouette, encoded as (start, length) foreground runs.
uint32[] platform_mask_runs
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
