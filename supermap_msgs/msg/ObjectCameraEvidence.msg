# One calibrated camera exposure in an all-camera review-only acquisition.
# An unavailable capture-time platform silhouette is not evidence of an empty detector result.
CameraAnnotations camera
sensor_msgs/CompressedImage image
float32 camera_weight
bool mask_available
bool appearance_allowed
bool detections_evaluated
int64[] camera_track_ids
uint32[] platform_mask_runs
