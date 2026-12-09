# Complete revision of a SLAM correction field in one fixed map frame.
# Entries are per odometry session; never interpolate across a restart.
std_msgs/Header header
string odometry_frame
uint64 revision
uint32[] sessions
builtin_interfaces/Time[] session_starts
KeyframeCorrection[] keyframes
