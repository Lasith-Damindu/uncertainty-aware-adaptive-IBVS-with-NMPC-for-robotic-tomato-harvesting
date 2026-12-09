# One YOLO detection from potato_arm_perception/potato_detector_node.py,
# carried through pixel space AND (once table_calib.json exists) table space.
#
# Class indices match Potato-Detection-11/data.yaml (5 classes). Narrow
# GRASP_CLASSES in config/arm.yaml to grab only class 3 ("Sound") the way
# REAL_GRASP_RUNBOOK.md recommends.

std_msgs/Header header

int32 class_id
string class_name
float32 confidence

# Pixel-space bounding box, in the frame the detector actually ran on.
float32 u_min
float32 v_min
float32 u_max
float32 v_max
float32 u_center
float32 v_center

# True when the detector could place this potato in the arm (base_link)
# frame. With ~locate_mode=depth (stereo driver) table_z_m is the MEASURED
# height of the potato's top surface, deprojected through the left-eye
# intrinsics and TF. With ~locate_mode=homography (legacy/UVC) x/y come
# from table_calib.json and table_z_m is just the configured ~surface_z
# (flat-table assumption). See potato_detector_node.py's header.
bool table_frame_valid
float32 table_x_m
float32 table_y_m
float32 table_z_m

# Long/short axis of the potato, metres, table frame. Used to check the
# potato fits GRIPPER_MAX_OPEN before a grasp is attempted -- see
# REAL_GRASP_RUNBOOK.md "SKIP short axis ... > gripper".
float32 long_axis_m
float32 short_axis_m

# Direction of the LONG axis, degrees, mod 180. In the table (arm) frame,
# measured about +x, whenever table_frame_valid -- otherwise in image
# coordinates. The gripper must close ACROSS this, i.e. along
# axis_angle_deg + 90.
float32 axis_angle_deg

# False when axis_angle_deg is only the box's aspect ratio (0 or 90, the
# axis-aligned approximation) rather than a fit to the potato's actual
# outline. The detector's ~orient_mode selects which; "contour" tries to
# measure and silently falls back, so this flag is the only way to tell
# them apart. grasp_orchestrator_node refuses to orient the wrist from an
# unmeasured angle -- a confident guess at 90 degrees off is worse for a
# gripper than no rotation at all.
bool axis_angle_measured
