<p align="center">
  <h1 align="center"> SuperMap: A  Living Spatial Memory for Embodied AI </h1>
  <h3 align="center">RSS 2026 </h3>
  <p align="center">
  </p>
  <p align="center"><strong>AirLab, Carnegie Mellon University</strong><br/>
  <p align="center">
    <a href="doc/paper.pdf"><img src="https://img.shields.io/badge/Paper-RSS%202026-b31b1b.svg" alt="Paper"></a>
    <a href="https://superodometry.com/supermap"><img src="https://img.shields.io/badge/Project-Page-blue.svg" alt="Project Page"></a>
    <a href="https://www.youtube.com/watch?v=TQjTTqEewNQ"><img src="https://img.shields.io/badge/Video-YouTube-red.svg" alt="Video"></a>
    <a href="https://discord.gg/Huf2GJx32y"><img src="https://img.shields.io/badge/Discord-Join%20Us-5865F2.svg?logo=discord&logoColor=white" alt="Discord"></a>
  </p>
</p>

<p align="center">
  <a href="https://www.youtube.com/watch?v=TQjTTqEewNQ">
    <img src="doc/teaser_cropped.gif" width="90%" alt="SuperMap teaser — click for the full video"/>
  </a>
</p>

## News

- 2026-09-02: Initial `semantic_mapping` ROS2 package published: instance-level spatio-temporal tracking (Sec. IV-B), 4D scene graph construction (Sec. IV-C), and VLN grounding (Sec. IV-D), with an offline demo and unit tests. See [Setup](#setup) below.
- 2026-07-15: Project website and teaser video are now live.
- 2026-07-15: Initial README and project overview published.

**SuperMap is a living spatial memory for embodied AI**. It perceives the world, remembers its evolution, and supports reasoning and action. It is a training-free spatio-temporal SLAM system that builds a persistent semantic world model. It fuses high-frequency geometric SLAM with asynchronous open-vocabulary perception, producing a 4D scene graph: a queryable map carrying spatial *and* temporal information for every object, enabling visual-language navigation and long-horizon reasoning on real robots.

## Highlights

- 👀 **Perceive** — Stable identities across occlusions and scene changes via 3D-aware instance association.
- 🧠 **Remember** — persistent object identities capture long-term scene evolution.                                           
- 💡 **Reason** — a queryable 4D scene graph supports spatial and tempora reasoning.                                         
- 🤖 **Act** — spatial memory naturally grounds VLN, VLA, and future embodied AI systems.  
- 🔌 **Model-agnostic** — works with Grounding DINO, YOLOE, boxer pre-baked detections; SAM2 mask refinement wraps any of them.
- ⚡ **Fully online** — real-time on robot hardware; runs **offline** on datasets or **live** via ROS2 from one codebase.
- 🏫 **Field-proven** — continuous 2-hour deployment across the CMU campus ([interactive demo](https://superodometry.com/supermap)).

## Requirements

- Ubuntu 22.04 / 24.04, NVIDIA GPU with ≥ 16 GB VRAM, Python ≥ 3.10
- ROS2 Jazzy workspace for live mode

## Repository layout

This fork ([jcfurey/SuperMap](https://github.com/jcfurey/SuperMap), upstream
[superxslam/SuperMap](https://github.com/superxslam/SuperMap)) holds three colcon packages:

| path | package | contents |
|---|---|---|
| `semantic_mapping/` | `semantic_mapping` (ament_python) | the library (`semantic_mapping/semantic_mapping/`), ROS 2 nodes, `launch/`, `config/`, `examples/`, `test/` |
| `supermap_msgs/` | `supermap_msgs` (ament_cmake) | `MaskDetection`, `CameraAnnotations`, `Region`, `RegionArray`; `SaveMap`, `LoadMap` services; `GroundInstruction` action |
| `supermap_kernels/` | `supermap_kernels` (ament_cmake, C++/pybind11) | optional C++ and CUDA kernels for geometry, tracking, correction and camera evidence (see [Compiled kernels](#compiled-kernels)) |

Offline commands below run from `semantic_mapping/`. Licensed MIT (see `LICENSE`).

## Setup

```bash
git clone https://github.com/jcfurey/SuperMap.git
cd SuperMap/semantic_mapping
conda create -n supermap python=3.11 && conda activate supermap

pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
conda install cuda -c nvidia/label/cuda-12.4.0
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))

pip install -r requirements.txt
pip install ../supermap_kernels   # optional compiled kernels; needs a C++17 compiler (see Compiled kernels)
```

## Dense semantic image review

`YOLO26SemanticReview` is a separate offline image-review adapter for a local
YOLO26 semantic checkpoint. It renders broad scene colors and an overlay at the
recorded image resolution. Its settings are in `config/yolo26_semantic_review.yaml`,
independent of YOLOE. Dense semantic regions are not instance detections; the
review adapter does not feed the object-association or mapping pipeline. It
requires a semantic-capable Ultralytics version and does not download checkpoints.

## Run (offline)

For full dense clouds with partial or absent camera coverage, use the separate
[dense-cloud pipeline](doc/dense-cloud-partial-camera.md). It supports accumulated
map snapshots and registered scans, preserves the complete incoming point cloud,
and adds visibility-tested camera labels. The cloud core loads no models; an explicit
YOLOE exception enables automatic image labels through a separate adapter.

```bash
cd semantic_mapping                          # the package directory
python examples/prepare_example_dataset.py   # generate a synthetic demo sequence (one-time)
python examples/example.py                   # run the mapping pipeline
python examples/evaluate.py                  # score it with the paper's metrics (Sec. V-D / V-E)
```

No public SuperMap dataset is bundled yet, so `prepare_example_dataset.py` synthesizes a small deterministic RGB-D + odometry + detections sequence (ray-cast against a scripted scene with objects appearing, disappearing, being moved, and being brought back, mirroring Sec. V-C) so the pipeline is runnable end-to-end offline. Detections come with instance masks, as the paper's Grounding DINO + SAM2 pairing produces; `--no_masks` emits box-only detections to exercise the harder fallback path. Point `--data_dir` at a real capture once one is available (layout documented in `semantic_mapping/datasets.py`).

`evaluate.py` implements the paper's true-positive criterion (3D IoU > 0.1, centroid < 0.3 m, correct label) and reports per-object detection recall and change-detection recall (Sec. V-D), identity fragmentation, identity consistency across relocation and return events, and a final-map precision/recall/F1 in the spirit of the Sec. V-E ablation. On the synthetic sequence (11 objects: 3 removed, 3 introduced, 1 moved, 1 taken away and brought back):

| detections | detection recall | change recall | identity kept (moved / returned) | instance IDs / objects | final-map F1 |
|---|---|---|---|---|---|
| boxes + masks | 0.97 | 0.97 | 2 / 2 | 11 / 11 | 1.00 |
| boxes only (`--no_masks`) | 0.64 | 0.67 | 1 / 2 | 16 / 11 | 0.53 |

With masks every object keeps one ID: the moved box's old spot is confirmed empty before it turns up at its new place, where re-identification restores its identity. An object seen elsewhere before its old spot is confirmed empty holds a provisional ID until then (see [Identities across relocation](#identities-across-relocation-and-return)).

`evaluate.py` also runs the paper's segmentation benchmark (Sec. V-B): map instances are transferred onto annotated points by nearest neighbour and scored with class-level mIoU / f-mIoU / accuracy, with and without background classes (Table II), and instance-level AP25 / AP50 per class (Table III). The synthetic scene ships annotated surfaces (`gt_points.npz`), so this runs offline too; the mask run above scores:

| setting | mIoU | f-mIoU | Acc | mAP25 | mAP50 |
|---|---|---|---|---|---|
| without background | 0.996 | 0.997 | 0.997 | 1.000 | 1.000 |
| with background (wall / floor / ceiling) | 0.628 | 0.095 | 0.103 | | |

The "with background" gap is the map never predicting wall / floor / ceiling, the same effect visible in the paper's Table II. ScanNet scenes are read either straight from the raw `.sens` capture (decoded lazily, no export step) or from the standard `SensReader` export, plus the annotated mesh next to it (`semantic_mapping/datasets_scannet.py`); vocabulary-to-class aliases and the background set live in `config/segmentation_eval.yaml`:

```bash
python examples/evaluate.py --data_dir scans/scene0000_00 --frame_skip 10 --detector groundingdino   # .sens or export
```

Options: `--detector yoloe|offline|groundingdino`, `--data_dir <path>`, `--config <yaml>`, `--prompts <yaml>`, `--live` (rerun window).

`evaluate.py --detector_rate_hz 1` detects at the paper's 1 Hz by frame stamps (the live node's scheduler) and maps the other frames from geometry alone; the default detects on every frame, which the synthetic scene needs because it packs its changes into 6 s.

`evaluate.py --ablation` re-runs the sequence with each module of the Sec. V-E ablation switched off (`use_2d_tracker`, `use_semantic_fusion`, `use_geometric_consistency`) and prints the final-map precision / recall / F1 of each, as in Table V. On the synthetic scene only the geometric-consistency update changes the final map (precision 1.00 → 0.67, because removed objects are never retired): its labels never flicker and its motion is gentle enough for 3D association alone, so the tracker and fusion ablations need a real capture to separate.

### Check against the paper

`examples/paper_harness.py` checks the package against every quantitative result in the paper's Sec. V. The numbers are transcribed in `config/paper_results.yaml`, with the baselines' rows, so claims such as "outperforms ConceptGraphs" can be tested too. The paper's ScanNet scene list is not published and its robot captures are private, so each check says what kind of comparison it is:

- **reproduction**: on the paper's own data, the value must fall within a tolerance.
- **floor**: on easier data, the value must not fall below the paper's.
- **claim**: a statement the paper draws from its tables must hold.
- **not run**: the data is missing; the report says why.

```bash
python examples/paper_harness.py                                  # synthetic suite (CI runs this)
python examples/paper_harness.py --scannet scans/scene0011_00 scans/scene0050_00 \
    --detector groundingdino --cache_detections                   # Tables II-III, pooled over the scenes
python examples/paper_harness.py --scannet scans/scene0011_00 --detector offline   # rerun from the cache
python examples/paper_harness.py --capture data/my_capture         # Tables IV-V on a capture with ground truth
```

The synthetic suite checks the following:

- **Table IV floors.** The change scene has Table IV's six objects (bucket, cart and safety sign introduced; plant, trash can and chair removed). Their detection and change recall must reach the paper's real-world values.
- **Identity claims (Sec. V-C, Fig. 3).** Removed objects keep one ID, introduced objects get new ones, objects that stay put keep theirs, and moved or returned objects keep theirs.
- **Table V claim.** The full system must beat every ablation. The plain scene cannot separate the modules, so this runs on a stress version over 5 seeds: one detection in five reports a confusable prompted label (bucket for trash can, bag for backpack), and four dark objects lose their depth in half the frames. On the stress scene, the full system has the highest F1 against every ablation on 5 of 5 seeds.

  | configuration | F1 |
  |---|---|
  | All | 1.00 |
  | W/o 2D Tracker | 0.60 |
  | W/o Semantic Fusion | 0.76 |
  | W/o Geometric Consistency Update | 0.80 |

  The full system's final map on the stress scene matches the plain scene's (precision and recall 1.0): no flipped label or missing depth leaves a duplicate or a wrong label behind, and every removed object is retired.

- **Sec. V-H rates.** The 3 Hz mapping and 5 Hz scene-graph rates are floors.

Each failed floor or claim fails the run, unless `config/paper_deviations.yaml` lists it with an explanation. None is listed today. The last one was the removed chair's change recall (0.957 against 1.000): retiring an object took three frames of its empty spot, to keep a glitched frame from retiring objects. A frame now counts by how the rest of the view agrees with the map: when the other objects in view are confirmed and the frame clearly shows the object's spot (not a sliver at the image border, nor a dark object that returns no depth), the removal is retired at once; when they are seen through too, as under a pose glitch, the frame does not count (`disappeared_seen_through_frames`).

## Run (live ROS2)

```bash
# Clone this repository into your workspace src/, then:
colcon build --packages-select supermap_msgs supermap_kernels semantic_mapping && source install/setup.bash
ros2 launch semantic_mapping semantic_mapping.launch.py                       # autostart: configures + activates itself
ros2 launch semantic_mapping semantic_mapping.launch.py namespace:=robot1 use_sim_time:=true
ros2 launch semantic_mapping semantic_mapping.launch.py autostart:=false      # let nav2_lifecycle_manager drive it
```

`semantic_mapping_node` is a managed (lifecycle) node. Models, subscriptions and
publishers are created in `on_configure`; input is processed only while active.
Deactivation discards pending sensor frames and invalidates queued or running
grounding requests. Reactivation accepts fresh work. Cleanup waits briefly for
inference workers; if a model call is still running, reconfiguration fails with
a retry message until that worker exits. This prevents overlapping model
instances and results from an earlier configuration entering a new map.
With `autostart:=true` (default) it configures and activates itself once
spinning, so `ros2 run` and plain launch `Node` actions keep working; with
`autostart:=false` add it to a `nav2_lifecycle_manager` `node_names` list.
`config/semantic_mapping.yaml` is keyed `/**`, all topic names are relative, and
the launch file takes `namespace`, `use_sim_time`, `autostart`, `config` and
`log_level`; its other arguments (`prompts_file`, `detector`, `world_frame`,
`camera_frame`, `map_load_path`, `map_save_path`) override the YAML only when set.
It runs on a multi-threaded executor: sensor input, map save/load and grounding
have separate callback groups, and one lock guards the map.

| interface | type | notes |
|---|---|---|
| `camera/color/image_raw`, `camera/color/camera_info` | `sensor_msgs/Image` (or `CompressedImage`), `CameraInfo` | inputs, synchronized |
| `lidar/points` or `camera/aligned_depth_to_color/image_raw` | `PointCloud2` / `Image` | depth source (`depth_source`) |
| `odometry` | `nav_msgs/Odometry` | paces processing when `sync_odometry: true`; poses always come from TF |
| `robot_description` | `std_msgs/String` (latched URDF) | robot self-mask input when `platform_mask.enabled`, see below |
| `obj_points` | `sensor_msgs/PointCloud2` | label-coloured object points; latched, republished only when the map changes |
| `obj_boxes` | `visualization_msgs/MarkerArray` | boxes + labels; latched; `DELETEALL` on start and on map load |
| `objects` | `vision_msgs/Detection3DArray` | per object: `id` = instance ID, map-frame box, label hypotheses with belief scores; latched |
| `semantic_mapping/annotated_image` | `sensor_msgs/Image` | detections on the detector frame (depth-2 reliable) |
| `semantic_image_topic` (optional) | `sensor_msgs/CompressedImage` | PNG of mapped instance masks, with the RGB capture header |
| `supermap/camera_annotations` | `supermap_msgs/CameraAnnotations` | YOLOE masks for dense-cloud labelling (`publish_dense_camera_annotations`) |
| `~/ground_instruction` | `supermap_msgs/action/GroundInstruction` | language grounding (primary interface), see below |
| `semantic_mapping/query` -> `semantic_mapping/answer` | `std_msgs/String` | legacy grounding (JSON answer with `request_id`) |
| `semantic_mapping/goal`, `semantic_mapping/waypoints` | `PoseStamped`, `nav_msgs/Path` | approach poses of the latest grounding; latched |
| `~/save_map`, `~/load_map` | `supermap_msgs/srv/SaveMap`, `LoadMap` | `path` argument; empty uses the configured path |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | detector / mapping / publish rates; TF failures, drops, pending frames, grounding queue, failures |

Runtime-tunable parameters (`ros2 param set`): `detector_rate_hz`,
`publish_rate_hz`, `detector_timeout_sec`, `max_pending_frames`,
`publish_disappeared_objects`, `tf_wait_sec`, `input_time_jump_reset_sec`,
`vlm.local_radius_m`, `vlm.max_objects`, `vlm.stale_after_sec`,
`grounding_max_queue`, `goal_*` and `nav2_send_goal`. All others are read-only
and applied on (re)configure; setting one fails instead of silently doing nothing.

In live mode, the system subscribes to RGB, CameraInfo, PointCloud2, and Odometry topics published by an upstream geometric SLAM backbone (Sec. IV-A) and publishes per-object voxels (`obj_points`), labeled boxes (`obj_boxes`, `objects`), and annotated images. The detector runs in its own thread at `detector_rate_hz` (default 1 Hz). Sensor frames are fused exactly once in timestamp order, under their own pose and depth. Later frames wait behind a pending detection for at most `detector_timeout_sec` (default 2 seconds of steady time), with a buffer of `max_pending_frames` (default 30). A timeout or overflow releases the waiting frame without detections; late results are discarded. This bounds detector-induced mapping latency and prevents old observations from reversing newer map state. A steady-clock timer delivers completed results even when inputs or bag playback stop. Duplicate and out-of-order input stamps are skipped. When the clock (sim time) or the input stamps jump backwards by more than `input_time_jump_reset_sec` (e.g. `ros2 bag play --loop`), queued input and rate schedules reset and the map continues in the new time epoch; loading a map does the same and invalidates pending observations. A frame whose transforms have not arrived yet waits up to `tf_wait_sec` (default 0.2 s) instead of being dropped at once. Exceptions while processing or publishing a frame are logged (throttled), counted in diagnostics, and the frame is skipped; they never stop the executor. Map outputs are published at `publish_rate_hz`; annotated images retain their original camera frame and timestamp.

Topic and detector settings are configured in `config/semantic_mapping.yaml`, and the detection vocabulary is defined in `config/prompts.yaml`. The world-from-camera pose (Eq. 3) is resolved through TF2 at the RGB timestamp; each point cloud is first transformed into the world at its own timestamp, then projected into that RGB-time camera. A `sensor_frame -> camera_frame` extrinsic must be in the TF tree, normally from a URDF/`robot_state_publisher` or the camera driver. The launch file can publish it with `static_transform_publisher`, but only on request: `publish_static_camera_tf:=true` requires `sensor_frame`, `camera_frame` and the calibrated `camera_x ... camera_qw` (there is no placeholder default, which would silently mis-calibrate the camera or fight the URDF). Detector masks must be boolean arrays at camera resolution; the YOLOE adapter requests original-resolution masks and converts RGB to the backend's BGR input convention.

Sensor inputs subscribe best-effort by default (`sensor_qos`), which matches both best-effort and reliable drivers; RGB can arrive as `CompressedImage` (`rgb_compressed: true`), and RGB-D cameras can feed their color-aligned depth stream directly (`depth_source: depth_image`, `depth_topic`, `depth_scale`) instead of a point cloud. Images are decoded with plain numpy, so the node does not depend on cv_bridge.

Set `semantic_image_topic` to publish a semantic camera observation after an evaluated detection frame is fused. Each mapped instance with a mask uses its label's stable colour. Black pixels represent unknown space, including box-only detections. The highest detection score selects the colour where masks overlap. The `config/chrono_ctl.yaml` profile connects these outputs to the Gazebo–Chrono CTL yard's camera, filtered lidar and `odom` TF tree.

CameraInfo calibration is adjusted for `roi` and `binning_x/y`: crop offsets
are subtracted from the principal point before scaling by binning. An all-zero
ROI means the full image and zero binning means one. Images must match the
resulting crop dimensions; neither the live node nor the bag converter silently
resizes a mismatched image. Invalid calibration or mismatched live inputs are
skipped without stopping the node. The pinhole model does not undistort:
with `camera_images_rectified: false` (default) the image is taken as raw,
CameraInfo `D` must be all zero (frames with distortion are rejected) and `K`
is used; for a distorted camera run `image_proc` and set
`camera_images_rectified: true`, which projects with `P` (its left 3x3) and
ignores `D`/`R`. Dense-annotation export requires rectified input and embeds
the matching calibration (`K` = `P`, `D` = 0) in each `CameraAnnotations`.

Temporal tracking can carry a mask across a missed detection. A held mask
can maintain an image track. Only a direct detection can start an object,
confirm its oriented box or supply landmark returns. For mixed or held
frames, `CameraAnnotations.model` carries JSON with the original model
string in `model` and one entry per mask in `held_mask_ages_s`. A null entry
denotes a direct detection. A nonnegative age in seconds, including zero,
denotes a held mask. The JSON annotation format uses `held_age_s` on each
held detection. Legacy recordings without this information decode as direct
detections. Direct-only frames retain the original model string.

For Ouster pinhole panels, use each panel's matching `camera_info` and metric
`depth_image` (`32FC1` metres), not its radial `range_image`. Full-panel `K`
and dimensions plus a cropped `CameraInfo.roi` are supported directly. The
panorama is not a pinhole camera and requires a separate projection model.

For a pose source that publishes TF without an Odometry topic, set
`sync_odometry: false`. This synchronizes only RGB, CameraInfo, and depth;
the camera pose is still resolved from TF at the image timestamp. A camera
fixed on a desk can use a static world-to-camera transform for a live RGB-D
demo. Keep the camera stationary for that mode: moving it requires a tracked,
dynamic pose. The default `sync_odometry: true` retains four-topic synchronization.

For noisy RGB-D input, `min_depth_m` / `max_depth_m` reject readings outside
the usable optical-depth interval before both point generation and geometric
evidence. Rejected depth means unknown space, not proof that an object is
gone. Optional `mask_depth_mad_factor` rejects depth outliers within a mask,
and `bbox_trim_percentile` gives robust per-axis bounds. Both default to zero
(disabled): a median-depth gate can remove legitimate parts of deep objects,
and percentile bounds can trim thin extremities. The stationary D435i demo
uses 0.15–6 m, a factor of 3, and 2nd–98th percentile bounds; see the
[live validation report](doc/live-d435i-2026-09-24.md).

The standard live config also sets `geometry_cluster_voxel_m: 0.5`. Before
depth-layer selection or sparse filling, it keeps the component with the
most real returns on a 26-neighbor voxel grid. A small near-sensor return
group therefore cannot take the object's depth just because it is nearer,
and separated groups at the same range do not stretch its box across empty
space. Accumulated boxes use the same component rule after support filtering;
resuming an older map recomputes its boxes immediately. Ground, wall and
ceiling classes are exempt through `geometry_cluster_exempt_labels`.
The cell width controls connectivity, not a maximum object size: connected
objects can span many cells. Increase it when valid returns are widely
spaced, or set it to zero to keep all components. The Python library default
is zero so offline callers choose the spacing for their sensor explicitly.

A camera on a vehicle sees the vehicle itself: hood, blade, cab, sensor
mounts. The detector labels them ("bulldozer", "truck"), and LiDAR depth lifts
those masks onto the ground behind the body, so an object travels with the
robot. `platform_mask.enabled: true` prevents this. The node subscribes to the
URDF on `platform_mask.robot_description_topic` (latched, as
`robot_state_publisher` publishes it) and renders every link's visual geometry
(`platform_mask.geometry: collision` for the collision set) into each image at
the link's TF pose at the image stamp, so articulated parts such as a blade
follow their joint states. Frames wait for the description and link
transforms like any other TF. A detection with more than
`platform_mask.max_overlap` of its mask on the robot is dropped; others lose
those pixels. Depth on the robot's pixels is unknown, neither lifted into a
mask nor taken as evidence that an object behind the body is gone. The
annotated image shows the masked region darkened. Boxes, cylinders, spheres
and STL/OBJ meshes are supported, and other mesh formats load when `trimesh` is
installed. `package://` meshes are looked up under `platform_mask.mesh_paths`
(as `<path>/<pkg>/` or `<path>/share/<pkg>/`) before the ament index, so the
robot's description package need not be built in this workspace. A link whose
visual geometry cannot be loaded falls back to its collision geometry; every
omission is logged. Geometry nearer than `platform_mask.near_clip_m` (0.15 m)
to the image plane is ignored, as is a primitive enclosing the camera, so a
camera's own housing and lens do not blank the view. List anything else under
`platform_mask.exclude_links`. `dense_cloud_mapping_node` accepts the same
parameters and applies the mask to every annotation source. Diagnostics count
`platform_detections` (dropped) and `platform_unavailable` (frames skipped
before a description arrived). The mask is only as accurate as the URDF, its
meshes and the camera extrinsics; `platform_mask.padding_px` (8) absorbs small
errors.

`prompts_file` resolves a relative path against the package share directory
(then the working directory), so the default works under `ros2 run`; a real
detector (`yoloe`, `groundingdino`) with an empty or unreadable vocabulary
fails `configure` instead of running with no prompts.

Set `detector_rate_hz` and `publish_rate_hz` to suit the input and hardware.
Runtime logs include actual rates, inference time, and map-publication time.
Geometry-only frames still update evidence, but do not count as failed
detections when expiring tentative tracks. The standard live config enables
existence scoring (`existence_hit_gain: 1.0`): repeated detector misses retire
an instance only when its geometry is visible, with no penalty for an
occluded instance or a frame without completed inference. It also sets
`publish_disappeared_objects: false`, so retired geometry and labels leave
RViz while map memory and query data remain available. Enable that parameter
to display history.

## Docker

```bash
docker build -f docker/Dockerfile -t supermap/semantic_mapping .                              # full image (torch, YOLOE)
docker build -f docker/Dockerfile --build-arg INSTALL_DETECTORS=0 -t supermap/semantic_mapping:lite .  # offline/CI-sized, no GPU stack

docker run --rm -it supermap/semantic_mapping:lite \
  bash -lc "python3 examples/prepare_example_dataset.py && python3 examples/example.py"       # offline demo, no GPU needed

docker run --rm -it --gpus all --network host supermap/semantic_mapping                       # live ROS2 mode
# or: docker compose up --build                        (full image, reserves a GPU)
#     docker compose --profile lite up --build semantic_mapping_lite   (no GPU)
```

The image builds both packages in `/workspace` and starts in the package
directory. `cv2` comes from apt `python3-opencv`; the pip `opencv-python` that
ultralytics pulls in is removed so it cannot shadow it.

Continuous integration (`.github/workflows/ci.yml`, on pushes to `master`/`main`/`dev` and on pull requests) runs the unit tests on Python 3.11 and 3.12 (with the compiled kernels, and again on the NumPy/SciPy fallback), the offline pipeline with a metric regression gate on the synthetic scene (detection recall, change recall, final-map F1, mIoU, mAP50), and builds the lite image to run `colcon build` + `colcon test` (unit, ROS 2 end-to-end and ament linter tests), the offline example, and the launch file under ROS 2 Jazzy.

Tests locally (from `semantic_mapping/`): `python3 -m pytest test -q` without ROS;
with ROS sourced, `python3 -m pytest test -q -p no:launch_testing -p no:launch_ros`
(ROS's launch_testing plugin otherwise collects `test/ros` even with `--ignore`),
or `colcon test --packages-select semantic_mapping` in the workspace.

### Query the map (visual-language navigation, Sec. IV-D)

The 4D scene graph is the interface between the map and a VLM: an instruction is answered by serializing a (local) subgraph -- instance IDs, labels, centroids, spatial and temporal relations -- into a prompt, asking the model for target instance IDs inside `<answer>` tags, and resolving those IDs to 3D waypoints from the map.

```bash
python examples/query.py "go to the chair next to the table"                        # offline, on the demo sequence
python examples/query.py --client openai_compatible --model gpt-4o "return to where the trash can was"
python examples/query.py --client anthropic --model claude-opus-5 "..."

# Live, primary interface: an action with feedback (serializing, queued, querying, parsing) and cancel.
ros2 action send_goal --feedback /semantic_mapping_node/ground_instruction supermap_msgs/action/GroundInstruction \
    "{instruction: 'go to the whiteboard next to the painting', local_radius_m: 0.0}"

# Legacy topics (still supported): plain text, or JSON carrying your own request ID.
ros2 topic pub --once /semantic_mapping/query std_msgs/String "{data: '{\"instruction\": \"go to the sofa\", \"request_id\": \"42\"}'}"
ros2 topic echo /semantic_mapping/answer         # JSON: request_id, target_ids, waypoints (centroids), goals, response, error
ros2 topic echo /semantic_mapping/goal           # geometry_msgs/PoseStamped, first approach pose
ros2 topic echo /semantic_mapping/waypoints      # nav_msgs/Path, all approach poses in order
```

The action result carries `target_ids`, `target_labels`, `unresolved_ids`, the
raw model `response`, and one approach pose per target (`goals`, also as
`path`). A goal is never the object's centroid, which lies inside an occupied
costmap cell: it is `goal_standoff_m` (default 0.6 m) outside the object's
footprint, on the side facing the robot (`robot_frame`, looked up at the
latest transform) or, without a robot pose, on the object's narrowest side;
directions whose pose falls on another object (grown by `goal_clearance_m`)
are skipped, an object on a table is approached from beside the table, and the
pose faces the object. Its height is the robot frame's (`goal_use_robot_z`) or
`goal_z_m`. At most `grounding_max_queue` requests are queued or running; more
goals are rejected and legacy queries answered with a "busy" error.

The action accepts cancellation up to the start of dispatch. An accepted
cancellation returns no goals and suppresses publication and forwarding.
Loading a map, resetting the clock or moving mapped geometry through a
pose correction invalidates pending requests. A target with no clear
approach appears in `unresolved_ids`. Any reachable targets keep their
order. If none are reachable, the query fails without sending a goal.

**Nav2.** Set `robot_frame: base_link` (or your base frame) and a standoff
larger than the robot radius plus costmap inflation. Either consume
`semantic_mapping/goal` / the action result in your own behaviour tree, or set
`nav2_send_goal: true` to forward the first approach pose to Nav2's
`navigate_to_pose` action (`nav2_action_name`); `nav2_msgs` is imported only
then, so the node runs without Nav2 installed. For Nav2's lifecycle manager,
launch with `autostart:=false` and add `semantic_mapping_node` to its node list.

The model backend is provider-agnostic (`semantic_mapping/vln/clients.py`): `openai_compatible` talks to any `/chat/completions` endpoint (OpenAI, Gemini's OpenAI-compatible endpoint, vLLM, Ollama, ...), `anthropic` to the Messages API, both via the standard library with keys read from the environment. The default `keyword` client is a deterministic no-network stand-in that matches labels named in the instruction, so everything runs without credentials -- it cannot do the relational or temporal reasoning that a real model does over the graph. Configure under `vlm:` in `config/semantic_mapping.yaml`.

### Scaling to long deployments

A two-hour run accumulates far more instances than the camera sees at any moment, so the per-frame cost has to follow the view rather than the map. One batched frustum test on every instance's 3D box decides which instances can be seen at all; the rest skip tracklet prediction, association, and the per-point evidence update for that frame (`cull_out_of_view`, on by default and equivalent in outcome, since an out-of-view point carries no evidence). Duplicate merging and scene-graph construction draw their candidate pairs from a KD-tree. The graph evaluates every pair within `scene_graph_cluster_radius` in one vectorised pass. Historical timing of the map update on the 640x480 synthetic scene with the room's instances cloned far outside the view (this 4-core CPU sandbox):

| instances | points | map update, culled | map update, exhaustive | full frame, culled |
|---|---|---|---|---|
| 9 | 10 k | 12 ms | 12 ms | 41 ms |
| 99 | 108 k | 16 ms | 55 ms | 35 ms |
| 459 | 499 k | 30 ms | 227 ms | 58 ms |
| 909 | 988 k | 48 ms | 480 ms | 84 ms |

### Sparse LiDAR depth

A LiDAR scan rasterized into the camera covers a few percent of the pixels, and a pixel without a reading carries no evidence for the consistency update and contributes no points when a detection is back-projected. Two settings address this: `depth_fill_radius_px` fills empty pixels from the nearest readings (the geometric evidence uses depth filled from all readings, while each detection is back-projected through depth filled only from readings inside its own mask, so background never leaks into an object), and `pointcloud_accumulate_scans` rasterizes the last N scans carried through TF. On the synthetic scene rendered LiDAR-like (`prepare_example_dataset.py --lidar_like`, 5% of pixels with 2 cm range noise):

| depth | detection recall | change recall | identity kept | instance IDs / objects | final-map F1 |
|---|---|---|---|---|---|
| dense | 0.97 | 0.97 | 2 / 2 | 11 / 11 | 1.00 |
| 5% sparse, no fill | 0.96 | 0.96 | 2 / 2 | 16 / 11 | 0.89 |
| 5% sparse, `depth_fill_radius_px: 2` | 0.96 | 0.96 | 2 / 2 | 12 / 11 | 1.00 |

Two defaults keep a mask's depth on the object when the depth comes from a LiDAR
mounted apart from the camera ([analysis](doc/lidar-camera-range-2026-09-25.md)):

- **Occlusion-aware rasterization** (`pointcloud_splat_radius_m: 0.05`). A
  one-pixel z-buffer let the background show between sparse foreground returns,
  and let the camera "see" surfaces only the offset LiDAR reaches. Each point now
  hides the points more than `pointcloud_occlusion_gap_m` behind it within a
  square footprint whose half-width comes from the projected radius. Hidden points carry no reading,
  so they are neither lifted into a mask nor taken as free space in front of a
  mapped object. Densely sampled surfaces (a depth camera's cloud) are exempt,
  since the one-pixel z-buffer is already exact there. `pointcloud_occlusion_grid_px` (0 = auto) bounds the cost at high
  resolution: 15–22 ms added per frame from VGA to 5 MP in the analysis rig. A coarse LiDAR at long range may need a
  larger radius; 0 restores the one-pixel z-buffer.
- **Ground exclusion** (`ground_exclusion: true`). A mask bleeds a few pixels
  onto the ground at an object's base, and a spinning LiDAR's ground rings there
  are nearer than the object. Taken as its depth, the ring put the box on the
  ground in front of the object, at the start of the gap between rings, and
  since rings sit at fixed ranges from the sensor the box slid along with the
  vehicle. Masked readings less than `ground_clearance_m` above the local ground
  (fitted in world z around the mask) are now dropped when at least
  `ground_exclusion_min_returns` readings stand above it. `ground_surface_labels`
  (floor, road, rug, ...), objects lying flat on the ground, and masks with no
  ground fitted below the camera (a world frame that is not z up) keep every
  reading. It costs about 1 ms per masked detection on dense depth. Objects lose
  their lowest `ground_clearance_m`: on the synthetic scene mIoU (without
  background) is 0.987 instead of 1.000, while final-map F1 rises from 0.89 to 0.94.

### Outdoor objects on sparse LiDAR

With a LiDAR projected into a camera, instance masks of compact outdoor objects (barriers, bulk bags, containers) contain the ground strip in front of the object and background behind it, and most mask pixels never get a return, so the evidence-based pruning rarely removes either. Occlusion-aware rasterization, ground exclusion and spatial component selection (above) remove most of both. Additional controls keep such boxes object-sized; existence scoring is enabled in the standard live config, while the other controls below are opt-in:

- `ground_removal_labels`: for these classes, the local ground is fitted as a plane in the world frame (z up; the lowest return per 0.5 m cell in and `ground_context_px` around the mask, anchored low and limited to `ground_max_slope`), and masked returns less than `ground_clearance_m` above it are dropped before layer selection, even when nothing is left (unlike `ground_exclusion`), so `ground_contact_depth_labels` can take over. An object standing on the ground loses only that thin band.
- `foreground_depth_largest_labels`: of `foreground_depth_labels`, the classes that keep the supported depth layer with the most real returns rather than the nearest one (the nearest is often a ground ring). `person` tuning keeps the nearest layer.
- `bbox_min_support` > 1: each mapped point counts the frames whose lifted detection points came within `bbox_support_radius_m` of it (shared voxels keep the better count on merges); once a static instance has that many hits, its reported box (published and used for association and merging) spans only points with that support, so an early outlier drops out of the box when later frames do not re-observe it. The points themselves are kept.
- `bbox_support_miss` > 0 makes that support two-sided, so boxes trim as well as grow. A matched frame that looked at a mapped point (it projects inside the image, in front of the camera, with no nearer depth reading on its pixel) and did not re-hit it takes `bbox_support_miss` off its support; points that fall to `bbox_support_cull_at` are removed. Occluded points and points outside a truncated view keep their support. New regions join the box once re-hit `bbox_min_support` times, and `bbox_support_max` caps support so a long-established wrong region can still decay.
- `existence_hit_gain` > 0 gives each instance an existence log-odds: each matched detection adds `existence_hit_gain` times its score, and each frame in which the detector could have seen the instance but did not subtracts `existence_miss_penalty`. Below `existence_cull_log_odds` the instance is culled (disappeared), even when confirmed; `existence_max_log_odds` caps it so long-lived instances stay cullable. The box label shows the resulting probability, and it is saved with the map.
- `class_size_limits`: `'label:D'` bounds the 3D box diagonal, `'label:H,V'` the footprint diagonal and height. An observation whose lifted (trimmed) points exceed its class limit keeps its 2D association but contributes no geometry, and an association or duplicate merge that would grow an instance past its limit is refused (the detection starts its own instance). Counts are in `ObjectMap.stats` and on the node's "mapping state" diagnostic.
- When `min_geometry_voxels` exceeds one, the retained depth readings must occupy that many distinct world voxels before depth filling or silhouette completion can refine the shape. The `max_points_per_object` budget applies from the first observation.
- `mask_completion_labels`: where the LiDAR leaves gaps, the few real returns alone give a box around the first ring that hits the object. For these classes, once the kept layer (after ground removal and layer selection) has `mask_completion_min_returns` real returns, the mask pixels without a reading are back-projected at the median range of those returns (on a `mask_completion_stride_px` grid plus the silhouette's extreme pixels, within `max_points_per_detection`, and never below a fitted ground). Width and height then follow the mask, and depth extent follows the real returns. Completed points only add geometry to the detection: they are not used for layer selection, image-span checks, or the depth evidence, and size limits still apply to them. With `bbox_min_support`, a completion earns one frame of support like any other observation, so a one-off wrong range drops out of the box.
- `ground_contact_depth_labels`: a mask with fewer kept returns than that is completed at the range where the ray through its bottom-centre pixel meets the fitted local ground (`ground_contact_completions` in the stats). There is no geometry if the ground fell back to level, the mask touches the image bottom, or the hit is behind the camera or beyond `max_depth_m`.

### Identities across relocation and return

The paper's instance IDs are meant to be stable "even across relocations", which geometry alone cannot deliver. Every detection therefore carries an appearance descriptor (`appearance_embedder`: by default a shading-invariant chromaticity histogram, with neutral pixels binned by intensity so black, grey and white objects differ, which needs no model; or CLIP via `open_clip_torch`), each instance keeps a running mean of the descriptors it was built from, and a disappeared instance stays in the map as a retired identity with its points released after `disappeared_prune_grace_frames`. A detection that no live instance claims is then matched against the retired pool (association stage 6): back in the old place with a compatible label it re-attaches by geometry, anywhere else it re-attaches when the appearance similarity clears `reid_min_similarity` and the move is plausible (within `reconcile_max_distance_m` and `reconcile_max_gap_sec`; a lookalike turning up far away or much later is a new object), and a similarity below that vetoes even a same-place match so a different object put in the old spot gets a new ID. An object moved before its old spot is confirmed empty holds a provisional ID until the old instance retires, at which point the two records are reconciled under the original ID with the new geometry. The trajectory records the move, and the VLM prompt reports it ("disappeared at t=2.30s and reappeared at t=3.60s, moved from [...] to [...]"). `evaluate.py` scores this as identity consistency: the fraction of moved or returned objects served by a single instance ID across all their phases.

### Real captures: rosbag2 to sequence

Record RGB, CameraInfo, a point cloud (or an aligned depth image), odometry, and TF from any robot, then convert the bag into the offline layout so `example.py`, `evaluate.py`, `benchmark.py`, and `query.py` run on it unchanged:

```bash
cd semantic_mapping
python examples/rosbag_to_sequence.py my_capture.bag --out_dir data/my_capture \
    --rgb_topic /camera/color/image_raw --camera_info_topic /camera/color/camera_info \
    --pointcloud_topic /lidar/points --odometry_topic /odometry \
    --world_frame map --camera_frame camera_color_optical_frame --detector yoloe   # bake detections for replay
```

The camera pose is resolved through the bag's TF tree exactly as the live node does (odometry is injected as its `header.frame_id -> child_frame_id` transform), the point cloud is rasterized into the camera for depth, and RGB frames are paired with the nearest depth source within `--sync_slop`. Use `--depth_topic` for RGB-D cameras whose depth is already aligned to color. Needs a sourced ROS 2 environment (the Docker image works).

### Runtime and memory (Sec. V-H)

Every map update records per-stage timings (`FrameResult.timings`), the live node logs module rates every `stats_log_period_sec`, and `examples/benchmark.py` turns a sequence into the paper's runtime table. On the synthetic scene rendered at 640x480 with pre-baked detections, CPU only (4-core Xeon, no GPU):

| module | mean latency | sustainable rate | paper (onboard, Sec. V-H) |
|---|---|---|---|
| 3D mapping (depth preparation, embedding, tracklet prediction, back-projection, association, map update) | 33 ms | 30 Hz | 3 Hz |
| 4D scene graph construction | 0.5 ms | > 1 kHz | 5 Hz |
| 2D detector | model-bound (YOLOE / Grounding DINO + SAM2 on GPU) | | 1 Hz |

Back-projection (17 ms), the geometric-consistency update over all instance points (7.5 ms), and the appearance embeddings (6.4 ms) share the cost; memory is 0.5 MiB of point arrays for 11 instances and a 106 MiB process. Each detection is lifted from the crop around its mask (plus the ground-fit and depth-fill margins), so its cost follows the object's size rather than the camera's resolution: the same scene at 1920x1200 takes 53 ms per frame, or 95 ms with `depth_fill_radius_px: 2`, whose whole-frame fill of the evidence depth is timed as the `depth` stage (both with the [compiled kernels](#compiled-kernels)). Work that grows with the number of objects runs as array operations over all of them: the scene graph evaluates its predicates for every neighbouring pair at once, association builds its cost matrix in one pass, the colour histograms of all detections are binned together, and the points of every instance in view are projected and classified in a single call. With about 140 instances in view at 640x480 a frame takes 270 ms, where evaluating them one at a time took 480 ms; the results are identical. Latency scales with image resolution and map size, so measure your own sequence:

```bash
python examples/benchmark.py --data_dir <sequence> --detector yoloe --json runtime.json
```

### Compiled kernels

**Numerical behavior.** The C++ and CUDA paths center local geometry before
estimating surface normals. The ground fit uses centered coordinates and a
second orthogonalization step. Depth lifting solves the full calibrated
system, including skew. Invalid returns cannot win a depth comparison.
Box overlap is scale independent, and the yaw estimator uses a weighted
arc on the circle of quadrupled angles to handle right-angle symmetry.
Tracking uses a Joseph covariance update to retain measurement uncertainty
even when the prior is much larger. This can change serialized floating-point
values in saved tracks. Compare IDs, decisions, states and covariances when
checking old replays.

**Selecting individual paths.** Each of the following switches accepts
`0` to use the corresponding reference operations while testing the other
compiled kernels. Set them before importing `semantic_mapping`.

| Variable | Compiled operations |
| --- | --- |
| `SUPERMAP_NATIVE_POSE` | Graph decoding and rigid pose validation |
| `SUPERMAP_NATIVE_TRANSFORMS` | FP64 world and camera transforms with a runtime check against local BLAS rounding |
| `SUPERMAP_NATIVE_TRACKING` | Motion prediction, measurement update and association gates |
| `SUPERMAP_NATIVE_REGISTRY` | Ordered live instance lookup and camera track reconciliation |
| `SUPERMAP_NATIVE_OUTPUT` | Dense output gathering, within-region propagation and registered label transfer |
| `SUPERMAP_NATIVE_MASK_EVIDENCE` | Per-mask ground, layer and conflict filtering |

`supermap_kernels` reimplements the loops that stay slow in NumPy/SciPy in C++
(pybind11, OpenMP when available): the dense-cloud surface graph (normals and
edges from one neighbour search, connected components, incremental updates),
the image kernels (occlusion-aware LiDAR rasterization, the footprint z-buffer
of dense camera labelling, sparse-depth filling), the local ground-plane
fit run for every detection, and foreground mask span decoding with tight
image-space bounds. The mask decoder is a separate Python-independent C++
library target (`supermap_kernels::supermap_kernel_core` when installed with
ament), shared by the Python bindings and future native callers. It validates
all spans before modifying the output, unions overlapping and unordered
spans, and fills the final boolean image directly instead of allocating
image-sized delta/prefix-sum buffers. colcon builds it with the workspace; offline,
`pip install ./supermap_kernels` (from the repository root). Without it
everything runs on the NumPy/SciPy code, which stays the reference: the tests
compare every kernel with it, and CI runs the suite on both. The image kernels
are bit-identical. The ground-plane fit agrees to rounding (its least squares
is not LAPACK's), which left every map in the tests unchanged. The surface
graph gives the same regions and labels except where equally distant
neighbours tie for a voxel's k-th neighbour (SciPy breaks such ties by its tree
layout, the kernels by point index). Small inputs run on one thread, where a
thread team would cost more than it saves and compete with NumPy's BLAS threads.
`SUPERMAP_NATIVE_KERNELS=0` or the dense node's `native_kernels: false` selects
the fallback, and the dense result reports the backend in
`stats["segmentation_backend"]`.

**Native voxel indexing and surface graph.** The core now exports
`prepare_voxel_scan` and `match_voxel_cells` (`voxel_index.hpp`), which
quantize authoritative world points, retain first-return representatives,
merge sorted cells and produce original-point-to-map indices in one call.
`SUPERMAP_NATIVE_VOXEL=0` independently restores the NumPy reference.
The world transform and map evidence/region/correction policies are unchanged.
The default native CPU graph reuses full-snapshot spatial groups and saved
radius prefixes (`SUPERMAP_SURFACE_GRID_REUSE=0` restores the previous search).

**Optional CUDA snapshot surface graph.** `CudaSurfaceWorkspace` in the
optional CUDA target uses the shared sparse grid sort and device-side group
lookup, deterministic nearest lists, FP64 Jacobi normals and compact ordered
edges. The CPU/device arithmetic shares implementation. Select
`SUPERMAP_SURFACE_BACKEND=cuda` for full snapshots with up to 32 neighbors;
wider snapshot queries retain the CPU path. Persistent scan geometry
has its own independent backend selection below. The CPU backend
remains the portable default. The public workspace
accepts world voxel representatives and graph parameters; `.last_timing`
reports host/device phases, explicit transfers and tracked device capacity.

**Native persistent dense graph.** Scan-mode maps use the immutable C++
`PersistentSurfaceSnapshot` owner (`persistent_graph.hpp`). The mapper
borrows read-only lifetime-pinned geometry arrays; a new transaction shares
one occupied current grid for dirty halos and neighbor queries, preserves
old normals/edges outside the halo and recomputes filtered components
including splits. Unchanged geometry reuses its owner. Stable-region
overlap assignment and capture/label/confidence/timestamp remapping are
also native. The fused `PersistentMapState` transaction
(`persistent_map.hpp`) owns sorted cells, evidence, capture/region IDs
and point-to-map indices alongside the graph. Evidence retains writable
fixed-size views for the existing annotation policy; geometry and index
views are read-only. The graph keeps its sorted spatial order and a
validated spanning forest to accelerate subsequent exact updates,
including component splits and merges. Corrected geometry is adopted
into a new native commit after the existing pose/collision policy.
Set `SUPERMAP_NATIVE_PERSISTENT_STATE=0` to restore the prior compiled
graph with Python-orchestrated map transitions, or
`SUPERMAP_NATIVE_PERSISTENT=0` to restore the earlier graph/metadata
orchestration. Native CPU remains the portable default.
`SUPERMAP_PERSISTENT_GEOMETRY=cuda` selects an independent, per-map
CUDA workspace for the normal/edge halos and dirty nearest lists,
normals and compact fresh edges. `cuda-neighbors` keeps CPU halo
discovery while accelerating dirty geometry; wider-than-32 neighbor
queries retain the CPU path. The CPU continues to own the authoritative
map, edge remap, split/merge topology and stable IDs. Compact row runs
and in-place nearest-list filtering are enabled by default
(`SUPERMAP_PERSISTENT_EDGE_RUNS=0` ablates both).

Persistent camera batches that do not request full per-camera arrays
vote only on observed voxel IDs (`SUPERMAP_SPARSE_DENSE_EVIDENCE=0`
restores the legacy full-map scratch path). Region publication uses one
native bounds/count/label-histogram reduction for typed and JSON output
(`SUPERMAP_NATIVE_REGION_SUMMARY=0` restores NumPy). CPU/CUDA geometry,
live snapshot geometry, annotation and these output controls are
independent.

**Native object geometry.** The exported C++17 `object_geometry.hpp`
core stages compact row-major depth samples (including strided mask
crops), exact voxel representatives and measured-voxel qualification,
trimmed bounds, spatial components, support-radius hits, aligned
old-first point/evidence/capture fusion and conservative view/depth
classification. Native 2D/3D overlap matrices and 3D containment gates
feed the existing label-aware association stages. C++ batches image association
costs, projects box corners and computes scene relations. Python coordinates
seeded point-cap sampling, SciPy assignment and map transactions.
`SUPERMAP_NATIVE_OBJECT=0` restores the prior numerical object path
independently from dense mapping and preexisting projection kernels.

**Measured object depth (N4.2).** The C++17 `object_depth.hpp` API
decodes finite XYZ/XYZ1 directly from PointCloud2 bytes (row/point padding,
unaligned scalar fields, wire endianness). An owned raster workspace
combines tie-even projection rounding, nearest measured depth, coarse
footprint occlusion with the dense-neighbor exception, and measured-only
pixel scatter. The CPU path is the portable default. With
`SUPERMAP_ENABLE_CUDA=ON`, select `SUPERMAP_OBJECT_DEPTH_BACKEND=cuda`
for explicit GPU rasterization; only compact indices return to the CPU,
not a full image. The calibrated FP64 path checks multiply-add rounding
against NumPy/BLAS and falls back when the local order differs. Set
`SUPERMAP_OBJECT_DEPTH_BACKEND=reference` to independently restore the
previous decoding/rasterization path. Explicit CUDA setup failure reports
an error; a failed raster cannot commit a partial observation. Native
support queries use a balanced median-partition tree for sparse and
clustered retained points and a small brute-force path, with the same
strict radius boundary. The object rate ceiling and association/lifecycle
policy are unchanged.

**Persistent aligned object records (N4.3).** The C++17
`object_records.hpp` API owns one committed generation of world points,
occupancy odds, membership odds, measured support and acquisition
anchors. Evidence, support decay, pruning, old-first fusion, duplicate
merge (including the better support per shared voxel), cap gathers and
correction replacements stage aligned generations. Unchanged buffers
are shared, and Python views retain the underlying allocation even
after retirement. Prepared projection caches keep the exact point
array identity through evidence-only updates. Direct legacy array
replacement invalidates the native owner; writable views remain
supported under the caller's lock. Save/load and Python copying retain
the existing record schema, not C++ handles. The native compact
label-bucket candidate path avoids the dense compatibility/overlap
matrices before the existing Hungarian assignment. Set
`SUPERMAP_NATIVE_OBJECT_STATE=0` to restore N4.2 record/association
operations while retaining native numerical geometry and depth.
Global `SUPERMAP_NATIVE_OBJECT=0` also disables this path. Python owns the
instance metadata. C++ builds an ordered index per frame and reconciles
track links against the current live instance IDs.

**Observed normal-aligned boxes (O1–O3).** Set
`object_box_mode:=normal_obb_shadow` on the object node to add native
CPU object-specific reliable normals, robust map-Z-up oriented-box
wireframes and observed envelope centers. The shadow mode reuses the
measured voxel/support selection and caches normals across unchanged
geometry. It rejects weak or ambiguous directions rather than inventing
orientation. The AABB map, association, lifecycle and typed object
output are unchanged. `SUPERMAP_NATIVE_OBJECT_OBB=0` selects the
NumPy/SciPy shadow reference independently. The optional OBB details
output reports fit evidence and explicitly marks every envelope as
not localization qualified.

Set `object_box_mode:=normal_obb` to retain versioned envelopes on the
existing object IDs. The initial static direction and large changes need
two independent accepted 3D measurements; quarter-turn equivalent axes
are aligned and a small, well-supported yaw deadband refits bounds to
current points rather than averaging extents. Current boxes are cyan,
provisional candidates amber, retained boxes blue; `obb_show_history:=true`
also shows placed historical boxes in gray. Unplaced history is never drawn.
Dynamic bodies use the latest accepted geometry without static hysteresis.
`obj_obb_typed_topic` publishes a separate current-only Detection3DArray;
the original AABB topic and association path are unchanged. Optional
version-1 OBB records persist full pose, local dimensions, raw-fit evidence,
generation, geometry stamp, graph revision and bounded capture anchors.
Graph correction refits current measured points or applies a coherent
rigid correction to historical estimates; inconsistent history is unplaced.
Resumed records require fresh measurements to become current. The observed
center is not a canonical landmark center or a localization constraint.

**Independent landmark review (O4).** With persistent `normal_obb`,
external capture-matched observations and pose-graph corrections, set
`landmark_review:=true` to collect review-only reference geometry. It
selects actual visible original LiDAR returns inside direct mask
interiors, reuses the C++ object-normal kernel, and requires stationary
candidate identity and a previously confirmed OBB axis convention.
Opposed planar faces must agree from separated acquisitions before
freezing a center coordinate. Later disjoint views of both faces must
corroborate it; unknown coordinates stay undefined, so a single plane
or thin sign never becomes a fictitious 3D centroid. The review topic
(`landmark_review_topic`) exports exact capture times, source-frame
plane normals/offsets, reference/held-out anchors, observable axes,
heuristic uncertainty budgets and explicit rejection/revocation reasons.
Map saves include a diagnostic review artifact; restore does not restore
qualification. O4 does not publish localization factors, estimate a
robot pose, or change the AABB/OBB mapping path. Real revisit validation
and uncertainty calibration are still required.

**Structural landmark review (O4.1).** Add
`structural_landmark_review:=true` in the O4 mode to review independently
fitted one-sided structural planes and co-observed edges even when the
associated object's OBB is provisional. Native reliable normals seed
bounded source-frame plane consensus; measured tangent witnesses must
overlap in separated views. Freeze reference geometry before a later
independent return, and require physical adjacency of two planes in
the same training/held-out scans for an edge. A plane exposes only one
translationally observable direction; an edge exposes two, never an
invented 3D center. Untrusted direct masks may report explicitly
unqualified diagnostic plane fits, but cannot enter the reference
registry. The compact review topic excludes bulk support witnesses;
the map-save artifact retains them. Offline replay may also retain
per-capture source-scan witnesses (including rejected diagnostic fits)
for explicit common-graph revisit audits. No localization feedback.

**Graph-aware structural review (O4.3).** With structural review enabled,
`structural_retain_across_graph_corrections` defaults to true. Source-frame
plane geometry and acquisition pose/revision remain immutable. Each valid
capture delta updates its placement, revalidates the same training and
holdout samples, and preserves a frozen reference's training IDs and
freeze time. An invalidated holdout loses credit permanently; invalid
training/context/identity still revokes evidence. Corrections cannot
create independent observations or qualify a new edge. Set the parameter
false for the previous conservative graph-revocation ablation.
The additive `ObjectReviewObservation` message supports multiple calibrated
camera exposures sharing one original LiDAR scan; it is review-only,
not another input to canonical object fusion.

**Native camera annotation.** The compact C++ projection/visibility path
(`project_annotation_cpu`, also exported in `camera_annotation.hpp`) now
runs by default with the compiled kernels. It filters the mapper's valid
input points, emits original scan indices in order, saves pre-footprint
nearest depths for shared consumers, then applies pixel and footprint
occlusion using one depth image. After the measured camera depth check,
C++ selects the nearest supported foreground layer and removes ground only
when enough points remain. It rejects conflicts at both point and voxel
level before updating the map. The native four-camera vote kernel uses float32 sums in camera
order, preserves first-camera ties and source bits, and falls back to the
general reference vote for other dtypes or camera counts. Set
`SUPERMAP_NATIVE_ANNOTATION=0` to independently restore the old projection
and voting path without disabling the other compiled geometry kernels.
Older installed extensions without these entry points also fall back.

**Optional batched projection prototype.** The core library also exports
`project_pinhole_cpu`; the Python binding accepts `(N, 3)` world coordinates,
`(C, 4, 4)` world-from-camera poses, `(C, 4)` `[fx, fy, cx, cy]` intrinsics,
and `(C, 2)` int32 `[width, height]` image sizes. It returns `(C, N)` arrays
of int32 `u, v` and float64 depth; invalid pixels are `-1` with depth zero.
Pixel rounding is nearest-even. Camera calibration must be rectified and
rigid. This API is separate from the production mapper for now.

The optional build adds `supermap_kernels::supermap_cuda_projection` and
`supermap_kernels.CudaProjectionWorkspace(device=0)`. Its `project` method
has the same signature and owns reusable device buffers and a stream;
`last_timing` reports upload, kernel and download event milliseconds.
Check `CUDA_COMPILED` and `cuda_projection_available()` before creating a
workspace. No implicit GPU selection or fallback occurs in this probe.

```bash
# From a ROS workspace containing this package; CPU-only remains the default.
colcon build --packages-select supermap_kernels --cmake-args -DSUPERMAP_ENABLE_CUDA=OFF
# Explicitly require a working CUDA toolkit and host compiler.
colcon build --packages-select supermap_kernels --cmake-args -DSUPERMAP_ENABLE_CUDA=ON
```

**CUDA compact visibility batch.** The same optional CUDA target now exports
`CudaAnnotationWorkspace` (`cuda_annotation.hpp`) and a Python `.project`
method accepting the world points, geometry-valid input map indices, batched
poses/calibrations/image sizes and the existing footprint/tolerance settings.
One upload feeds all cameras; nearest-pixel depth, footprint occlusion and
stable CUB compaction remain on-device. Only compact valid projections are
read back using reusable pinned buffers. The results match the CPU annotation
tuple `(indices, v, u, depth, nearest, visible)` for each camera in input order.
The workspace's `last_timing` includes wall, phase durations, transfer bytes
and tracked device capacity. Output arrays own their memory.

Use `SUPERMAP_ANNOTATION_BACKEND=cuda` to select this path in the mapper;
`cpu` is the default and the existing native/reference overrides still work.
Each worker owns a lazy workspace. Explicit CUDA selection requires a
compatible compiled backend and available device; missing CUDA is reported
as an error. This accelerates projection and visibility; mask/ground/foreground
policy and semantic voting are still host-side.

**Packed CUDA mask membership (experimental opt-in).** Set
`SUPERMAP_ANNOTATION_BACKEND=cuda SUPERMAP_CUDA_MASK_ASSOCIATION=1` to pass
canonical uint32 mask runs alongside the batched projection. The `.project`
API accepts optional `packed_masks`, a camera-ordered list of
`(runs[R,2], offsets[D+1])` uint32 arrays or `None` for host fallback. It adds
one uint64 membership word per compact projected return (zero for occluded
returns); bit `d` refers to the corresponding detection, including empty or
low-score masks. More than 64 detections or excessive packed payloads fall
back to host membership in the mapper. No dense image masks are uploaded.

The C++ mask encoder and canonicalization routines preserve wire-format
spans. Finalized immutable camera observations cache them; writable masks
are encoded afresh. Ground and foreground filtering remain host-side; the
new native voxel reducer rejects class conflicts and combines agreeing
scores without repeated whole-array NumPy reductions. Existing timestamps,
map policies and portable reference fallbacks are preserved.

`AUTO` searches for a CUDA compiler/toolkit and otherwise builds the CPU
path. For a particular GPU/host toolchain, specify
`CMAKE_CUDA_ARCHITECTURES` and `CMAKE_CUDA_HOST_COMPILER` when configuring
CUDA for the first time. Standard installed/pip CPU builds need no CUDA.

On a 4-core Xeon, with the kernels and without:

| workload | kernels | NumPy/SciPy |
|---|---|---|
| dense snapshot, 1M points (630k voxels) | 1.1 s | 7.9 s |
| dense update after a local change, same map | 0.9 s | 2.6 s |
| occlusion-aware rasterization of a 131k-point LiDAR scan, 640x480 / 1920x1200 / 5 MP | 4 / 8 / 20 ms | 26 / 32 / 53 ms |
| sparse-depth filling (radius 2), 1920x1200 / 5 MP | 3 / 9 ms | 20 / 57 ms |
| ground-plane fit, 300 / 2000 points (once per detection) | 8 / 32 us | 420 / 810 us |
| map update, about 140 objects in view at 640x480 | 260 ms | 400 ms |

### Persist the map (living memory across sessions)

The complete map state (per-instance points with their geometric and membership evidence, label beliefs, lifecycle status, timestamps, trajectories, and the ID counter) can be written to disk and restored, so a robot starts a session knowing what it mapped last time:

```bash
python examples/example.py --save_map data/office_map                       # offline: write the final map
python examples/example.py --load_map data/office_map --save_map data/office_map   # continue from it

ros2 launch semantic_mapping semantic_mapping.launch.py map_load_path:=/maps/office map_save_path:=/maps/office
ros2 service call /semantic_mapping_node/save_map supermap_msgs/srv/SaveMap "{path: ''}"            # '' = map_save_path; or set map_autosave_sec
ros2 service call /semantic_mapping_node/save_map supermap_msgs/srv/SaveMap "{path: /maps/snapshot}"
ros2 service call /semantic_mapping_node/load_map supermap_msgs/srv/LoadMap "{path: /maps/office}"  # '' = map_load_path, else map_save_path
```

Saving snapshots the map under the lock and writes it in the service's own
callback group, so it does not stall sensor processing; the response carries
the directory written. Loading replaces the map, clears RViz markers and
restarts the input sequence. A failed load leaves the active map and capture
history intact. A graph revision must preserve the odometry session of each
retained geometry capture. After a mismatch, fusion waits for a compatible
revision newer than the last accepted revision.

Restored instances resume as *occluded* with a reset 2D tracklet (a tracklet is camera-relative and meaningless after a restart); re-observation runs through the 3D re-activation stage like any object that left the field of view, and the geometric-consistency update retires objects that are gone. New instances keep counting from the saved ID counter, so IDs recorded by downstream consumers stay unique. Format: a `map_arrays-<timestamp>-<id>.npz` array file plus `map.json`, which names it and is written last as the commit marker, so an interrupted save never pairs new arrays with an old header; maps saved as `map_arrays.npz` by older versions still load (`semantic_mapping/persistence.py`).

Offline frames and live query payloads use the shared JSON serialization helpers (`semantic_mapping.serialization`) with `bbox3d`, `label`, `id`, `center`, `spatial_relations`, `status`, `latest_stamp`, and `seconds_since_seen`. The optional `geometry_stamp` and `seconds_since_geometry` fields describe the last accepted 3D measurement; they are null when its timestamp is unavailable. A newer 2D detection may update `latest_stamp` without refreshing the mapped location. The live node publishes geometry as ROS point clouds, markers and `vision_msgs/Detection3DArray`; it does not publish a per-frame JSON topic. Occluded locations carry their geometry age in RViz labels and the VLM prompt, falling back to observation age for legacy instances. Past `vlm.stale_after_sec`, the prompt marks them as possibly gone. The offline `evaluate.py --stale_after N` policy still uses observation age to score instances unseen longer than N seconds as unknown rather than present (on the synthetic scene that turns the two removed-but-unconfirmed objects from false positives into unknowns and final-map precision from 0.80 into 1.00).

## Citation

```bibtex
@inproceedings{zhao2026supermap,
  title     = {SuperMap: A Spatio-Temporal SLAM System for Visual-Language Navigation},
  author    = {Zhao, Shibo and Chen, Guofei and Zhu, Honghao and Li, Zhiheng and Yao, Changwei and Zantout, Nader and Kim, Seungchan and Wang, Wenshan and Zhang, Ji and Scherer, Sebastian},
  booktitle = {Proceedings of Robotics: Science and Systems (RSS)},
  year      = {2026}
}
```

## Related work from SuperX SLAM

- [SuperOdom](https://github.com/superxslam/SuperOdom) — robust LiDAR-only / LiDAR-inertial odometry
- [Robustness_Metric](https://github.com/superxslam/Robustness_Metric) — robustness metric for odometry and SLAM

## Acknowledgments

Special thanks to Professor Wenshan and Ji Zhang for suggestions and extensively testing SuperOdom and SuperMap on VLN projects.

Built on [SAM2](https://github.com/facebookresearch/sam2), [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [YOLOE](https://docs.ultralytics.com/models/yoloe/), and [ByteTrack](https://github.com/ifzhang/ByteTrack).

Questions? Join our [Discord](https://discord.gg/Huf2GJx32y), open an issue, or contact **guofei@cmu.edu** / **shiboz@andrew.cmu.edu**.


### Temporal mask stabilization and registered snapshots

The local YOLOE dense-cloud path can opt into a bounded motion-aware camera
tracker via the `temporal.enabled`, `temporal.retain_score`, and
`temporal.max_hold_s` parameters in `semantic_mapping/config/dense_yoloe.yaml`.
A new mask must meet the configured confidence threshold. An established
track may survive a weaker associated observation, or a short missing
observation supported by backward optical flow and image consistency.
Held masks expire after the configured interval and are not independent
detector observations. The optional `temporal.resolve_overlaps` policy
prioritizes accepted object masks over broad scene masks rather than
discarding all overlapping camera evidence. Track IDs are local to a
camera stream, not persistent 3D map IDs.

The reusable `semantic_mapping.registered_snapshot.RegisteredSnapshot`
helper supports parallel native geometry and annotation on individual scans,
followed by ordered reconciliation in a common odometry or SLAM frame.
Only surviving, identical registered voxels may inherit prior camera labels
for the configured short TTL; fresh camera evidence wins, the current
scan's geometry is authoritative, and pose/time discontinuities reset history.
No past XYZ geometry is appended. A continuous, calibrated pose source
(e.g. DELIRIOM odometry) is required for retention; without registration the
helper falls back to an independent snapshot.

### Matched multi-camera dense observations

The native `dense_cloud_mapping_node` accepts an optional
`observation_topic` (`supermap_msgs/DenseObservation`). Setting it replaces
the separate asynchronous cloud and camera subscriptions. Each observation
carries the authoritative cloud, explicit pose in `world_frame`, an array
of individually calibrated timestamp-matched CameraAnnotations, and camera
reliability weights. This lets a synchronizer share detector outputs with
multiple consumers rather than loading another model in the mapper. The
native mapper validates the complete observation, updates the geometric graph,
and performs visibility-tested weighted camera voting, retaining previous
world-voxel labels where no new evidence exists. Both `scan` and `snapshot`
input modes work with this interface; duplicates and stale/unmatched cameras
are rejected. An empty camera array is a geometry-only update.
Geometry, labels and capture history commit together. After a failed batch
the same timestamp can be retried. If CUDA annotation is explicitly enabled,
the node checks backend availability during configuration.
`colorize_voxel_map:=true` appends a packed semantic RGB field while preserving
the region, label, confidence, and evidence fields.

With `input_mode:=scan`, matched observations and a `pose_correction_topic`,
the mapper keeps original returns so that poses can separate cells that
previously overlapped. The limit on stored input rows (`max_history_points`,
120,000,000 by default) is separate from the occupied grid limit
(`max_map_voxels`). Exceeding either leaves the previous map intact.
The diagnostics include `history_points` and `pose_graph_applied_revision`.
See [Corrected scan maps](doc/dense-cloud-partial-camera.md#corrected-scan-maps)
for memory costs, evidence selection and replay behavior.
