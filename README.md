# LiDAR odometry and occupancy mapping

![Map growing as the vehicle drives, next to the front camera](docs/images/scene-0916_mapping.gif)

Estimates a vehicle's motion from consecutive LiDAR scans and draws a probabilistic
bird's-eye map from those estimates. Written for [nuScenes](https://www.nuscenes.org/).

- **Odometry:** point-to-point ICP (Open3D) of each scan against a local map of earlier
  scans, chained into 3D poses. Plain scan-to-scan ICP is available for comparison.
- **Mapping:** 2D occupancy grid with log-odds updates along Bresenham rays.
- **Evaluation:** against reference poses that the estimator never sees.

It runs on the CPU, one scan at a time. "Localization" here means odometry relative
to the first vehicle pose. There is no loop closure, so drift is expected.

Tested on a synthetic scene with exact ground truth and on all ten scenes of nuScenes
`v1.0-mini`.

**From smeared to sharp in two steps.** Leaving ground points out of ICP fixes the
distance, and aligning to a local map instead of the previous scan removes most of the
drift ([details](#nuscenes-v10-mini)):

![Three maps side by side: scan to scan with all points, without ground points, and scan to local map](docs/images/scene-0916_comparison.gif)

All 399 LiDAR sweeps of the scene, placed with the estimated trajectory and coloured by
height. The orange arc beside the start of the path is the trail of a moving bus.

![Bird's-eye view coloured by height](docs/images/scene-0916_birds_eye.png)

## Installation

Needs Python 3.10 on Linux (the tested combination; `pyproject.toml` allows 3.10 to 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

This also works in a shell with a ROS 2 workspace sourced. In that case pip may warn
about conflicts of ROS packages, which do not affect this project.

## Usage

### Synthetic scene, no data needed

```bash
lidar-mapping synthetic --output runs/synthetic
```

### nuScenes

Download `v1.0-mini` (4.2 GB) from the nuScenes website and extract it, for example to
`datasets/nuscenes` in this folder. Keep it out of Git. Nothing is downloaded
automatically. The data root must contain:

```text
<data-root>/
  v1.0-mini/          metadata tables (*.json)
  samples/LIDAR_TOP/  keyframe scans (*.pcd.bin)
  sweeps/LIDAR_TOP/   scans between keyframes
  maps/               map masks, which the devkit requires on loading
```

```bash
lidar-mapping nuscenes --data-root datasets/nuscenes --scene scene-0061 \
    --max-scans 100 --output runs/scene-0061
```

`--scene` takes a name or an index and defaults to the first scene. Keyframes and
sweeps are both used, in time order.

A full scene has about 400 sweeps and usually needs a larger map, for example
`--set mapping.size_m=700`, which is enough for every scene in `v1.0-mini`.

### Animations and bird's-eye view

```bash
lidar-mapping showcase --data-root datasets/nuscenes --scene scene-0916 \
    --set mapping.size_m=240 --output runs/showcase
```

This writes the three figures at the top of this page. It also needs the images in
`samples/CAM_FRONT` and `sweeps/CAM_FRONT`, which are only displayed, never used for
estimation.

### Configuration

Every numerical setting is a field in [config.py](src/lidar_mapping/config.py). Change
values with a YAML file (`--config`) or individually
(`--set mapping.size_m=200 --set preprocessing.voxel_size_m=0.3`). Unknown keys and
out-of-range values are errors. The effective values are saved with each run.

### Outputs

| File | Content |
|---|---|
| `occupancy_map.png` | Map with the estimated trajectory |
| `trajectory.png` | Estimate and reference, seen from above |
| `diagnostics.png` | Motion per scan, position error, ICP fitness and RMSE |
| `trajectory.csv` | Estimated and reference poses, top three rows of each 4x4 matrix |
| `scans.csv` | Point counts, ICP quality and timing per scan |
| `map.npz` | `log_odds`, `observed`, `extent_m`, `resolution_m` |
| `run.json` | Status, metrics, timing, package versions, git commit |
| `config.yaml` | Effective configuration; can be passed back with `--config` |

## Results

### nuScenes v1.0-mini

All sweeps (about 20 s) of each scene, compared with the dataset's ego poses. "Error" is
the final horizontal position error.

| Scene | Distance driven | 1. Scan to scan, all points | 2. Ground points left out | 3. Scan to local map (default) |
|---|---:|---:|---:|---:|
| scene-0061 | 91.3 m | 22.6 m | 4.8 m | **0.3 m** |
| scene-0103 | 117.9 m | 38.7 m | 5.2 m | **0.2 m** |
| scene-0553 | parked | 2.2 m | 2.4 m | **0.1 m** |
| scene-0655 | 162.9 m | 73.0 m | 19.5 m | **1.2 m** |
| scene-0757 | 27.3 m | 10.9 m | 3.9 m | **0.2 m** |
| scene-0796 | 236.9 m | 101.2 m | 12.2 m | **1.0 m** |
| scene-0916 | 93.5 m | 16.7 m | 5.3 m | **0.3 m** |
| scene-1077 | 252.0 m | 73.5 m | 13.0 m | **2.3 m** |
| scene-1094 | 126.4 m | 37.4 m | 21.3 m | **0.6 m** |
| scene-1100 | 1.1 m | 1.3 m | 1.3 m | **0.1 m** |

The largest final heading error falls from 37.7° with method 1 to 15.6° with method 2 and
0.5° with method 3. Reproduce the first two with
`--config configs/all_points.yaml` and `--config configs/frame_to_frame.yaml`.

#### Step 1: leave ground points out

**With all points, ICP underestimates motion by 16 to 44%, and the quality
checks do not notice.** Each LiDAR beam draws a ring on the ground. The rings are centred
on the sensor and travel with it, so they look much the same in every scan. ICP matches
ring to ring, concludes that those points did not move, and pulls the whole estimate
towards zero. Fitness stays near 1.0 because every point finds a neighbour. High fitness
means the clouds overlap, not that the motion is right.

| Scan to scan, all points | Scan to scan, ground points left out |
|---|---|
| ![Smeared map](docs/images/scene-0061_all_points_map.png) | ![Sharp map](docs/images/scene-0061_default_map.png) |

*nuScenes scene-0061, first 100 sweeps. White is free, black occupied, gray unknown.*

![Diagnostics with all points](docs/images/scene-0061_all_points_diagnostics.png)

Points below 0.3 m are therefore left out of ICP.

#### Step 2: align to a local map

Scan-to-scan ICP keeps every small alignment error in the trajectory. Heading errors hurt
most, because they turn into position errors as the vehicle drives on. Aligning each scan
to the points of all earlier scans within 50 m means that the same wall is matched to the
same place for as long as it is nearby, so errors build up far more slowly.

The map keeps the first point seen in each 0.4 m voxel. This also helps on roads between
long parallel walls, such as scene-0655, where a single previous scan says little about
forward motion.

**What remains.** There is still no loop closure, so drift is slower but not gone. Height
is not verified: nuScenes reference poses always have z = 0, while the estimate climbs by
up to 17 m over 252 m in scene-1077, most likely from slow pitch drift. The 2D map barely
depends on height. scene-0757 drives slowly and stops, and small jitter makes its
estimated path 6% too long although the end position is right.

### Synthetic scene

60 scans, 29.5 m, exact ground truth:

| | Scan to scan, all points | Ground points left out | Scan to local map (default) |
|---|---:|---:|---:|
| Path ratio | 0.62 | 1.01 | 1.00 |
| Final horizontal error | 11.34 m | 0.28 m | 0.10 m |
| Final 3D error | 11.34 m | 0.98 m | 0.81 m |
| Final heading error | -0.97° | 0.47° | 0.03° |

"Path ratio" is estimated over true path length. Over four other scene seeds (30 scans
each), the default ended within 0.07 m horizontally. Leaving out the ground weakens the
hold on height, pitch and roll, which is why the 3D error is larger.

## How it works

```text
ScanSource -> prepare_scan ->    LidarOdometry     -> OccupancyGrid -> write_run
 (nuScenes or   range filter,    ICP, checks,           rays, Bresenham,    |
  synthetic)    ego frame,       pose chain             log odds         ReferenceSource
                voxel grid                                               (evaluation only)
```

| Module | Role |
|---|---|
| `scans`, `nuscenes_source`, `synthetic` | Scan type and the two data sources |
| `preprocessing` | Separate point sets for ICP and mapping |
| `registration`, `local_map`, `odometry` | One ICP alignment with its checks; the point map it aligns to; the pose chain |
| `occupancy` | Ray selection, Bresenham, grid updates |
| `pipeline` | Sequential loop, status and partial results |
| `evaluation`, `plotting`, `outputs`, `cli` | Metrics, figures, files, commands |

### Frames

Points are homogeneous column vectors and `T_A_B` maps coordinates from B into A.

- **Sensor:** LIDAR_TOP as stored in the dataset. Range limits apply here.
- **Ego:** x forward, y left, z up, origin on the ground. Each scan is moved into its
  own ego frame with the calibrated extrinsics.
- **World W:** the first ego frame, so `T_W_0` is the identity.

ICP aligns the current scan (source) to the local map (target), expressed in the previous
ego frame. It starts from the identity and returns `T_prev_cur`. Poses follow `T_W_cur = T_W_prev @ T_prev_cur`.
Driving forward gives a positive x translation.

### Map updates

Row grows with y and column with x. For each scan:

1. Keep points 0.3 to 2.5 m above the ego ground plane, and the nearest one in each
   0.5° azimuth bin. Directions without a return clear nothing.
2. Trace a Bresenham line from the sensor to each point. Rays leaving the map are cut
   at its edge, and the cut end is never marked occupied.
3. Add log(0.7/0.3) to cells with a return and log(0.4/0.6) to cells crossed. Each cell
   changes at most once per scan, a return wins over a crossing, and values are
   limited to [-4, 4].

## Reading the map: known artifacts

- **Drift.** The local map slows drift, but nothing corrects past errors. Walls seen again
  after a long loop would land slightly elsewhere and appear doubled or smeared.
- **Moving-object trails.** The map assumes a static world. A moving vehicle marks cells
  occupied wherever it is seen. Later rays clear them only if they pass through again,
  so trails remain. Moving objects also disturb ICP a little.
- **Height-filter artifacts.** The ground is assumed to be the ego z = 0 plane. Kerbs
  below 0.3 m are missed, a rising road can appear as an obstacle, and overhanging
  objects are kept only if they are below 2.5 m. Rays end at the first obstacle-height
  return, so low objects in between are drawn as free.

## Assumptions and limitations

- Vehicle motion during a sweep is not compensated.
- Fitness and RMSE detect lost overlap, not biased motion or motion along a featureless
  corridor. Compare the path length with the reference where one exists.
- The reference is the dataset's ego pose, itself an estimate. Trajectories are compared
  from a shared start without fitting an alignment, so errors include all drift.
- Repeated runs on one machine agree to within 1e-9 in every pose entry. Other
  machines or library versions may differ slightly.

## Development

```bash
pip install -e ".[dev]"
ruff check . && ruff format --check .
```

## Data credit

The nuScenes figures, including the camera images, and the results are derived from the
[nuScenes dataset](https://www.nuscenes.org/) by Motional, which has its own
[terms of use](https://www.nuscenes.org/terms-of-use). The dataset is not included here.

## License

[MIT](LICENSE)
