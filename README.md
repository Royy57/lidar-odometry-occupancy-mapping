# LiDAR odometry and occupancy mapping

![Map growing as the vehicle drives, next to the front camera](docs/images/scene-0916_mapping.gif)

Estimates a vehicle's motion from consecutive LiDAR scans and draws a probabilistic
bird's-eye map from those estimates. Written for [nuScenes](https://www.nuscenes.org/).

- **Odometry:** frame-to-frame point-to-point ICP (Open3D), chained into 3D poses.
- **Mapping:** 2D occupancy grid with log-odds updates along Bresenham rays.
- **Evaluation:** against reference poses that the estimator never sees.

It runs on the CPU, one scan at a time. "Localization" here means odometry relative
to the first vehicle pose. There is no loop closure, so drift is expected.

Tested on a synthetic scene with exact ground truth and on all ten scenes of nuScenes
`v1.0-mini`.

**Leaving ground points out of ICP makes the difference.** Same scene, same code, one
setting changed ([why](#nuscenes-v10-mini)):

![Side by side: smeared map with all points, sharp map without ground points](docs/images/scene-0916_comparison.gif)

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

All sweeps (about 20 s) of each scene, compared with the dataset's ego poses. "Path ratio"
is estimated over true path length, so 1.00 is ideal. "Error" is the final horizontal
position error.

| Scene | Distance driven | All points: path ratio | All points: error | Default: path ratio | Default: error | Default: heading error |
|---|---:|---:|---:|---:|---:|---:|
| scene-0061 | 91.3 m | 0.69 | 22.6 m | 0.95 | 4.8 m | -13.9° |
| scene-0103 | 117.9 m | 0.68 | 38.7 m | 0.96 | 5.2 m | 1.1° |
| scene-0553 | parked | - | 2.2 m | - | 2.4 m | 7.5° |
| scene-0655 | 162.9 m | 0.56 | 73.0 m | 0.91 | 19.5 m | -7.4° |
| scene-0757 | 27.3 m | 0.84 | 10.9 m | 1.09 | 3.9 m | 3.4° |
| scene-0796 | 236.9 m | 0.66 | 101.2 m | 0.98 | 12.2 m | -1.7° |
| scene-0916 | 93.5 m | 0.76 | 16.7 m | 0.96 | 5.3 m | -2.4° |
| scene-1077 | 252.0 m | 0.74 | 73.5 m | 1.01 | 13.0 m | -2.6° |
| scene-1094 | 126.4 m | 0.79 | 37.4 m | 1.00 | 21.3 m | -15.6° |
| scene-1100 | 1.1 m | - | 1.3 m | - | 1.3 m | 1.7° |

These runs used `--set mapping.size_m=700`.

**With all points, ICP underestimates motion by 16 to 44%, and the quality
checks do not notice.** Each LiDAR beam draws a ring on the ground. The rings are centred
on the sensor and travel with it, so they look much the same in every scan. ICP matches
ring to ring, concludes that those points did not move, and pulls the whole estimate
towards zero. Fitness stays near 1.0 because every point finds a neighbour. High fitness
means the clouds overlap, not that the motion is right.

| ICP on all points | Default: ground points left out of ICP |
|---|---|
| ![Smeared map](docs/images/scene-0061_all_points_map.png) | ![Sharp map](docs/images/scene-0061_default_map.png) |

*nuScenes scene-0061, first 100 sweeps. White is free, black occupied, gray unknown.*

![Diagnostics with all points](docs/images/scene-0061_all_points_diagnostics.png)

By default, points below 0.3 m are therefore left out of ICP. Use
`--config configs/all_points.yaml` to reproduce the all-points results.

**The filter does not fix everything.** Heading drift remains, up to 16° in scene-1094, and
it turns into position error as the vehicle drives on. scene-0655 recovers 91% of the
distance overall but only 74% over its first 100 sweeps. The road there runs between long
parallel walls, which look the same as the vehicle moves along them, so little is left to
fix the forward position. Raising the height limit made that part worse (0.62 at 1.0 m).
Point-to-plane ICP or a motion prior would be the next thing to try. When the vehicle
stands almost still, as in scene-0553 and scene-1100, the estimate wanders by 1 to 2.5 m.

### Synthetic scene

60 scans, 29.5 m, exact ground truth:

| | All points | Default |
|---|---:|---:|
| Path ratio | 0.62 | 1.01 |
| Final horizontal error | 11.34 m | 0.28 m |
| Final 3D error | 11.34 m | 0.98 m |
| Final heading error | -0.97° | 0.47° |

Over four other scene seeds (30 scans each) the path ratio was 0.62 to 0.68 with all
points and 0.94 to 1.05 with the filter. The filter weakens the hold on height, pitch and
roll, which is why the 3D error is larger. The 2D map barely depends on those.

## How it works

```text
ScanSource -> prepare_scan -> FrameToFrameOdometry -> OccupancyGrid -> write_run
 (nuScenes or   range filter,    ICP, checks,           rays, Bresenham,    |
  synthetic)    ego frame,       pose chain             log odds         ReferenceSource
                voxel grid                                               (evaluation only)
```

| Module | Role |
|---|---|
| `scans`, `nuscenes_source`, `synthetic` | Scan type and the two data sources |
| `preprocessing` | Separate point sets for ICP and mapping |
| `registration`, `odometry` | One ICP alignment with its checks; the pose chain |
| `occupancy` | Ray selection, Bresenham, grid updates |
| `pipeline` | Sequential loop, status and partial results |
| `evaluation`, `plotting`, `outputs`, `cli` | Metrics, figures, files, commands |

### Frames

Points are homogeneous column vectors and `T_A_B` maps coordinates from B into A.

- **Sensor:** LIDAR_TOP as stored in the dataset. Range limits apply here.
- **Ego:** x forward, y left, z up, origin on the ground. Each scan is moved into its
  own ego frame with the calibrated extrinsics.
- **World W:** the first ego frame, so `T_W_0` is the identity.

ICP aligns the current scan (source) to the previous one (target), starting from the
identity, and returns `T_prev_cur`. Poses follow `T_W_cur = T_W_prev @ T_prev_cur`.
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

- **Drift.** Every pose builds on the previous one and nothing corrects past errors.
  Walls seen again later land slightly elsewhere and appear doubled or smeared.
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
