# LiDAR odometry and occupancy mapping

Estimates a vehicle's motion from consecutive LiDAR scans and draws a probabilistic
bird's-eye map from those estimates. Written for [nuScenes](https://www.nuscenes.org/).

- **Odometry:** frame-to-frame point-to-point ICP (Open3D), chained into 3D poses.
- **Mapping:** 2D occupancy grid with log-odds updates along Bresenham rays.
- **Evaluation:** against reference poses that the estimator never sees.

It runs on the CPU, one scan at a time. "Localization" here means odometry relative
to the first vehicle pose. There is no loop closure, so drift is expected.

> **Validation status.** All results below come from a synthetic scene. The nuScenes
> code path is tested with the real devkit on a small generated fixture, but it has
> **not yet been run on nuScenes data**, which was not available during development.

| Default settings | Ground points left out of ICP |
|---|---|
| ![Smeared map](docs/images/synthetic_baseline_map.png) | ![Sharp map](docs/images/synthetic_ground_filtered_map.png) |

*Synthetic scene, 60 scans. White is free, black occupied, gray unknown.*

## Installation

Needs Python 3.10 on Linux (the tested combination; `pyproject.toml` allows 3.10 to 3.12).

```bash
python3 -m venv .venv
source .venv/bin/activate
unset PYTHONPATH                      # only matters if ROS is sourced, see below
pip install -r requirements.lock      # exact tested versions
pip install --no-deps -e .
pytest                                # optional check
```

A sourced ROS 2 workspace sets `PYTHONPATH`, which leaks its packages into the virtual
environment and stops pytest from starting. Unset it in the shell you use for this project.

## Usage

### Synthetic scene, no data needed

```bash
lidar-mapping synthetic --output runs/baseline
lidar-mapping synthetic --config configs/ground_filtered.yaml --output runs/filtered
```

### nuScenes

Download `v1.0-mini` from the nuScenes website and extract it anywhere outside this
repository. Nothing is downloaded automatically. The data root must contain:

```text
<data-root>/
  v1.0-mini/          metadata tables (*.json)
  samples/LIDAR_TOP/  keyframe scans (*.pcd.bin)
  sweeps/LIDAR_TOP/   scans between keyframes
  maps/               map masks, which the devkit requires on loading
```

```bash
lidar-mapping nuscenes --data-root /path/to/nuscenes --scene scene-0061 \
    --max-scans 100 --output runs/scene-0061
```

`--scene` takes a name or an index and defaults to the first scene. Keyframes and
sweeps are both used, in time order. Repeat the run with
`--config configs/ground_filtered.yaml` and compare the two; the next section explains why.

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

## Results on the synthetic scene

60 scans, 29.5 m driven at 0.5 m per scan:

| | Default (design settings) | Ground filtered |
|---|---:|---:|
| Estimated / true path length | 0.62 | 1.01 |
| Final horizontal error | 11.34 m | 0.28 m |
| Final 3D error | 11.34 m | 0.98 m |
| Final heading error | -0.97° | 0.47° |
| Translation error per scan, RMS | 0.200 m | 0.044 m |
| Mean ICP fitness | about 1.0 | about 1.0 |

**The default settings underestimate motion by more than a third, and the quality
checks do not notice.** Each LiDAR beam draws a ring on flat ground. The rings are
centred on the sensor and travel with it, so they look the same in every scan. ICP
matches ring to ring, concludes that those points did not move, and pulls the whole
estimate towards zero. Fitness stays near 1.0 because every point finds a neighbour.
High fitness means the clouds overlap, not that the motion is right.

![Diagnostics](docs/images/synthetic_baseline_diagnostics.png)

Leaving points below 0.3 m out of ICP removes the effect. Over four other scene seeds
(30 scans each) the path ratio was 0.62 to 0.68 with all points and 0.94 to 1.05 with
the filter. The cost is a weaker hold on height, pitch and roll, which is why the
filtered 3D error exceeds its horizontal error. The 2D map barely depends on those.

The filter is off by default because the defaults follow [the design](context/design.md)
and the evidence so far is synthetic. The synthetic road is perfectly flat, so the size
of the effect on real roads may differ.

### Performance

Measured on an AMD Ryzen 9 5900HX under WSL2, synthetic scans of about 30,000 rays:

| Stage, median per scan | Default | Ground filtered |
|---|---:|---:|
| Preprocessing | 3.9 ms | 3.3 ms |
| ICP | 9.1 ms | 4.4 ms |
| Mapping | 6.0 ms | 5.8 ms |

That is under 20 ms per scan, against 50 ms between nuScenes sweeps. Generating a
synthetic scan takes a further 210 ms and dominates the run time. Peak memory was
410 MiB including plotting. Without plotting it was 275 MiB after 50 scans and 277 MiB
after 200, so it does not grow noticeably with run length.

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

## Failure handling

A failed check stops the run. Everything computed so far is saved, the reason goes to
stderr and `run.json`, and the exit status says what happened:

| Exit | Meaning |
|---:|---|
| 0 | Completed |
| 2 | Bad arguments or configuration; nothing written |
| 3 | Data missing, unreadable or inconsistent; the message names the token and path |
| 4 | Registration rejected: fewer than 100 points, no correspondences, invalid transform, fitness below 0.25 or RMSE above 0.8 m |
| 5 | The sensor left the map; increase `mapping.size_m` |
| 130 | Interrupted |

The default map reaches 50 m in each direction, which a car at 10 m/s leaves after
about 100 sweeps.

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
- Repeated runs on one machine agree to within 1e-9 in every pose entry in the test
  suite. Other machines or library versions may differ slightly.

## Development

```bash
pytest
ruff check . && ruff format --check .
```

See [docs/verification.md](docs/verification.md) for what is checked and
[STATUS.md](STATUS.md) for the progress log.
