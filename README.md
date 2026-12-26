# LiDAR odometry and occupancy mapping

![Map growing as the vehicle drives, next to the front camera](docs/images/scene-0916_mapping.gif)

Estimates a vehicle's motion from consecutive LiDAR scans and builds a 2D occupancy grid
map from those estimates, on real driving data from [nuScenes](https://www.nuscenes.org/).

- **Odometry:** ICP (Open3D) aligns each scan to a local map of earlier scans.
- **Mapping:** occupancy grid with log-odds updates along Bresenham rays.
- **Evaluation:** against reference poses that the estimator never sees.

## Results

**From smeared to sharp in two steps.** Leaving ground points out of ICP fixes the
distance, and aligning to a local map instead of the previous scan removes most of the
drift.

![Three maps side by side: scan to scan with all points, without ground points, and scan to local map](docs/images/scene-0916_comparison.gif)

Final horizontal position error over each full scene (about 20 s) of nuScenes `v1.0-mini`:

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

**Why leave out the ground?** Each LiDAR beam draws a ring on the ground that travels with
the sensor, so the rings look the same in every scan. ICP matches ring to ring and
underestimates the motion by 16 to 44%, while its fitness score stays near perfect.

**Why a local map?** Scan-to-scan ICP keeps every small alignment error. Matching against
all points seen within 50 m ties each scan to the same walls for as long as they are
nearby, so errors build up far more slowly.

All 399 scans of one scene, placed with the estimated trajectory and coloured by height.
The orange arc is the trail of a moving bus.

![Bird's-eye view coloured by height](docs/images/scene-0916_birds_eye.png)

## Installation

Tested with Python 3.10 on Linux.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Usage

Try it without any data, on a generated scene:

```bash
lidar-mapping synthetic --output runs/synthetic
```

For nuScenes, download `v1.0-mini` from the
[nuScenes website](https://www.nuscenes.org/nuscenes#download) and extract it to
`datasets/nuscenes`. Then run one scene, or draw the figures shown above:

```bash
lidar-mapping nuscenes --data-root datasets/nuscenes --scene scene-0916 \
    --set mapping.size_m=240 --output runs/scene-0916

lidar-mapping showcase --data-root datasets/nuscenes --scene scene-0916 \
    --set mapping.size_m=240 --output runs/showcase
```

Each run saves the map, trajectory, plots and metrics to the output folder. All settings
are listed in [config.py](src/lidar_mapping/config.py) and can be changed with `--set` or
a YAML file. The files in [configs/](configs) reproduce methods 1 and 2 from the table.

## How it works

1. **Preprocess:** filter by range, move points into the vehicle frame, downsample.
2. **Estimate motion:** align the scan to the local map with ICP, check the result, and
   add the motion to the trajectory.
3. **Update the map:** trace a ray to the nearest obstacle in each direction. Cells along
   the ray become more likely free, and the cell at its end more likely occupied.

## Limitations

- Drift is slowed, not eliminated: there is no loop closure.
- Moving objects leave trails, because the map assumes a static world.
- Obstacles are points 0.3 to 2.5 m above a flat ground, so low kerbs are missed and
  steep roads can appear as obstacles.
- Height is not verified, because nuScenes reference poses always have z = 0. The
  estimated height drifts on longer drives, which barely affects the 2D map.

## Credits

Figures and results are derived from the [nuScenes dataset](https://www.nuscenes.org/) by
Motional ([terms of use](https://www.nuscenes.org/terms-of-use)), which is not included
here. The code is available under the [MIT License](LICENSE).
