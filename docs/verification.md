# Verification

`AGENTS.md` refers to `context/verification.md`, which was not present in the repository.
These checks were derived from `context/design.md` and `AGENTS.md` instead. If the original
turns up, compare it with this list.

## Automated checks

| Requirement | Test |
|---|---|
| Transform inverse, composition, quaternion convention, long chains stay rigid | `test_transforms.py` |
| Defaults equal the design values; bad values rejected; effective config reloads | `test_config.py` |
| Synthetic scans are deterministic and lie on the scene surfaces | `test_synthetic.py` |
| Sweeps followed in order, scene boundary, increasing timestamps, errors name token and path | `test_nuscenes_source.py` |
| Range limits, nonfinite points, voxel average, deterministic cap, separate mapping points | `test_preprocessing.py` |
| Known motions recovered with the right sign; composition order; every rejection rule | `test_odometry.py` |
| Bresenham equals the scalar algorithm in all directions | `test_occupancy.py` |
| Half-open cells, one update per cell and scan, hits win, clamping, clipping without false hits | `test_occupancy.py` |
| Map from true poses matches scene geometry | `test_occupancy.py` |
| Error metrics on trajectories with known errors | `test_evaluation.py` |
| All outputs written, repeatability, partial runs, exit codes, lazy reading | `test_cli.py` |
| Scans carry no reference pose; a global pose offset does not change the estimate | `test_cli.py` |

The dataset tests load a generated fixture in the nuScenes layout through the real devkit.
The fixture is not nuScenes data.

## Manual checks

| Check | Outcome |
|---|---|
| Lock file in a fresh clone and environment | 107 tests passed |
| Figures inspected by eye | Labels, axes and colours correct; walls straight with the ground filter |
| Peak memory at 50 and 200 scans | 275 and 277 MiB |
| Ground-ring bias on seeds 1 to 4 | Path ratio 0.62 to 0.68, or 0.94 to 1.05 with the filter |

## Open: nuScenes data

Not run, because no dataset was available. Once `v1.0-mini` is extracted:

1. Run 20 sweeps with the default configuration and check that `direction_agreement` in
   `run.json` is close to 1.
2. Run 100 sweeps with the default and with `configs/ground_filtered.yaml`. Compare
   `path_length_ratio` and `final_horizontal_error_m`.
3. Inspect the map for walls that are doubled or rotated.
4. Add the results to the README, labelled with version, scene and configuration.
