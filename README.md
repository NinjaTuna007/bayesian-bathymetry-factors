# Bayesian bathymetry factors

Public placeholder for the implementation of *Bayesian Bathymetry Factors from Side-scan Sonar* (manuscript in preparation).

The manuscript is not in this repository. This tree follows the pieces the paper specifies.

Side-scan sonar records intensity against slant range. The elevation of each echo is not in the reading. The method puts a depth on every vertex of a triangle mesh and scores those depths with three factors:

| Factor | What it scores |
|---|---|
| Prior | Vertex depths, jointly, as a Gaussian Markov random field with a constant trend, and a heavy-tailed slope factor |
| Ping | Port and starboard intensities of one transmission, against the intensities the mesh predicts; lit/dark labels by line of sight; the first echo |
| Match | Ratios of measured to predicted intensity between passes over the same ground cell, with its reflectivity integrated out |

Poses stay outside the graph. Navigation uncertainty is accounted for after the depths are fit, rather than by adding the poses as variables.

## Layout

| Path | Holds |
|---|---|
| [`bbf/mesh/`](bbf/mesh/README.md) | Survey mesh, hat functions, depth interpolation |
| [`bbf/prior/`](bbf/prior/README.md) | Trend prior and the Matérn precision on the vertices |
| [`bbf/ping/`](bbf/ping/README.md) | Ray geometry, predicted intensity, gamma mixture, ping, horizon and first-return factors |
| [`bbf/match/`](bbf/match/README.md) | Ratio match between passes on ground cells |
| [`bbf/inference/`](bbf/inference/README.md) | Outer loop, Gauss–Newton, Laplace fit |
| [`bbf/io/`](bbf/io/README.md) | Passes read from the bags, depths saved |

## Data

Set `SSS_DATA` to the directory holding the `rosbag2_*` survey bags, e.g. in an untracked `.env`:

    SSS_DATA=/path/to/bags

`.envrc` loads it under direnv. Without direnv, export it yourself.

## Scripts

| Script | Does |
|---|---|
| `scripts/legs.py` | Passes from the bags |
| `scripts/beam_response.py` | Measured beam correction |
| `scripts/infer.py` | The fit |
| `scripts/make_twin.py` | A synthetic twin of the passes from a known seabed |
| `scripts/twin_eval.py`, `twin_slope_map.py` | Scores and maps of a fit against the twin's truth or the 3DSS |
| `scripts/reference_3dss.py`, `slope_eval.py`, `joint_nees.py` | The 3DSS reference and the paper's scores |
| `article_fig_scripts/` | Paper figures |
