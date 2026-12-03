# Porting `bbf` to GTSAM

Branch `gt-sam`, started from `main` at `a762542`, fast-forwarded 2026-11-26 to Ola's `inference` at `b9e20a4`
("Add far edge, bowl trend, Student-t slope prior"), which contains `main` and `match-factor`. Branch
`gt-sam-main` (2026-11-27): `gt-sam` rebased onto Ola's `main` at `fa29f74` ("Reassign ratio visits after
every accepted step"), which adds the ratio match on ring cells, the coarse depth step and the slope factor on
seen faces; `origin/continuation` and `origin/diagnostics` are left out as unmerged experiments.
Status on `gt-sam`: every factor of Ola's method then is a GTSAM factor (prior with bowl trend and slope factor,
on all or on the seen faces, reflectivity prior, ping factor with the shadow term and the shared field,
first-return, horizon, and one factor per matched cell of the ratio match), and Ola's inner Gauss-Newton
loop (with his coarse step and per-step reassignment) and Laplace step run on the GTSAM graph
(`bbf_gtsam/gauss_newton.py`, the graph in `bbf_gtsam/posterior.py`).
39 tests in `tests_gtsam/` pass; inside Ola's full `infer` outer loop on his synthetic scene, with all
those switches on, the GTSAM driver gives his result to 1e-13 (see "Order of work", 4 and 5). The paper's
navigation term (eq. consider_covariance, `bbf_gtsam/navigation.py`), which Ola's code does not have, is
built on the same graph: each factor's rows in the poses (`bbf_gtsam/pose_rows.py`), C, and the per-key
standard deviation of the term; checked against finite differences of Ola's render, first-return range and
exact gradient (the horizon factor since `gtsam_slopec`), not yet run on survey data. Not ported: free sonar
parameters `psi`, poses as graph variables (the joint estimate is not specified in the paper yet).
Nothing here replaces `bbf/`; the port calls it.

Branch `gtsam_slopec` (2026-12-02): `gt-sam` merged onto `orientation`, the reduction of `bbf` to the twin3slopec
model (ratio match on ring cells, Student-t slope factor on the seen faces about a coarse surface, model error and
roughness on the ping factor, first-return and horizon factors, coarse ladder). The reflectivity field, free sonar
parameters, the dark-block shadow rows, `hold_depths`, the S/S0 row rescale and the bowl trend are gone from `bbf`,
so from the port too. `loop.infer` takes the driver (`gn=`, `lap=`) and `scripts/infer.py --gtsam` passes the
port's. gtsam comes from the flake (`nix develop`).

## Goal and ground rules

* GTSAM owns the factor graph: the variables, the factors, the sparse linear algebra (elimination,
  Bayes tree, marginals). The factors are the paper's and Ola's, unchanged.
* The estimator stays Ola's: the outer loop (labels, visibility, first echoes, theta calibration,
  frozen Jacobians) and the inner damped Gauss-Newton with a line search on the exact log posterior
  `ell`, the per-vertex step limit `D_MAX_STEP` and the
  Laplace approximation at the mode. GTSAM supplies the linear system and its solve, not a
  different optimizer.
* Every GTSAM factor is tested against the numbers of Ola's numpy/JAX code: its whitened residual,
  and the Hessian and gradient its linearization gives, against `Prior`, `ggn.assemble` and
  `objective.value_and_grad`.

## Variables (keys)

| Symbol | GTSAM key | Type | Count | Ola's name |
|---|---|---|---|---|
| vertex depth `d_i` | `d(i)` | `Vector1` | n | `d` |
| planar trend `beta` | `b(0)` | `Vector3` (or `Vector1` for a constant mean) | 1 | `beta` |
| log gain per ping-side `u_tc = log kappa_tc` | `u(2t + c)` | `Vector1` | 2 per ping | `u_hat` (augmented GGN) |
| ping pose `x_t` (SLAM story) | `x(t)` | `Pose3`, or first Ola's 6-vector | 1 per ping, or per keyframe | `poses` |

One scalar key per vertex, not one vector key for the whole mesh: GTSAM stores each factor's
Jacobian densely over its keys, so a single key for all depths would make every factor dense in n.
`u` stays a variable, as in `ggn.py`: eliminating it inside each ping factor gives the same step and
marginal but couples every vertex a ping-side sees. After each accepted step `u` is reset to the
inner-Newton mode `u_hat`, as Ola's loop does.

Poses: the present code holds them fixed (the paper's sensitivity `J = H^{-1} C`, `Sigma_x`). In the
SLAM story with simulated drift they become keys: a `PriorFactorPose3` (or GPS) on the first,
`BetweenFactorPose3` from the drifted odometry between consecutive pings or keyframes, and the ping,
first-return and horizon factors gain a pose column. JAX already differentiates the render in the
pose (`log_ping_factor` is "differentiable in d and the pose"): the pose Jacobian is a `jacfwd` with
six tangents per ping-side, mapped to Pose3's local coordinates through the retraction. The mixed
block `C` of the paper is then the d-x block of the joint system, and the "consider" covariance
`H^{-1} + J Sigma_x J^T` becomes the joint marginal of `d` from the Bayes tree.

## Factor map

| Ola (`bbf/`) | GTSAM factor (`bbf_gtsam/`) | Keys | Rows |
|---|---|---|---|
| `prior.spde.Prior`: `log p(beta)` | `PriorFactorVector` (`mu_beta`, `Sigma_beta`) | `b` | 3 |
| `prior.spde.Prior`: `log p(d \| beta)`, `Lambda` | `prior_graph` / `spde_factors` (CustomFactor, linear), see below | one-ring of `d(i)` + `b` | 1 per vertex (alpha 2) / 3 per triangle (alpha 3) |
| `prior.spde.Prior` slope factor (`slope`, `slope_nu`, `slope_faces`, `slope_mean`) | `SlopeFactor` (CustomFactor, one per face that carries it, weighted by its entry of Ola's `Prior.face_mask`; Student-t reweighted at the point it is evaluated, as `Prior.at`, on the gradient of `u - slope_mean`) | the face's 3 `d(i)` + `b` | 2 per face |
| `objective.data_term` + `objective.render` + `inference.jacobian` + `ggn.ping_weights` | `PingFactor` (CustomFactor, one per ping, both sides; Ola's data term evaluated once per point for all pings, `PingContext.data_term_at`) | `d` under the ping-side's footprint, `u(tc)`; later `x(t)` | 1 per scored bin + 1 for `u`'s prior |
| `ping.first_return.first_return_term` | `DepthRowsFactor` built by `first_return_graph` (one per ping, both sides) | `d` of the pruned rows, later `x(t)` | 1 per ping-side with an echo |
| `ping.horizon.horizon_term` | `DepthRowsFactor` built by `horizon_graph` (one per ping, both sides) | `d` of the pruned rows (own and crest triangles), later `x(t)` | 1 per scored block |
| `match.ratio` (`Problem.ratio`): `log_ratio_match` in the data term, `fisher_rows` in `ggn.assemble` | `CellFactor` (`bbf_gtsam/ratio_match.py`, one per matched cell, square or ring): rows `sqrt(tau) diag(sqrt k)(I - 1 w^T) d eta / d d`, `w = k/K`, the square root of the cell's Fisher information `diag(k) - k k^T / K`, built from Ola's `fisher_rows` as `A - diag(sqrt(k/K)) B[cell]`; residuals `-sqrt(tau) s_v / sqrt(k_v)` with `s_v` from Ola's `log_ratio_match` by JAX; matched bins out of the `PingFactor`s (`Problem.uses`) | `d` under the visits' bins | 1 per visit |
| `match.cells` | stays a diagnostic outside the graph | | |
| `inference.loop.jacobians` (J at the start, retaken after every step by `relin`) | `bbf_gtsam/jacobians.py`: the `Jacobians` type, a ping's two sides stacked (`ping_jacobian`), all bins stacked (`stacked_jacobian`), shared by the ping and cell factors | | |
| `inference.loop.infer` (labels, valid, `scored_blocks`, `measured_floor`, `calibrate`, `scored_faces`, `slope_mean`) | stays in numpy/JAX; takes the driver as `gn=`, `lap=` | | |
| `inference.gauss_newton` | `bbf_gtsam.gauss_newton.gauss_newton`: his step logic, graph rebuilt and linearized each step, solved by GTSAM | | |
| `inference.laplace` | `bbf_gtsam.laplace.laplace`: `gtsam.Marginals` (exact `[H^{-1}]_ii` from the Bayes tree), and `H` in Ola's layout with `free`, as his | | |

### Non-Gaussian factors in a least-squares library

GTSAM's factors are whitened residuals `r(x)` with error `0.5 ||r||^2`, linearized to `J dx = -r`.
The ping, first-return and horizon factors are not least squares (gamma mixture with a Laplace-
marginalized gain, a Gaussian mixture, a Bernoulli label), and Ola's step uses their generalized
Gauss-Newton curvature `G^T W G` with the exact gradient `g`. Each factor therefore returns
pseudo-residuals that reproduce exactly that linear system:

* rows `A = W^{1/2} G` (one per bin, echo or block, with its Fisher weight `W` from Ola's code), so
  `A^T A = G^T W G`;
* residual `r = -s / W^{1/2}`, with `s` the derivative of the factor's log-likelihood in the row's
  scalar prediction, so `-A^T r = G^T s = g`.

For a ping-side, the prediction of bin b is `log I_b`, `G_b = (a_b J_b, c_b)` over (`d`, `u`)
(`ggn.py`), and `s_b = (dF/dS)_b / a_b` with `dF/dS` from Ola's `jax.grad` of the Laplace-marginal
data term. One more row, `1/std` on `u`, carries `u`'s prior, with the residual that makes the
gradient in `u` zero (it sits at its mode). Bins outside `use` or with `y <= 0` have `W = 0` and
`dF/dS = 0` and are dropped.

`0.5 ||r||^2` is then not `-ell`. That is why the line search stays on Ola's exact `ell`
(`objective.value`), not on GTSAM's `graph.error`. A C++ port can do better: a `NonlinearFactor`
subclass whose `error()` returns `-log p` and whose `linearize()` returns the `HessianFactor`
`(G^T W G, g)`; Python bindings only expose `CustomFactor`, so that waits for the C++ step.

The first-return and horizon factors are the same construction (`bbf_gtsam/depth_rows.py`). Three things
the rows cannot carry are handed to the driver as a per-vertex gradient `remainder`, which it puts
into the right-hand side of each key's damping row (`rem_k / sqrt(lambda D_k)`: gradient `rem_k`,
no curvature, no fill), so the step is Ola's exactly:

* the entries Ola prunes from the first-return and horizon GGN rows (`row_tol`) but keeps in the gradient;
* the ping factor's frozen Jacobian: its rows give `J_frozen^T dF/dS`, Ola steps on the exact
  reverse-mode gradient (`objective.data_vjp`), and after the first step they differ by up to 100%;
* rows with next to no Fisher weight but a gradient (a bin the spike component explains): their
  pseudo-residual runs to 1e75 and drowns the system in rounding, so it is capped (`MAX_RESIDUAL`)
  and the row keeps its curvature with residual 0.

## The SPDE/GMRF prior as factors (Ola's question)

**Which SPDE order `bbf` builds (read from the code, not assumed).** `K = kappa^2 C + S`, `C`
diagonal (lumped), `kappa^2 = 8 nu / rho^2`, `nu = alpha - 1`:

| alpha | precision | in `bbf`? |
|---|---|---|
| 1 | `tau^2 K` | no (`precision` raises for alpha not in {2, 3}; in 2D nu = 0 is degenerate) |
| 2 | `tau^2 K C^{-1} K` | **yes, the default** (`precision(..., alpha=2)`, `Prior.alpha = 2`); the only order on `origin/match-factor` (`fbcbea3`, no `alpha` argument) and the paper's `eq:gmrf_precision` |
| 3 | `tau^2 K C^{-1} K C^{-1} K` | optional on `main` since "Add constant-mean and alpha = 3 options to the prior" (`Prior(alpha=3)`) |

So the depth prior to port is alpha = 2, with alpha = 3 as Ola's option. Every form below says which
alpha it assumes.

The prior term is `0.5 (d - X beta)^T Lambda (d - X beta)`. Three ways to put it into a factor graph:

**(a) One whitened linear factor on all depths, `Lambda = L L^T` (CHOLMOD); any alpha.** Residual
`L^T P (d - X beta)` as one factor on all n keys plus `b`. Exact, but GTSAM stores a factor's Jacobian
as a dense block over its keys: n^2 entries, and one clique of all n depths in elimination. Not usable
beyond small meshes. Splitting `L^T` into one factor per row makes it sparse again, but each row has
the fill-in of the Cholesky factor (it depends on the fill-reducing ordering CHOLMOD picked, which
GTSAM will then reorder anyway), and the factorization has to be redone whenever rho or sigma change.

**(b) Per-element (triangle) blocks; exact for alpha = 1 only.** The FEM matrices are sums over triangles, `C = sum_e C_e`,
`S = sum_e S_e`, so `K = sum_e K_e` with each `K_e` 3x3 and positive definite. That makes exact
3-vertex factors for a precision proportional to `K` (alpha = 1), but `Lambda` is a product,
`K C^{-1} K`, and is not a sum of per-triangle terms: it couples second neighbors across triangles.
Per-element blocks alone cannot give alpha = 2.

**(c) Per-vertex rows of the SPDE's own square root; alpha = 2 (implemented, `bbf`'s default).** The SPDE gives a sparse square
root without any factorization:

    Lambda = R^T R,   R = tau C^{-1/2} K.

Row i of `R` is nonzero on vertex i and its six neighbors, so the prior is n factors of one row each,

    r_i = tau C_ii^{-1/2} K_{i, N(i)} (d_{N(i)} - X_{N(i)} beta),

on at most seven depth keys plus `b`. Exact (`sum_i r_i^2 = (d - X beta)^T Lambda (d - X beta)`),
as sparse as `Lambda` allows (the Hessian it produces has `Lambda`'s pattern: vertex, 6 neighbors,
12 second neighbors), independent of any ordering, and the rows are closed-form in rho and sigma
(through kappa^2 and tau), so the hyperparameters could become keys later. `beta` enters every row,
so `b` is a dense column of three: GTSAM's COLAMD-constrained-last ordering puts it at the root.

**(b)+(c) for alpha = 3 (implemented)** (`Lambda = tau^2 K C^{-1} K C^{-1} K`, an odd power, no square root of the form above)
combines (b) and (c): with `B = C^{-1/2} K` and `M = C^{-1/2} K C^{-1/2} = sum_e D_e K_e D_e`
(`D_e` the global `C^{-1/2}` at the triangle's vertices),

    Lambda = tau^2 B^T M B = tau^2 sum_e (B_e z)^T (D_e K_e D_e) (B_e z),

so each triangle gives three rows `tau U_e B_e (d - X beta)` with `U_e^T U_e = D_e K_e D_e` (3x3
Cholesky), on the union of its three vertices' one-rings (12 depths). Also exact and sparse.

Comparison (alpha = 2 unless noted):

| | (a) one factor, `L L^T` | (a') rows of `L^T` | (b) per element | (c) rows of `tau C^{-1/2} K` |
|---|---|---|---|---|
| exact | yes | yes | only alpha = 1 (`Lambda ~ K`) | yes; alpha = 3 via (b)+(c) |
| factors | 1 | n | m triangles | n (alpha 2), m (alpha 3) |
| keys per factor | n + 1 | fill-in of `L` | 3 | 7 + 1 (alpha 2), 12 + 1 (alpha 3) |
| GTSAM storage | dense n x n | nnz(L) | 9 m | 7 n |
| needs a factorization | yes | yes | no | no |
| differentiable in rho, sigma | through the factorization | through the factorization | closed form | closed form |

`beta`'s own prior is a `PriorFactorVector`.

Test (`tests_gtsam/test_gtsam_prior.py`): on Ola's small meshes, the linearized graph's Hessian equals
`Prior.joint_precision()` (alpha 2 and 3, planar and constant trend), its information vector equals
`Prior.grad`, and `graph.error` equals `-Prior.log_density`.

## Inference with GTSAM

Per inner Gauss-Newton step (`bbf_gtsam/gauss_newton.py`, Ola's `gauss_newton` in logic, his step
limits imported from his module):

1. The graph is built at the current point (`posterior.posterior_graph`; the ping factors on the current
   J (Ola's `relin` retakes it after every accepted step), the Student-t slope reweighted there, the log-gain modes `u_hat` warm from his last evaluation)
   and linearized. `linear_system` reads the whitened `(A, b)` back (`sparseJacobian_`) for what the
   step logic needs besides the solve: `diag(H)`, the gradient, and `H delta` for the predicted gain.
2. Damping: one diagonal `JacobianFactor` per key, `sqrt(lambda D_k)` with Ola's `D` (his floors from
   the step limits and the median curvature the data reach), right-hand side carrying the remainder.
3. Solve: `optimize()` (multifrontal Cholesky).
4. Ola's step-limit loop, acceptance on `objective.value`, and lambda following the gain ratio. With
   `coarse` (one spacing or a ladder taken in turn), every other iteration first tries his coarse step: his `coarse_step` on the linearized
   `H` and gradient permuted into his layout (`Q^T H Q` couples whole patches of seabed: a dense
   reduced system, his CHOLMOD solve, not a factor graph), his cap by a quantile of `|dd|`, clip and
   halving. With `reassign`, after every accepted step his new ratio assignment at the trial's render,
   and his compiled data terms rebound to it (`DataTerm.rebind`), which the graph then evaluates with
   (`PingContext.term`) instead of compiling its own.
5. The graph's data term at a point starts its log-gain modes where Ola's evaluation there started
   (`LinearizationPoint.u_start`: the previous point's modes, none at the start), not at the modes he ended
   with: his warm evaluation takes only a few Newton steps, and on a multimodal ping-side the other
   start lands on another mode (seen on the two-pass test: a 2x gradient at one vertex, no ascent).

Laplace variances: `gtsam.Marginals(graph, values)` at the mode gives `[H^{-1}]_ii` for every key
exactly (and joint blocks, e.g. depth with pose for the SLAM story), where Ola's `laplace` estimates
it by Rao-Blackwellized Monte Carlo. Per-key `marginalCovariance` calls are fine on the test meshes;
on 1e5 vertices that wants a check.

## Order of work

1. Prior factor (`bbf_gtsam/prior.py`). **Done**: error, Hessian and information vector equal Ola's
   (`tests_gtsam/test_gtsam_prior.py`).
2. Ping factor (`bbf_gtsam/ping.py`, `PingFactor`, one per ping, both sides, so it is Ola's
   `log_ping_factor` rather than one factor per side). **Done**: on Ola's two-pass synthetic problem
   (level pings, dark-block shadow term on, with and without `xi`) the linearized GTSAM graph (prior +
   reflectivity prior + ping factors) has Ola's `ggn.assemble` H and his `value_and_grad` gradient in
   the `ggn.layout` order, and the GTSAM step equals his solve (`tests_gtsam/test_gtsam_ping.py`).
   The factor's rows carry `J_frozen^T dF/dS`; the rest of Ola's exact gradient goes out as
   `PingFactor.remainder` (see above). It calls Ola's `objective.data_term` itself, so his switches
   (`temper`, `mode_grid`, `shadow_stop`, `shadow_gain`, `kappa_offset`, warm modes) are his code, not
   a copy. `bbf` needs `jax_enable_x64` (Ola's `tests/conftest.py` sets it; float32 breaks the shadow
   rows), so any driver must set it too.
3. **Done**: first-return and horizon factors (`bbf_gtsam/first_return.py`, `horizon.py` on
   `depth_rows.py`): each ping's factor is `first_return_term` / `horizon_term` on that ping alone, with
   the per-row scores they return under `scores=True`; H, gradient (rows plus remainder) and value equal
   the whole-problem terms (`tests_gtsam/test_gtsam_depth_factors.py`). Prior with `bowl_design` and the slope factor, Gaussian
   and Student-t: `tests_gtsam/test_gtsam_prior.py`.
4. **Done**: GN driver and Laplace (`bbf_gtsam/gauss_newton.py`, `bbf_gtsam/laplace.py`). The port uses
   only public names of `bbf` (see "Changes to `bbf` on this branch"). On Ola's two-pass problem, with the
   field, and with first return + horizon + Student-t slope, four GN steps give his `ell`, lambda and
   point (rtol 1e-8 / atol 1e-6), also with `hold_depths`; the marginals equal `diag(inv(H))` of his
   `ggn.assemble` to 1e-6 (`tests_gtsam/test_gtsam_gauss_newton.py`). End to end: his `infer` (2 rounds,
   field fit at the start depths, relinearization, labels, first echoes, scored blocks) on the scene of
   `tests/test_inference_loop.py` with all those switches, his GN swapped for this one: same 10 GN
   entries, `ell` to 7e-16, depths and field to 3e-13; 78 s against his 37 s (95 s against 39 s on an earlier run)
   (`journal/scripts/gtsam_infer_e2e.py` in the main checkout). Free `psi` raises `NotImplementedError`.
   Where the extra time goes, measured with cProfile on that run (`journal/scripts/gtsam_infer_profile.py`,
   122 s under the profiler): rebuilding the prior graph every step, which is constant apart from the
   slope weights its factors already reweight themselves, takes about 30 s (68k `SlopeFactor`s and the
   SPDE rows in Python); evaluating Ola's data term a second time at the build point, which his
   `value_and_grad` has just done, 13 s; the per-ping exact-gradient VJPs for the remainders 5 s; and the
   first-return and horizon rows ping by ping 5 s. GTSAM's own linearization and solve are not among
   the large items.
5. **Done** (`gt-sam-main`): Ola's `main` at `fa29f74`. Ratio match (`bbf_gtsam/ratio_match.py`, `CellFactor`):
   at the start of the ratio problem (ring and square cells, held gains and shapes, model error 0.3, temper
   0.5) the graph's H equals `ggn.assemble` with the ratio rows and its gradient his `value_and_grad`; the
   match remainder is rounding at the point J is taken; four GN steps give his `ell`, lambda and point
   plain, with the coarse step, and with the visits reassigned every step; the marginals equal
   `diag(inv(H))` (`tests_gtsam/test_gtsam_match.py`). Slope factor on seen faces and the field's mean:
   `tests_gtsam/test_gtsam_prior.py`. End to end: his `infer` (2 rounds) on the scene of `tests/test_inference_loop.py` with the ratio match on ring
   cells, visits reassigned every step, the coarse step (4 m), first return, horizon and the Student-t slope on seen
   faces, his GN swapped for this one: same 10 GN entries, `ell` to 2.3e-16, depths to 4.3e-14 m, the same last
   assignment (231 cells, 462 visits); 51 s against his 41 s
   (`journal/scripts/gtsam_infer_ratio_e2e.py`).
6. **Done** (`gtsam_slopec`, 2026-12-02): onto Ola's twin3slopec reduction (`orientation`, `27e52c5`). Removed
   with the features `bbf` dropped: the `r(i)` keys and field prior, the dark-block shadow rows, `hold_depths` and
   `solve_moving`, the S/S0 rescale, free `psi`, the bowl test. Followed: `SlopeFactor` on `u - slope_mean`
   (Student-t only, as Ola's), the coarse ladder, `relin(d)` after every step, `laplace` returning `H` and `free`,
   the driver hook in `loop.infer`. Tests on the slopec settings (`gtsam_scene.slopec_problem`: model error 0.5 and
   roughness 0.1 on the ping factor, Student-t slope 0.4 on the scored faces about the 8 m surface, first return,
   horizon, ring cells with model error 0.5 and at least 3 bins a visit, reassigned every step, the 8/4 m ladder,
   temper 0.3): four GN steps give Ola's `ell` (1e-8), lambda (1e-12) and point (1e-6); the Laplace `H` is his and
   the marginals `diag(inv(H))`; one round of `loop.infer` with `gn=`, `lap=` the port's gives his steps
   (`tests_gtsam/test_gtsam_infer.py`). The navigation term now takes the horizon factor
   (`pose_rows.horizon_pose_rows`: `sqrt(W_j) dm_j/dx`, forward mode through Ola's compiled margins,
   `horizon.margin_function`, with each sample's triangle and crest held as in his depth rows): its rows equal
   central differences of his margins, its part of C equals `-A^T W dm/dx` from his `horizon_term`, and the
   covariance runs on the full slopec problem (`tests_gtsam/test_gtsam_navigation.py`). The margins have kinks
   where a sample changes triangle or crest; a 1e-4 m difference straddled one, so those checks step 1e-5 m. The
   first return's part of C is checked the same way, the cells' part by the noise-free derivative test with the ring
   cells (over the six pose columns together: per column the GGN's dropped terms weigh too much to tell a flipped
   or missing part apart), and `navigation_covariance` against `mode_sensitivity`. The driver's rejection,
   non-finite and coarse-halving branches are held to Ola's by spoiling trials the same way in both
   (`test_iterates_are_ola_iterates_through_rejections`; changing the rejection factor 4 to 5 fails it).
7. Pose keys and odometry factors with simulated drift; the pose columns of each data factor.
8. C++ factors where Python callbacks dominate (ping factor first), with `error() = -log p`.

## Environment

The flake (`flake.nix`) provides everything: `gtsam` 4.3.0 is not in nixpkgs, so the flake installs the PyPI
wheel for its Python (3.14) and patches its ELF files (`autoPatchelfHook`); the wheel is x86_64 Linux and cp314
only, and the flake refuses with a message elsewhere or when nixpkgs' `python3` moves on. scikit-sparse is built
against nixpkgs' SuiteSparse. Outside the flake gtsam is an optional extra (`pip install .[gtsam]`, in `dev` too);
`bbf` does not need it, and `scripts/infer.py` imports the port only with `--gtsam`. Run `nix develop -c python -m pytest`: `tests_gtsam` is in the pytest `testpaths` with
`tests`, and the whole suite runs in under five minutes on four workers with a warm compilation cache.

## Changes to `bbf` on this branch

Small and additive, so Ola can take them; his suite passes with them. Existing callers are unchanged.

| File | Function | Change |
|---|---|---|
| `bbf/ping/first_return.py` | `first_return_term` | `scores=False` keyword: with it, also returns each row's `d log p / d r~` |
| `bbf/ping/first_return.py` | `FirstReturn.r_max_fixed` (new field) | optional `r_max` override, so a slice of the problem keeps the problem's outlier density |
| `bbf/ping/horizon.py` | `horizon_term` | `scores=False` keyword: with it, also returns each row's `d log p / d m_j` |
| `bbf/prior/spde.py` | `tau2` (new) | public alias of `_tau2` |
| `bbf/prior/spde.py` | `Prior.grad_rows` (new) | public property for `_grad_rows` |
| `bbf/prior/spde.py` | `slope_weight` (new) | the Student-t slope factor's IRLS weight of one face, out of `Prior._slope_weights`, which calls it (since `slope_faces`, `_slope_weights` returns every face's) |
| `bbf/inference/ggn.py` | `ratio_means_dI_dS` (new) | the ratio match's per-bin means and their derivatives in `S`, out of `assemble`, which calls it |
| `bbf/inference/objective.py` | `ratio_gains_used` (new) | the gains the ratio match uses at a render (the held ones, else their modes), out of `value_and_grad`, which calls it |
| `bbf/inference/gauss_newton.py` | `cap_coarse_step`, `halve_until_ascent`, `COARSE_TRIES` (new) | the coarse step's quantile cap and clip, and its halving until `ell` rises, out of `gauss_newton`, which calls them |
| `bbf/prior/spde.py` | `Prior.face_mask` (new) | public alias of `_face_mask` |
| `bbf/inference/objective.py` | `pose_jacobians` (new) | each ping's render in its own pose, `dS/dx` per pass (n, 2, B, 6), in forward mode; for the navigation term (`bbf_gtsam/navigation.py`) |
| `bbf/ping/horizon.py` | `margin_function` (new), `horizon_term` overloads | the compiled margins as a JAX function of d and the poses, out of `margins`, which calls it (for the horizon rows in the pose); typed returns per `rows`/`scores` |
| `bbf/ping/first_return.py` | `first_return_term` overloads | typed returns per `scores` |
| `bbf/inference/objective.py` | `_horizon_value` (new) | the horizon value alone, out of `_horizon` |
| `bbf/inference/loop.py` | `infer` | `gn=`, `lap=` keywords: the inner loop and the Laplace step, Ola's by default |
