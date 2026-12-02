# Inference

`bbf.inference`: `loop.infer` runs the outer loop, `gauss_newton` the inner ascent, `laplace` the posterior standard deviations; `objective` holds the log posterior and its gradient, `ggn` its Gauss–Newton curvature, `jacobian` the sparse per-ping Jacobians, `init` the mesh and the first-echo start, `calibrate` the refit of the spike parameters and the gain prior.

The trajectory is an input, not a set of variables. The unknowns are the vertex depths, the constant trend and, integrated out, one gain per ping side.

Each round, at the current depths, the loop labels the range blocks lit or dark against the water column's floor, refits the sonar's noise parameters, assigns the scored bins to ground cells and visits for the ratio match, and then ascends the log posterior by Gauss–Newton with a coarse 8 m step every other iteration. The intensity likelihood is tempered by a schedule rising to one over the rounds. A Laplace approximation at the mode supplies the covariance.

The start is the Matérn field's conditional mean given the first-echo depths under the tracks.
