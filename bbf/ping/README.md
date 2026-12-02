# Ping factor

`bbf.ping`: `Theta` holds the sonar parameters; `geometry` traces the seabed curve and echo of a pose on the mesh; `render.unit_intensity` bins it; `factor` scores it, with each ping side's gain integrated out by a Laplace approximation; `shadow` labels range blocks lit or dark; `horizon` scores those labels by line of sight; `first_return` ties the seabed under the track to the first echo. All in JAX, differentiable in the depths.

One transmission gives a port and a starboard return, each a vector of bin intensities. The mesh and the pose predict an intensity per bin from spreading, absorption, the beam pattern, the local incidence angle (facet law $\cos^2\varphi + s^2$) and the visibility. Measured intensity is a gamma mixture of speckle around the prediction, with a log-normal model error, and a brighter spike for fish, strong reflectors and ringing. The prediction also includes the receiver gain and the background noise.
