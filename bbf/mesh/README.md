# Mesh

`bbf.mesh`: `build` makes an equilateral lattice `Mesh` over an east/north box plus a buffer; `locate`, `interpolate` and `face_gradient` evaluate it, in JAX so they differentiate in the depths and the location.

A triangle mesh over the survey area plus a buffer, so the prior does not set the boundary of the map. The depth at a point is the hat-function interpolation of the vertex depths, so only the triangle that contains the point contributes.
