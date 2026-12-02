# Prior

`bbf.prior`: `mass`, `stiffness` and `precision` assemble the sparse SPDE matrices on a `Mesh`; `Prior` holds the trend and depth factors with `log_density`, `grad` and `joint_precision`; `sample` draws from it.

The vertex depths are a constant trend plus a Matérn field in the hat basis (Lindgren, Rue and Lindström, 2011). On top, a heavy-tailed (Student-t) factor on each face's gradient, measured from a coarse surface refitted each round, penalizes roughness below that scale and leaves banks to the Matérn field. It applies only on faces under a scored bin, so unseen seabed stays uncertain.
