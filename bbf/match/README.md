# Match factor

`bbf.match`: the ratio match between passes (`ratio`).

A pass is a consecutive stretch of the trajectory. Two passes overlap where their swaths cover the same ground. The scored bins are put in ground cells (the one-ring hexagons of the mesh's faces) and, per cell, in visits (one pass's consecutive pings). For cells seen in at least two visits, only the ratio of measured to predicted intensity between the visits is scored, with the cell's reflectivity integrated out. So a reflectivity explains only what the passes agree on, and the rest goes to the depths.

The gains and the visits' shapes are held through a round; the cells and visits are reassigned after every accepted Gauss–Newton step.
