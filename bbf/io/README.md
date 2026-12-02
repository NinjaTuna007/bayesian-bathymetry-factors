# Input and output

`bbf.io`: `Pass` holds a pass of pings (poses, intensities, ping times, bin spacing); `bags` reads passes from the survey's ROS 2 bags (`scripts/legs.py` writes them to one file); `save_depths` and `load_depths` store a fit's depths and its extras.

The 3DSS bathymetry is not part of a pass, so inference cannot use it.
