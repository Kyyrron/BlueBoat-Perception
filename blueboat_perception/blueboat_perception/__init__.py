"""BlueBoat-Perception: seabed images in, detections and image records out.

``blueboat_perception.core`` is ROS-free and deterministic (numpy and the
standard library only); ``ros/`` is the thin node, ``cli/`` the offline tool.
"""

# ROS isolation (2026-12-11): this module (and every process it starts) joins ROS on this PC only,
# whatever the shell that started it says.
import os as _os

_os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
for _var in ("ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY"):
    _os.environ.pop(_var, None)

__version__ = "0.1.0"
