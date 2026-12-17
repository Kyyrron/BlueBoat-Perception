"""Start BlueBoat-Perception.

    ros2 launch blueboat_perception perception_launch.py \
        [mode:=normal|dataset] [dataset_name:=<YYYY_MM_DD-HH_MM_SS>-<note>] \
        [world_dir:=<world folder>] [data_dir:=<root>] [use_sim_time:=true|false] \
        [detector:=yolo detector_model:=<weights.pt> merge:=greedy_nmm detector_device:=cuda:0 \
         map_min_confidence:=0.25 detector_input_level_offset_db:=-2.0 python:=<interpreter>]

* ``mode:=normal`` (default): the node only.
* ``mode:=dataset``: the node also writes a dataset. This file claims the
  dataset folder (``<root>/data/Dataset_data/<dataset_name>``, ``-2`` ...
  on a clash; a time-stamped name when none is given) and passes it to
  the node. When ``world_dir`` is set (a simulated personalized-world
  run) it also starts an **archival** ``ros2 bag record`` of the
  simulator ground truth into ``<dataset>/ground_truth_bag`` -- a separate
  process, from which ``blueboat-perception-offline --world
  --ground-truth-bag`` re-labels offline. In that same case the node
  itself subscribes to the two ground-truth topics, for the dataset labels
  only (``ros/ground_truth.py`` -> ``core/sim_labels.py``); detections and
  records never see them.

MCS starts this for Gazebo runs of a personalized world (the chosen
session mode) and for every real-robot launch (normal).

``use_sim_time`` (default false; MCS passes true for every simulated world
run, 2026-11-07): the node's label wait runs on /clock, and the
ground-truth bag records with ``--use-sim-time``, so its timeline is the
simulation's -- the same whether the run was slowed below real time (the
ray-cast sonar) or not.

**A trained detector** (2026-12-03). Every argument below is empty by default,
which leaves the value of ``config/perception.yaml`` (the dummy detector):

* ``detector`` (``yolo``), ``detector_model`` (the weights file; ``~`` is
  expanded), ``merge`` (``nms`` | ``greedy_nmm``), ``detector_device``
  (``cpu`` | ``cuda:0``);
* ``map_min_confidence``: the score from which a detection is published on
  ``/sss_ai/detections`` (the map and Belief); the records keep every one;
* ``detector_input_level_offset_db``: the level offset the model was trained
  with (its card); the node warns when the two differ;
* ``python``: the interpreter that runs the node, for a detector whose
  libraries (torch, ultralytics) are not in the system Python. Empty = the
  installed script's own interpreter. The interpreter must also see ROS
  (rclpy) and the node's other imports.
"""

# ROS isolation (2026-12-11): every process of this launch joins ROS on this PC only,
# whatever the shell that started it says.
import os as _os

_os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
for _var in ("ROS_STATIC_PEERS", "ROS_LOCALHOST_ONLY"):
    _os.environ.pop(_var, None)

import os
import time
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

GROUND_TRUTH_TOPICS = ["/side_scan_sonar/ground_truth/contacts",
                       "/side_scan_sonar/ground_truth/sensor"]
#: launch argument -> (node parameter, type); empty = not passed (the config's value)
DETECTOR_ARGS = {"detector": ("detector", str), "detector_model": ("detector_model", "path"),
                 "merge": ("merge", str), "detector_device": ("detector_device", str),
                 "map_min_confidence": ("map_min_confidence", float),
                 "detector_input_level_offset_db": ("detector_input_level_offset_db", float)}


def detector_params(values: dict) -> dict:
    """Node parameters from the detector launch arguments (``DETECTOR_ARGS``): only the
    non-empty ones, typed; a path has ``~`` expanded (``a:=~/x`` reaches us unexpanded).
    Module scope so the tests can call it without ROS."""
    out = {}
    for arg, (param, kind) in DETECTOR_ARGS.items():
        text = str(values.get(arg, "") or "").strip()
        if not text:
            continue
        if kind == "path":
            out[param] = os.path.expanduser(text)
        else:
            out[param] = kind(text)
    return out


def _setup(context):
    from blueboat_perception.core.dataroot import (claim_dir, data_root,
                                                   dataset_root, safe_name)
    mode = LaunchConfiguration("mode").perform(context).strip() or "normal"
    name = LaunchConfiguration("dataset_name").perform(context).strip()
    world_dir = LaunchConfiguration("world_dir").perform(context).strip()
    data_dir = LaunchConfiguration("data_dir").perform(context).strip()
    sim_time = (LaunchConfiguration("use_sim_time").perform(context).strip().lower()
                in ("1", "true", "yes"))
    params = {"mode": mode, "dataset_name": name, "world_dir": world_dir,
              "data_dir": data_dir, "use_sim_time": sim_time}
    # empty (default): the values of config/perception.yaml (dummy detector, offset 0.0)
    params.update(detector_params({a: LaunchConfiguration(a).perform(context)
                                   for a in DETECTOR_ARGS}))
    python = os.path.expanduser(LaunchConfiguration("python").perform(context).strip())
    if python and not os.path.isfile(python):
        raise RuntimeError(f"perception_launch: python:={python} is not a file")
    actions = []
    if mode == "dataset":
        if not name:
            name = time.strftime("%Y_%m_%d-%H_%M_%S") + "-dataset"
        d = claim_dir(dataset_root(data_root(data_dir)), safe_name(name))
        params["dataset_name"] = d.name
        params["dataset_path"] = str(d)
        actions.append(LogInfo(msg=f"[perception] dataset folder: {d}"))
        if world_dir:
            actions.append(ExecuteProcess(
                cmd=["ros2", "bag", "record", "-o", str(Path(d) / "ground_truth_bag"),
                     *(["--use-sim-time"] if sim_time else []),
                     "--topics", *GROUND_TRUTH_TOPICS],
                name="perception_ground_truth_recorder", output="screen"))
        else:
            actions.append(LogInfo(msg="[perception] no world_dir: not a simulated "
                                       "world run, no ground-truth recording"))
    config = str(Path(get_package_share_directory("blueboat_perception"))
                 / "config" / "perception.yaml")
    if python:
        actions.append(LogInfo(msg=f"[perception] node interpreter: {python}"))
    actions.append(Node(package="blueboat_perception", executable="perception_node",
                        name="perception", output="screen",
                        parameters=[config, params],
                        # `<python> <installed script> --ros-args ...` instead of the script's
                        # own first line (the system Python, which has no torch)
                        prefix=([python] if python else None)))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("mode", default_value="normal",
                              description="normal | dataset"),
        DeclareLaunchArgument("dataset_name", default_value="",
                              description="dataset folder name (dataset mode)"),
        DeclareLaunchArgument("world_dir", default_value="",
                              description="the simulated world folder (recorded in the "
                                          "dataset manifest; enables the ground-truth bag)"),
        DeclareLaunchArgument("use_sim_time", default_value="false",
                              description="true in a simulation graph: the label wait "
                                          "and the ground-truth bag on /clock"),
        DeclareLaunchArgument("detector_input_level_offset_db", default_value="",
                              description="dB added to the raw dB before fixed_gray: "
                                          "simulated data only (owner 2026-11-30: -2.0); "
                                          "empty = the config's 0.0 (real data)"),
        DeclareLaunchArgument("detector", default_value="",
                              description="dummy_center | yolo; empty = the config's "
                                          "(dummy_center)"),
        DeclareLaunchArgument("detector_model", default_value="",
                              description="weights file of the yolo detector (~ expanded)"),
        DeclareLaunchArgument("merge", default_value="",
                              description="nms | greedy_nmm (merging the overlapping tiles' "
                                          "boxes); empty = the config's (nms)"),
        DeclareLaunchArgument("detector_device", default_value="",
                              description="cpu | cuda:0; empty = the config's (cpu)"),
        DeclareLaunchArgument("map_min_confidence", default_value="",
                              description="score from which a detection goes on "
                                          "/sss_ai/detections; empty = the config's (0.10)"),
        DeclareLaunchArgument("python", default_value="",
                              description="interpreter that runs the node (one that has "
                                          "torch and sees ROS); empty = the script's own"),
        DeclareLaunchArgument("data_dir", default_value="",
                              description="data root override (else $BLUEBOAT_DATA_DIR, "
                                          "then the workspace)"),
        OpaqueFunction(function=_setup),
    ])
