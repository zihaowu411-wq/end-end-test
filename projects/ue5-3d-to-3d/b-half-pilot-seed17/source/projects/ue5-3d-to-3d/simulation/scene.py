"""Strict V1.2 smoke scene, built in a fresh run directory."""
import json
import math
from pathlib import Path

from .frame_fence import FrameFence
from .math3d import Pose

CAMERA_ID, WIDTH, HEIGHT = "FrontRGB", 256, 144
PACKAGED_PROBE_MESH = "/Drone/Quadrotor1"

def write_scene(root: Path, pursuer: Pose, target: Pose, probe_mesh=PACKAGED_PROBE_MESH, *, frame_fence=None):
    fence = frame_fence or FrameFence()
    def actor(name, pose, robot_file):
        return {
            "type": "robot", "name": name,
            "origin": {
                "xyz": f"{pose.north} {pose.east} {-pose.up}",
                "rpy-deg": f"0 0 {math.degrees(pose.yaw)}",
            },
            "robot-config": robot_file,
        }

    def robot(sensors):
        return dict(**{"physics-type": "non-physics"}, links=[{
            "name": "Frame",
            "collision": {"enabled": False},
            "visual": {"geometry": {"type": "unreal_mesh", "name": probe_mesh}},
        }], joints=[], sensors=sensors)

    # Diagnostics only. Clash/clearance must use measured scene geometry,
    # not the bare, teleported probe visual mesh.
    rgb = {
        "id": CAMERA_ID, "type": "camera", "enabled": True,
        "parent-link": "Frame",
        # Render each internal tick, but only expose the 50 ms boundary.
        "capture-interval": fence.capture_interval_ns / 1e9,
        "capture-settings": [{
            "image-type": 0, "width": WIDTH, "height": HEIGHT, "fov-degrees": 70,
            "capture-enabled": True, "streaming-enabled": False,
            "pixels-as-float": False, "compress": False,
            "auto-exposure-min-brightness": 1.0, "auto-exposure-max-brightness": 1.0,
            "motion-blur-amount": 0.0,
        }],
        "origin": {"xyz": "0.27 0.0 0.0", "rpy-deg": "0 0 0"},
    }
    configs = {
        "pursuer.jsonc": robot([rgb]),
        "target.jsonc": robot([]),
        "scene.jsonc": {
            "id": "CityEnvironRGBProbe",
            "actors": [actor("Pursuer", pursuer, "pursuer.jsonc"),
                       actor("Target", target, "target.jsonc")],
            "clock": fence.scene_clock(),
            "home-geo-point": {"latitude": 33.04735, "longitude": -97.292663,
                               "altitude": 222.0},
            "scene-type": "UnrealNative",
        },
    }
    for name, data in configs.items():
        with (root/name).open("x", encoding="utf-8") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    return "scene.jsonc"
