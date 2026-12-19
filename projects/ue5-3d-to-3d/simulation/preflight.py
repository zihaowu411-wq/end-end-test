"""Strict off-screen simulation clock/RGB/acquisition probe. No training."""
from argparse import ArgumentParser
from collections import deque
from dataclasses import asdict
from hashlib import sha256
import importlib.metadata as md
import json
import math
from pathlib import Path
import struct
import threading
import time
import zlib

import numpy as np
from .frame_fence import FrameFence
from .math3d import PERIOD_NS, Pose
from .scene import CAMERA_ID, HEIGHT, WIDTH, PACKAGED_PROBE_MESH, write_scene

ENCODINGS = {"rgb8": (3, (0, 1, 2)), "bgr8": (3, (2, 1, 0)),
             "rgba8": (4, (0, 1, 2)), "bgra8": (4, (2, 1, 0))}

class FrameSync:
    """The RGB topic is asynchronous; accept only exactly synchronized images."""
    def __init__(self):
        self.cv = threading.Condition()
        self.queue = deque(maxlen=32)
        self.latest = -1
        self.duplicate_stamps = 0
        self.bad_packet = None

    def callback(self, _topic, image):
        with self.cv:
            try:
                stamp = int(image["time_stamp"])
                if stamp <= self.latest:
                    self.duplicate_stamps += 1
                else:
                    self.latest = stamp
                    self.queue.append((stamp, image))
            except Exception as err:
                self.bad_packet = str(err)
            self.cv.notify_all()

    def wait(self, target, seconds):
        expiry = time.monotonic() + seconds
        with self.cv:
            while True:
                if self.bad_packet is not None:
                    raise RuntimeError(f"Invalid RGB topic message: {self.bad_packet}")
                for stamp, image in self.queue:
                    if stamp == target:
                        return image
                remaining = expiry - time.monotonic()
                if self.latest > target or remaining <= 0:
                    raise TimeoutError(f"No frame at sim time {target}; latest {self.latest}")
                self.cv.wait(timeout=remaining)

def pixels(image):
    w, h, stride = (int(image[x]) for x in ("width", "height", "step"))
    encoding = image["encoding"].lower()
    # Project AirSim v1.1.0 ImagePackingAsyncTask serializes uncompressed
    # color as packed BGR and emits step=1 (not a row-byte stride).
    if encoding == "bgr" and stride == 1:
        encoding, stride = "bgr8", w * 3
    if (w, h) != (WIDTH, HEIGHT) or encoding not in ENCODINGS:
        raise ValueError(f"Unexpected camera format {w}x{h} {encoding}")
    channels, reorder = ENCODINGS[encoding]
    if stride < w * channels:
        raise ValueError("RGB row stride is too short")
    data = image["data"]
    if isinstance(data, list):
        data = bytes(data)
    if len(data) != h * stride:
        raise ValueError("RGB frame byte count disagrees with dimensions")
    rows = np.frombuffer(data, dtype=np.uint8).reshape(h, stride)
    raw = rows[:, :w*channels].reshape(h, w, channels)
    return np.ascontiguousarray(raw[:, :, reorder])

def png(path, rgb):
    h, w, c = rgb.shape
    if c != 3 or rgb.dtype != np.uint8:
        raise ValueError("PNG evidence expects RGB8 HWC")
    def chunk(tag, body):
        return (struct.pack(">I", len(body)) + tag + body
                + struct.pack(">I", zlib.crc32(tag + body)))
    contents = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", w, h, 8, 2, 0, 0, 0))
    contents += chunk(b"IDAT", zlib.compress(b"".join(b"\0"+row.tobytes() for row in rgb)))
    contents += chunk(b"IEND", b"")
    with path.open("xb") as f:
        f.write(contents)

def errors(expected, real):
    pos = math.dist((expected.north, expected.east, expected.up), (real.north, real.east, real.up))
    yaw = abs(math.remainder(expected.yaw-real.yaw, 2*math.pi))
    return pos, yaw

def smoke(args, root, report):
    from projectairsim import Drone, ProjectAirSimClient, World
    from projectairsim.types import Pose as SDKPose

    def specified(vals):
        if any(not math.isfinite(v) for v in vals):
            raise ValueError("Probe poses must be finite")
        return Pose(*vals[:3], math.radians(vals[3]))

    p, q = specified(args.pursuer), specified(args.target)
    fence = FrameFence(timeout_s=args.frame_timeout)
    filename = write_scene(root, p, q, args.mesh, frame_fence=fence)
    report.update(probe_pursuer=asdict(p), probe_target=asdict(q), probe_mesh=args.mesh,
                  geometry_approved=False, route_approved=False, stage_b_ready=False)
    client = ProjectAirSimClient(address="127.0.0.1", port_topics=args.port_topics,
                                 port_services=args.port_services)
    try:
        client.connect()
        print("SDK connected; loading the two-robot scene", flush=True)
        world = World(client, filename, delay_after_load_sec=2,
                      sim_config_path=str(root))
        pursuer, target = Drone(client, world, "Pursuer"), Drone(client, world, "Target")
        world.pause()
        # Do not use a synchronous get_images while the clock is paused: that
        # RPC waits for a capture from the same or a later simulation tick.
        frames = FrameSync()
        client.subscribe(pursuer.sensors[CAMERA_ID]["scene_camera"], frames.callback)
        report["scene_objects_preview"] = list(world.list_objects(".*"))[:50]
        # Each label exercises simulated signs/units; it is not a flight plan.
        cmds = [
            ("hover", (-1,0,0,0), (-1,0,0,0)),
            ("east", (-1,1,0,0), (-1,-1,0,0)),
            ("west", (-1,-1,0,0), (-1,1,0,0)),
            ("up", (-1,0,0,1), (-1,0,0,-1)),
            ("down", (-1,0,0,-1), (-1,0,0,1)),
            ("yaw_right", (-1,0,1,0), (-1,0,-1,0)),
            ("yaw_left", (-1,0,-1,0), (-1,0,1,0)),
            ("north_turn_rise", (1,.25,1,1), (.1,-.25,-1,-1)),
            ("hover_end", (-1,0,0,0), (-1,0,0,0)),
        ]
        initial = fence.advance(world, frames)
        initial_rgb = pixels(initial)
        if initial_rgb.min() == initial_rgb.max():
            raise RuntimeError("Uniform RGB after initialization")
        report["initialization"] = {
            "excluded_from_probe_cases": True,
            "period_ns": PERIOD_NS,
            "engine_step_ns": fence.step_ns,
            "image_stamp_ns": int(initial["time_stamp"]),
        }
        report["frames"] = rows = []
        for k, (label, ca, cb) in enumerate(cmds):
            before = int(world.get_sim_time())
            p, q = p.advance(ca), q.advance(cb)
            for robot, expected in ((pursuer, p),(target, q)):
                if not robot.set_pose(SDKPose(expected.sdk()), reset_kinematics=True):
                    raise RuntimeError(f"Pose command rejected for {robot.name}")
            start = time.monotonic()
            image = fence.advance(world, frames)
            after = int(world.get_sim_time())
            if after-before != PERIOD_NS:
                raise RuntimeError(f"Clock advanced {after-before} ns, expected {PERIOD_NS}")
            rgb = pixels(image)
            frame_hash = sha256(rgb.tobytes()).hexdigest()
            actual_p = Pose.from_sdk(SDKPose(pursuer.get_ground_truth_pose()))
            actual_q = Pose.from_sdk(SDKPose(target.get_ground_truth_pose()))
            pe, qe = errors(p, actual_p), errors(q, actual_q)
            row = dict(case=label, state_stamp_ns=after, image_stamp_ns=int(image["time_stamp"]),
                       pose_error=[list(pe), list(qe)], rgb_sha256=frame_hash,
                       encoding=image["encoding"], rgb_min=int(rgb.min()), rgb_max=int(rgb.max()),
                       latency_ms=1000*(time.monotonic()-start))
            rows.append(row)
            png(root/f"{k:02d}-{label}.png", rgb)
            print(json.dumps(row, allow_nan=False), flush=True)
            if max(pe[0],qe[0]) > .02 or max(pe[1],qe[1]) > .01:
                raise RuntimeError("Ground-truth pose does not match the commanded meters/radians")
        if not all(d["rgb_max"] > d["rgb_min"] for d in rows):
            raise RuntimeError("Uniform image detected")
        if len({d["rgb_sha256"] for d in rows}) < 2:
            raise RuntimeError("RGB did not change under controlled motion")
        report["duplicate_or_old_messages"] = frames.duplicate_stamps
        report["technical_probe_passed"] = True
    finally:
        client.disconnect()

def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["smoke"])
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--port-topics", default=8989, type=int)
    p.add_argument("--port-services", default=8990, type=int)
    p.add_argument("--pursuer", nargs=4, type=float, metavar=("N","E","UP","YAW_DEG"),
                   default=(0.,0.,3.,0.))
    p.add_argument("--target", nargs=4, type=float, metavar=("N","E","UP","YAW_DEG"),
                   default=(2.,0.,3.,0.))
    p.add_argument("--mesh", default=PACKAGED_PROBE_MESH)
    p.add_argument("--frame-timeout", type=float, default=4.)
    args = p.parse_args()
    if not (0 < args.frame_timeout < 30):
        p.error("Frame timeout must be between 0 and 30 seconds")
    if (args.port_topics == args.port_services or
            not all(1024 <= p <= 65535 for p in (args.port_topics, args.port_services))):
        p.error("Use distinct valid unprivileged ports")
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    report = dict(protocol="CityEnviron-V1.2", task=args.task,
                  stage_b_ready=False, technical_probe_passed=False,
                  geometry_approved=False, route_approved=False)
    try:
        report["sdk"] = md.version("projectairsim")
        if report["sdk"] != "1.1.0":
            raise RuntimeError("Expected Project AirSim SDK v1.1.0")
        smoke(args, root, report)
    except Exception as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        (root/"probe.json").write_text(json.dumps(report, indent=2,allow_nan=False)+"\n",
                                       encoding="utf-8")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
