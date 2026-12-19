import math
import struct
import json

import numpy as np
import pytest
from simulation.math3d import DT, PERIOD_NS, Pose
from simulation.preflight import FrameSync, pixels, png
from simulation.scene import write_scene


def test_pose_and_integration():
    initial = Pose(1.,2.,3.,math.pi/2)
    payload = initial.sdk()
    assert payload["translation"] == {"x": 1., "y": 2., "z": -3.}
    assert Pose.from_sdk(payload).yaw == pytest.approx(initial.yaw)
    assert initial.advance((-1,0,0,0)) == initial
    move = initial.advance((1,1,0,1))
    assert move.north == pytest.approx(1-DT)
    assert move.east == pytest.approx(2+1.5*DT)
    assert move.up == pytest.approx(3+.8*DT)
    turn = Pose(0.,0.,3.,0.).advance((1,0,1,0))
    assert turn.yaw == pytest.approx(1.5*DT)
    assert turn.north == pytest.approx(math.sin(1.5*DT))
    assert turn.east == pytest.approx(1-math.cos(1.5*DT))


def test_scene_contract(tmp_path):
    dst = write_scene(tmp_path, Pose(1.,2.,3.,0.), Pose(2.,2.,3.,0.))
    scene = json.loads((tmp_path/dst).read_text())
    assert len(scene["actors"]) == 2
    assert scene["actors"][0]["origin"]["xyz"] == "1.0 2.0 -3.0"
    substep = scene["clock"]["step-ns"]
    assert substep == 12_500_000 and PERIOD_NS % substep == 0
    assert scene["clock"]["pause-on-start"]
    p = json.loads((tmp_path/"pursuer.jsonc").read_text())
    assert p["physics-type"] == "non-physics"
    camera, = p["sensors"]
    rgb, = camera["capture-settings"]
    assert rgb["image-type"] == 0 and (rgb["width"],rgb["height"],rgb["fov-degrees"]) == (256,144,70)
    assert rgb["motion-blur-amount"] == 0
    assert 0 < camera["capture-interval"] < substep / 1e9
    assert not json.loads((tmp_path/"target.jsonc").read_text())["sensors"]


def test_no_stale_or_future_rgb():
    f = FrameSync()
    a, b = {"time_stamp":50}, {"time_stamp":100}
    f.callback("", a)
    f.callback("", a)
    f.callback("", b)
    assert f.wait(50, .001) is a
    assert f.wait(100, .001) is b
    assert f.duplicate_stamps == 1
    for stamp in (49, 51, 101):
        with pytest.raises(TimeoutError):
            f.wait(stamp, .001)


@pytest.mark.parametrize("encoding,bpp", [("rgb8",3),("bgr8",3),("bgra8",4)])
def test_rgb_and_stride(encoding,bpp,tmp_path):
    color = [30,20,10] if encoding[0] == "b" else [10,20,30]
    if bpp == 4:
        color.append(194)
    row = bytes(color)*256 + b"\x00\x00"
    d = dict(height=144,width=256,step=len(row),encoding=encoding,data=row*144)
    rgb = pixels(d)
    assert rgb.shape == (144,256,3) and rgb.dtype == np.uint8 and rgb.flags.c_contiguous
    np.testing.assert_array_equal(rgb[2,3], [10,20,30])
    f = tmp_path/"frame.png"
    png(f,rgb)
    assert f.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II",f.read_bytes()[16:24]) == (256,144)


def test_rejects_dimensions_or_source():
    with pytest.raises(ValueError):
        pixels(dict(height=128,width=256,step=768,encoding="rgb8",data=b""))
    with pytest.raises(ValueError):
        pixels(dict(height=144,width=256,step=768,encoding="8UC1",data=b""))


def test_exact_v110_wire_format():
    rgb = pixels(dict(height=144,width=256,step=1,encoding="BGR",
                      data=bytes([70, 120, 220])*144*256))
    np.testing.assert_array_equal(rgb[10,10], [220, 120, 70])
