"""Camera-only configuration for new CitySim V6 experiments.

No policy, action space, dynamics, reward, or route is selected here.
Gazebo specifies horizontal FoV; square pixels and a square image imply
the same vertical FoV.
"""
from dataclasses import dataclass
import math
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class CameraProfile:
    width: int
    height: int
    horizontal_fov_deg: float
    color_format: str = "RGB"

    @property
    def resolution(self):
        return self.width, self.height

    @property
    def rgb_shape(self):
        return self.height, self.width, 3

    @property
    def horizontal_fov_rad(self):
        return math.radians(self.horizontal_fov_deg)

    @property
    def vertical_fov_deg(self):
        return math.degrees(2 * math.atan(
            math.tan(self.horizontal_fov_rad / 2) * self.height / self.width
        ))


DEFAULT_CAMERA = CameraProfile(224, 224, 90.0)
LEGACY_CAMERA = CameraProfile(256, 144, 70.0)


def configure_camera(world, profile=DEFAULT_CAMERA):
    """Set only the existing front_rgb camera fields in an SDF tree.

    An environment must also configure its own raw-image interface consistently.
    This helper deliberately does not resize frames after rendering or adapt
    model inputs or controls.
    """
    matches = world.findall(".//sensor[@name='front_rgb']/camera")
    if len(matches) != 1:
        raise ValueError("expected exactly one front_rgb camera")
    camera = matches[0]
    for path, value in (
        ("image/width", profile.width),
        ("image/height", profile.height),
        ("horizontal_fov", profile.horizontal_fov_rad),
    ):
        field = camera.find(path)
        if field is None:
            raise ValueError(f"missing camera field: {path}")
    for path, value in (
        ("image/width", profile.width),
        ("image/height", profile.height),
        ("horizontal_fov", profile.horizontal_fov_rad),
    ):
        camera.find(path).text = str(value)
    return world


def write_camera_variant(input_sdf, output_sdf, profile=DEFAULT_CAMERA):
    """Write a distinct camera-only SDF variant, never overwrite input/output."""
    tree = ET.parse(input_sdf)
    configure_camera(tree, profile)
    with open(output_sdf, "xb") as file:
        tree.write(file, encoding="utf-8", xml_declaration=True)
