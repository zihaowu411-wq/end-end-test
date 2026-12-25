import unittest
import math
import xml.etree.ElementTree as ET
from visual_interface import DEFAULT_CAMERA, LEGACY_CAMERA, configure_camera


FIXTURE = """<sdf><world><model><link><sensor name="front_rgb"><camera>
<horizontal_fov>1.22173</horizontal_fov><image><width>256</width>
<height>144</height><format>R8G8B8</format></image></camera></sensor>
<visual name="unchanged"/><sensor name="other"><camera><horizontal_fov>0.4</horizontal_fov></camera></sensor>
</link></model></world></sdf>"""


class VisualInterfaceTests(unittest.TestCase):
    def test_default_camera(self):
        world = ET.fromstring(FIXTURE)
        configure_camera(world)
        camera = world.find(".//sensor[@name='front_rgb']/camera")
        self.assertEqual(camera.findtext("image/width"), "224")
        self.assertEqual(camera.findtext("image/height"), "224")
        self.assertAlmostEqual(float(camera.findtext("horizontal_fov")), math.pi / 2)
        self.assertAlmostEqual(DEFAULT_CAMERA.vertical_fov_deg, 90)
        self.assertEqual(DEFAULT_CAMERA.rgb_shape, (224, 224, 3))
        self.assertEqual(camera.findtext("image/format"), "R8G8B8")
        self.assertIsNotNone(world.find(".//visual[@name='unchanged']"))
        self.assertEqual(world.findtext(".//sensor[@name='other']/camera/horizontal_fov"), "0.4")

    def test_legacy(self):
        world = ET.fromstring(FIXTURE)
        configure_camera(world, LEGACY_CAMERA)
        self.assertEqual(LEGACY_CAMERA.resolution, (256, 144))
        self.assertAlmostEqual(float(world.findtext(".//sensor[@name='front_rgb']/camera/horizontal_fov")), math.radians(70))

    def test_missing_camera(self):
        with self.assertRaises(ValueError):
            configure_camera(ET.fromstring("<sdf/>"))

if __name__ == "__main__":
    unittest.main()
