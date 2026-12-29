from pathlib import Path
import math, json
from dvat.archive import digest
import xml.etree.ElementTree as ET
import cityb
import tracking_env
import quad_tracking_env
from cityb import CityBCore, S
from dvat.environment import OfficialTracking
from dvat.config import WIDTH, HEIGHT
ROOT = Path(__file__).resolve().parent
cityb.ROOT = ROOT / "scenes"
# Match the camera geometry metadata to the 90-degree camera in this process.
tracking_env.HORIZONTAL_FOV_HALF_RAD = math.pi / 4
quad_tracking_env.HORIZONTAL_FOV_HALF_RAD = math.pi / 4
class CityVisualParity(OfficialTracking, CityBCore):
    def __init__(self,*args,**kwargs):
        split=kwargs.get("split","train")
        meta=json.loads((ROOT/'scenes/MANIFEST.json').read_text())['files'][split]
        if digest(ROOT/'scenes'/(split+'.npz'))!=meta['sha256']:
            raise ValueError("Route bank hash mismatch")
        super().__init__(*args,**kwargs)
        if self.bank['poses'].shape!=(meta['count'],801,4):
            raise ValueError("Expected a 40 second route bank")
    def tracking_start(self, rng):
        initial = super().tracking_start(rng)
        self.duration = len(self.path) - 1
        assert self.duration == 800
        return initial
    def build_world(self, template, output, rtf):
        super().build_world(template, output, rtf)
        world = ET.parse(output)
        matches = world.findall(".//sensor[@name='front_rgb']/camera")
        assert len(matches) == 1
        camera = matches[0]
        camera.find("horizontal_fov").text = str(math.pi / 2)
        assert camera.findtext("image/width") == str(WIDTH)
        assert camera.findtext("image/height") == str(HEIGHT)
        world.write(output, encoding="utf-8", xml_declaration=True)
def factory(engine, directory, stage):
    assert stage == "B"
    return CityVisualParity(S.parent/"one_pillar.sdf", Path(directory), stage="B", rtf=30, tracking_reward="safe-effective-tracking", target_gap_m=2., camera_resolution=(WIDTH, HEIGHT), split="train")
def source_stub(out):
    return ROOT
if __name__ == "__main__":
    import native_train
    native_train.make_env = factory
    native_train.unpack = source_stub
    native_train.main()
