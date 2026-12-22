from cityb import make,ROOT
import importlib.util
from pathlib import Path
def factory(engine,directory,stage):
    assert stage=="B"
    return make("dvat",directory)
def source_stub(out):
    return ROOT
if __name__=="__main__":
    p=Path("/root/autodl-tmp/results/dvat-official-b-native-20261221-seed17/projects/d-vat-official-c2/train.py")
    s=importlib.util.spec_from_file_location("city_official_entry",p)
    m=importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    m.make_env=factory
    m.unpack=source_stub
    m.main()
