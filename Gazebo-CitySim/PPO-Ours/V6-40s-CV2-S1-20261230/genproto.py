from pathlib import Path
import ast,shutil
out=Path('transport/gz/msgs10')
out.mkdir(exist_ok=True,parents=True)
src=Path('/usr/lib/python3/dist-packages/gz/msgs10')
shutil.copyfile(src/'__init__.py',out/'__init__.py')
for file in src.glob('*_pb2.py'):
 s=file.read_text()
 prefix=s.split('DESCRIPTOR = _descriptor.FileDescriptor(')[0]
 if len(prefix)==len(s):continue
 desc=next(z for z in ast.walk(ast.parse(s)) if isinstance(z,ast.keyword) and z.arg=='serialized_pb')
 b=ast.literal_eval(desc.value)
 (out/file.name).write_text(prefix+f'''from google.protobuf.internal import builder
from google.protobuf import descriptor_pool
DESCRIPTOR = descriptor_pool.Default().AddSerializedFile({b!r})
builder.BuildMessageAndEnumDescriptors(DESCRIPTOR,globals())
builder.BuildTopDescriptorsAndMessages(DESCRIPTOR,__name__,globals())
''')

