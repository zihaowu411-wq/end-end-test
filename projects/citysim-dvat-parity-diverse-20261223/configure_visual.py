from pathlib import Path
p=Path("dvat/config.py")
s=p.read_text()
assert s.count("WIDTH, HEIGHT, HZ = 256, 144, 20")==1
s=s.replace("WIDTH, HEIGHT, HZ = 256, 144, 20","WIDTH, HEIGHT, HZ = 224, 224, 20")
assert s.count('PROTOCOL = "D-VAT-Official-B"')==1
s=s.replace('PROTOCOL = "D-VAT-Official-B"','PROTOCOL = "D-VAT-Official-B-CitySim-VisualParity-20261222"')
p.write_text(s)
p=Path("dvat/environment.py")
s=p.read_text()
assert s.count("        self.frames.append(image)")==2
s=s.replace("    def _inputs(self, image, relative):\n        self.frames.append(image)","    def _inputs(self, image, relative):\n        # Match published UnrealTrackingEnv image memory layout.\n        image = np.ascontiguousarray(image.transpose(1, 2, 0)[:, :, ::-1]).reshape(3, HEIGHT, WIDTH)\n        self.frames.append(image)")
p.write_text(s)
