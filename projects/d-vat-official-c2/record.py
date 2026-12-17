"""Record a separate deterministic validation replay. Does not change scored rollouts."""
import argparse
import csv
import math
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from dvat.archive import unpack
from dvat.config import HZ
from dvat.environment import make_env
from dvat.policy import infer, load_actor


def font(size, bold=False):
    name = "DejaVuSans-Bold" if bold else "DejaVuSans"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}.ttf", size)


TITLE, MED, SMALL = font(27, True), font(20, True), font(17)
INK, MUTED, RED, BLUE, GREEN = "#172c40", "#526778", "#ca423a", "#195ec0", "#007657"


def compose(env, seed, rows, end):
    r = rows[-1]
    image = Image.new("RGB", (1280, 720), "#f4f7fb")
    draw = ImageDraw.Draw(image)

    def text(x, y, s, size=SMALL, color=INK):
        draw.text((x, y), s, font=size, fill=color)

    name = env.layout.kind.upper()
    text(30, 18, f"D-VAT-Official-C2    /    {name}", TITLE)
    text(30, 58, f"Validation seed {seed}     |     {r['time']:.2f} s of {env.duration/HZ:.0f} s"
         f"     |     Checkpoints   {r['route_checkpoints_reached']}/4", color=MUTED)
    image.paste(Image.fromarray(env.front_frame).resize((768, 432), Image.Resampling.BILINEAR), (30, 99))
    text(30, 546, "Onboard RGB", MED)
    text(214, 546, f"Gap   {r['distance']:.2f} m", MED)
    label = end or ("Valid tracking" if r["valid"] else "Out of range" if r["visible"] else "Not visible")
    text(490, 546, label, MED, GREEN if r["valid"] else RED)
    text(30, 588, "3D gap (m)", color=MUTED)
    text(180, 588, "Shaded band   1.5 – 2.5 m", color=GREEN)
    text(565, 588, "Last 15 seconds", color=MUTED)
    draw.rectangle((30, 618, 798, 701), fill="white")
    ygap = lambda d: 701 - min(5, d)*16
    draw.rectangle((30, ygap(2.5), 798, ygap(1.5)), fill="#d4f0e2")
    window = rows[-15*HZ-1:]
    points = [(30+i*768/(15*HZ), ygap(e["distance"])) for i, e in enumerate(window)]
    if len(points) > 1:
        draw.line(points, fill=INK, width=3)
    draw.rectangle((824, 22, 1250, 700), fill="white")
    text(846, 40, "Flight paths", MED)
    text(846, 80, f"Tracker  {r['z']:.2f} m high", color=BLUE)
    text(1050, 80, f"Target  {r['target_z']:.2f} m", color=RED)
    # True world coordinates. The overhead geometry is diagnostic only.
    xy = lambda x, y: (1037 + 6.65*x, 403 - 6.65*y)
    draw.rectangle((xy(-21, 42), xy(21, -42)), outline="#afbfca", width=2)
    for p in env.layout.pillars:
        c, s = math.cos(p.yaw), math.sin(p.yaw)
        w, h = p.half_size
        draw.polygon([xy(p.x+c*x-s*y, p.y+s*x+c*y) for x,y in
                      ((-w,-h),(w,-h),(w,h),(-w,h))], fill="#526373")
    for prefix, color in (("target_", RED), ("", BLUE)):
        trail = [xy(e[prefix+"x"], e[prefix+"y"]) for e in rows]
        if len(trail) > 1:
            draw.line(trail, fill=color, width=2)
        x, y = trail[-1]
        draw.ellipse((x-6,y-6,x+6,y+6), fill=color, outline="white", width=1)
    return image


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actor", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--seed", type=int, choices=(81000, 81001), required=True)
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    env = make_env(unpack(args.output), args.output / "sim", "C2")
    rows = []
    try:
        actor = load_actor(args.actor, env, args.device)
        obs, _ = env.reset(seed=args.seed)
        command = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1280x720", "-r", str(HZ), "-i", "-", "-c:v", "libx264", "-threads", "2",
                   "-crf", "19", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                   str(args.output / "replay.mp4")]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as enc:
            for _ in range(env.duration):
                obs, r, done, trunc, row = env.step(infer(actor, obs["rgb"]))
                rows.append(dict(row, reward=r))
                end = ""
                if done or trunc:
                    end = ("Collision" if row["collision"] else "Route finished" if row["time_limit"]
                           else "Altitude boundary" if not 1.3 <= row["z"] <= 4.7 else "Field boundary" if row["outside_boundary"]
                           else row["distance_event"].replace("_", " ").title())
                image = compose(env, args.seed, rows, end)
                enc.stdin.write(image.tobytes())
                if end:
                    break
        if enc.returncode:
            raise RuntimeError("FFmpeg failed")
        with (args.output / "trace.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(args.seed, len(rows), end)
    finally:
        env.close()


if __name__ == "__main__":
    main()
