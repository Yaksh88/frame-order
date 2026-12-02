"""Build shuffled test videos with known ground truth.

Each test is rendered with ffmpeg, pushed through H.264 (so frames carry real codec
artifacts, like frames pulled from a real video), decoded to PNG, then renamed to random
hex names. The true order is written to <out>/<name>.truth.

Usage: python tools/make_tests.py OUT_DIR
"""
import os
import random
import shutil
import subprocess
import sys
import tempfile

W, H = 320, 180

# name -> (lavfi source graph, frame count)
SOURCES = {
    "testsrc": (f"testsrc2=s={W}x{H}:r=25", 120),
    "mandel_zoom": (f"mandelbrot=s={W}x{H}:r=25:end_scale=0.02", 150),
    "life": (f"life=s={W}x{H}:r=25:mold=10:ratio=0.3:death_color=#202020:life_color=#ff8000", 100),
    # slow horizontal pan across a big still image
    "pan": (f"mandelbrot=s=1600x{H}:r=1,trim=end_frame=1,loop=loop=-1:size=1,"
            f"fps=25,crop={W}:{H}:x='n*4':y=0", 200),
    # same pan with a hard cut to a zoom in the middle
    "cut": (f"testsrc2=s={W}x{H}:r=25,trim=end_frame=60[a];"
            f"mandelbrot=s={W}x{H}:r=25,trim=end_frame=60[b];[a][b]concat=n=2", 120),
    # almost static scene: tiny motion, lots of near-duplicate frames
    "slow": (f"mandelbrot=s=1200x{H}:r=1,trim=end_frame=1,loop=loop=-1:size=1,"
             f"fps=25,crop={W}:{H}:x='n*0.5':y='n*0.3'", 150),
    "fade": (f"mandelbrot=s={W}x{H}:r=25,fade=in:0:20,fade=out:100:20", 120),
}


def run(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def make(out, name, graph, n, seed):
    """graph is an ffmpeg lavfi graph, or file:PATH to decode a real clip as-is."""
    rng = random.Random(seed)
    vdir = os.path.join(out, name)
    shutil.rmtree(vdir, ignore_errors=True)
    os.makedirs(vdir)
    with tempfile.TemporaryDirectory() as tmp:
        if graph.startswith("file:"):
            run(["ffmpeg", "-y", "-i", graph[5:], "-frames:v", str(n),
                 "-vf", f"scale={W * 2}:-2", os.path.join(tmp, "%05d.png")])
        else:
            mp4 = os.path.join(tmp, "v.mp4")
            run(["ffmpeg", "-y", "-f", "lavfi", "-i", graph, "-frames:v", str(n),
                 "-c:v", "libx264", "-preset", "fast", "-crf", "28", "-g", "30",
                 "-pix_fmt", "yuv420p", mp4])
            run(["ffmpeg", "-y", "-i", mp4, os.path.join(tmp, "%05d.png")])
        files = sorted(f for f in os.listdir(tmp) if f.endswith(".png"))
        names = set()
        truth = []
        for f in files:
            while True:
                h = "%08x" % rng.getrandbits(32)
                if h not in names:
                    break
            names.add(h)
            shutil.move(os.path.join(tmp, f), os.path.join(vdir, h + ".png"))
            truth.append(h + ".png")
    with open(os.path.join(out, name + ".truth"), "w") as fh:
        fh.write("\n".join(truth) + "\n")
    print(f"{name}: {len(truth)} frames")


def main():
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    only = set(sys.argv[2:])
    sources = dict(SOURCES)
    # real clips: put short videos in $CLIPS (default tools/clips) to include them
    clips = os.environ.get("CLIPS", os.path.join(os.path.dirname(__file__), "clips"))
    if os.path.isdir(clips):
        for f in sorted(os.listdir(clips)):
            sources[os.path.splitext(f)[0].split("_")[0].lower()] = ("file:" + os.path.join(clips, f), 400)
    for i, (name, (graph, n)) in enumerate(sources.items()):
        if only and name not in only:
            continue
        make(out, name, graph, n, seed=i)


if __name__ == "__main__":
    main()
