# Frame order

Puts the shuffled frames of a video back in their original order. It reads a directory
of PNG frames with random names and prints the names, one per line, in its best guess
at the original order.

## Running

```
docker build -t frame-order .
docker run --rm --network none -v /path/to/video/:/frames:ro frame-order
```

It needs no network or GPU. Without Docker, run it with Python 3.12+:

```
pip install -r requirements.txt
python order.py examples/digits
```

## How it works

The original order should be the shortest path through all the frames, because
neighbouring frames look alike.

1. **Distances.** Every pair of frames is compared as small colour thumbnails. Each
   frame is then compared again with its nearest candidates at higher resolution, so
   small details count.
2. **Path.** Greedy edge matching builds a first path, and 2-opt and Or-opt moves
   improve it.
3. **Shots and direction.** The path is split at scene cuts. Each shot's direction is
   estimated from compression artefacts, and shots are chained end to start.

[NOTES.md](NOTES.md) covers what I tried, the test results, and where it still goes
wrong.

## Repository layout

| Path | What it is |
|---|---|
| `order.py` | The solution: loading, distances, path search, shot splitting and direction |
| `Dockerfile`, `requirements.txt` | Container image (Python 3.12 slim, numpy, Pillow) |
| `NOTES.md` | Approach, results, and known failure cases |
| `tools/make_tests.py` | Builds shuffled test videos with known order: ffmpeg test sources passed through H.264, plus optional real clips |
| `tools/evaluate.py` | Runs the solver on test videos and reports neighbour accuracy and Kendall tau |
| `examples/digits/` | The provided five-frame example |
| `RESUME.pdf` | My resume |

## Testing

`tools/make_tests.py` uses ffmpeg. Real clips can be included by putting short videos
in `tools/clips/`.

```
python tools/make_tests.py /tmp/frame-tests
python tools/evaluate.py /tmp/frame-tests
```
