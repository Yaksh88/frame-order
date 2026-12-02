# Notes

## Approach

`order.py` (Python, numpy and Pillow) treats the problem as a shortest Hamiltonian path.
Neighbouring frames look alike, so the original order should be the cheapest route
through all the frames.

1. **Distances.** Each frame is shrunk to a 64 px colour thumbnail, and every pair is
   compared by mean absolute difference. L1 copes with compression noise better than
   RMS: on a nearly static pan, adjacency was 0.93 with L1 and 0.84 with RMS. Each
   frame is then compared again with its 32 nearest candidates at 192 px greyscale.
   The final cost adds the coarse and fine distances, each scaled to the same typical
   size. Fine detail separates frames that look the same as thumbnails, and colour keeps
   fades in order. Above 1,500 frames, the all-pairs pass uses RMS through one matrix
   multiply, so it stays fast.
2. **Path.** Greedy edge matching takes the cheapest edges that keep the graph a set of
   paths, and those paths are joined. 2-opt (segment reversal) and Or-opt (moving runs
   of 1-3 frames) then improve it until neither finds a gain.
3. **Shots and direction.** The path is cut where the colour histogram jumps *and* the
   step costs far more than nearby steps. Requiring both keeps fades in one piece. Each
   shot gets its direction from compression artefacts: in frames decoded from a
   compressed video, sharpness (Laplacian energy) tends to jump up at reference frames
   and decay after them. So in forward order, the step-to-step changes in log
   sharpness skew positive. Shots are then chained so that each shot's last frame
   leads into the next shot's first frame as smoothly as possible.

## Testing

`tools/make_tests.py` builds shuffled videos with known order. It renders ffmpeg test
sources (pan, slow sub-pixel pan, zoom, fade, Game of Life, a hard cut), passes them
through H.264, and can also decode real clips. `tools/evaluate.py` scores the output
with neighbour accuracy and Kendall tau.

| video | frames | neighbours right | Kendall tau |
|---|---|---|---|
| Big Buck Bunny (10 s, real encode) | 300 | 1.000 | +1.00 |
| Jellyfish (10 s, real encode) | 300 | 1.000 | +1.00 |
| Sintel (10 s, 9 shots) | 240 | 0.967 | -0.23 |
| pan, zoom, cut, testsrc | 120-200 | 1.000 | +1.00 |
| slow sub-pixel pan | 150 | 0.966 | +1.00 |
| fade in/out | 120 | 0.966 | +0.93 |
| Game of Life | 100 | 0.990 | -1.00 |

Runtime is about 1 s for 300 frames and 15 s for 2,500 small frames.

## Where it still goes wrong

- **Direction is the weak spot.** The compression cue is real but weak. In 60-frame
  chunks of the true order it pointed forwards in 23 of 29 cases. Its sign also
  depends on the content: all 7 Sintel shots read backwards, while every other clip
  read forwards. Short shots (under 8 frames) and the 5-frame digits example carry no
  evidence, so their direction is effectively a coin flip. I also tried net zoom
  (cameras move forwards more often than backwards), but the real clips have almost no
  zoom, and it mistook pans for zooms.
- **Shot order across cuts is a guess.** Nothing in the pixels says which shot comes
  first. Chaining by end-to-start similarity helps when a scene comes back (A, B, A),
  but on Sintel the shots come out complete yet shuffled, which is why its tau is low
  while 97% of neighbours are right.
- **Identical or near-identical frames** (a static scene, or a sub-pixel pan stored at
  whole-pixel steps) can't be told apart, so they come out in any order.
- **Looping content** fails. ffmpeg's testsrc2 repeats every 300 frames, and only a
  tiny counter changes, so frames 300 apart can match better than true neighbours even
  at full resolution. Neighbour accuracy drops to about 0.45 on a 1,200-frame loop.
- **The two ends of a path** can swap when the first and last frames look alike, e.g.
  a fade from black and a fade to black.
