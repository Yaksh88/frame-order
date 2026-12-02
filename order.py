"""Put the shuffled frames of a video back in order.

Usage: python order.py FRAMES_DIR   (prints frame names, one per line, in order)

Consecutive frames of a video look alike, so the original order is (nearly) the
shortest path that visits every frame once, where the cost of stepping from one frame
to another is how different they look. Steps:

1. Distances: compare small colour thumbnails between every pair of frames, then
   re-compare each frame with its nearest candidates at a higher resolution.
2. Path: greedy edge matching, polished with 2-opt and Or-opt moves.
3. Shots: split the path at scene cuts, give each shot a direction from compression
   artefacts, and chain the shots end-to-start.
"""
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

THUMB = 64  # longest side of the colour thumbnail compared across all pairs
FINE = 192  # longest side of the grey image compared between likely neighbours
NEIGHBOURS = 32  # how many coarse nearest neighbours get a fine comparison
L1_MAX_FRAMES = 1500  # above this, all-pairs L1 gets slow; fall back to L2


def shrink(im, side):
    w, h = im.size
    scale = side / max(w, h)
    if scale >= 1:
        return im
    return im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BOX)


def load(path):
    """Return (thumb, fine, detail) for one frame.

    thumb:  small float32 RGB image, compared between every pair of frames.
    fine:   larger uint8 grey image, compared only between likely neighbours.
    detail: high-frequency energy of the full-resolution luma, used for direction.
    """
    with Image.open(path) as im:
        im = im.convert("RGB")
        grey = im.convert("L")
        luma = np.asarray(grey, dtype=np.float32)
        thumb = np.asarray(shrink(im, THUMB), dtype=np.float32) / 255.0
        fine = np.asarray(shrink(grey, FINE), dtype=np.uint8)
    lap = (4 * luma[1:-1, 1:-1] - luma[:-2, 1:-1] - luma[2:, 1:-1]
           - luma[1:-1, :-2] - luma[1:-1, 2:])
    return thumb, fine, float(np.abs(lap).mean()) if lap.size else 0.0


def load_all(paths):
    if len(paths) < 32:
        return [load(p) for p in paths]
    with ProcessPoolExecutor() as ex:
        return list(ex.map(load, paths, chunksize=16))


def distance_matrix(feats):
    """Difference between every pair of frames' feature vectors.

    Mean absolute difference (L1) shrugs off compression noise better than RMS, so it
    orders slow, nearly static shots better. It costs O(n^2 * dims) though, so long
    videos use RMS difference instead, which is one BLAS matrix multiply.
    """
    n = len(feats)
    if n <= L1_MAX_FRAMES:
        q = np.round(feats * 255).astype(np.int16)
        d = np.empty((n, n), dtype=np.float32)
        for i in range(n):
            d[i] = np.abs(q - q[i]).sum(1, dtype=np.int64)
        return d / (255.0 * feats.shape[1])
    f = feats.astype(np.float64)
    sq = (f * f).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * (f @ f.T)
    np.maximum(d2, 0, out=d2)
    np.fill_diagonal(d2, 0)
    return np.sqrt(d2 / f.shape[1]).astype(np.float32)


def refine(d, fine, k=NEIGHBOURS):
    """Re-measure each frame against its k nearest coarse neighbours at higher
    resolution, where small details (a distant figure, a clock) still show.

    Re-measured pairs score coarse + fine distance (each scaled to the same typical
    size), so colour and fine detail both count. Pairs that were not re-measured are
    scored as if their fine distance were as large as their coarse one, which keeps
    them comparatively expensive.
    """
    n = len(d)
    k = min(k, n - 1)
    if k < 1:
        return d
    q = fine.astype(np.int16)
    nn = np.argpartition(d + np.diag(np.full(n, np.inf, dtype=d.dtype)), k - 1, axis=1)[:, :k]
    out = np.full((n, n), np.nan, dtype=np.float32)
    for i in range(n):
        out[i, nn[i]] = np.abs(q[nn[i]] - q[i]).mean(1)
    # keep it symmetric: a pair measured from either side counts as measured
    out = np.where(np.isnan(out), out.T, out)
    done = ~np.isnan(out)
    np.fill_diagonal(done, False)
    cs = max(float(np.median(d[done])), 1e-9) if done.any() else 1.0
    fs = max(float(np.median(out[done])), 1e-9) if done.any() else 1.0
    total = 2 * d / cs
    total[done] = d[done] / cs + out[done] / fs
    np.fill_diagonal(total, 0)
    return total.astype(np.float32)


# ---------------------------------------------------------------- path search

def greedy_path(d):
    """Greedy edge matching: take cheapest edges that keep the graph a set of paths."""
    n = len(d)
    iu, ju = np.triu_indices(n, 1)
    order = np.argsort(d[iu, ju], kind="stable")
    deg = np.zeros(n, dtype=np.int8)
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj = [[] for _ in range(n)]
    edges = 0
    for k in order:
        a, b = int(iu[k]), int(ju[k])
        if deg[a] >= 2 or deg[b] >= 2:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        parent[ra] = rb
        deg[a] += 1
        deg[b] += 1
        adj[a].append(b)
        adj[b].append(a)
        edges += 1
        if edges == n - 1:
            break
    start = int(np.flatnonzero(deg <= 1)[0])
    path, prev, cur = [start], -1, start
    while len(path) < n:
        nxt = [x for x in adj[cur] if x != prev]
        prev, cur = cur, nxt[0]
        path.append(cur)
    return path


def path_cost(d, p):
    return float(d[p[:-1], p[1:]].sum())


def two_opt(d, p):
    """Open-path 2-opt: reverse p[i+1..j] while that shortens the path.

    A virtual node with zero cost sits after the last frame, so reversing a prefix or
    a suffix of the path is also considered.
    """
    p = np.array(p)
    n = len(p)
    if n < 4:
        return p
    improved = True
    while improved:
        improved = False
        for i in range(-1, n - 2):
            a = p[i] if i >= 0 else -1
            b = p[i + 1]
            js = np.arange(i + 2, n)
            c = p[js]
            nxt = np.where(js + 1 < n, p[np.minimum(js + 1, n - 1)], -1)
            old_ab = d[a, b] if a >= 0 else 0.0
            old_cd = np.where(nxt >= 0, d[c, np.maximum(nxt, 0)], 0.0)
            new_ac = d[a, c] if a >= 0 else np.zeros(len(c), dtype=d.dtype)
            new_bd = np.where(nxt >= 0, d[b, np.maximum(nxt, 0)], 0.0)
            gain = old_ab + old_cd - new_ac - new_bd
            k = int(np.argmax(gain))
            if gain[k] > 1e-9:
                j = int(js[k])
                p[i + 1:j + 1] = p[i + 1:j + 1][::-1].copy()
                improved = True
    return p


def or_opt(d, p, max_len=3):
    """Move a run of 1..max_len frames (possibly flipped) to a better place."""
    p = list(p)
    n = len(p)
    if n < 5:
        return np.array(p)
    improved = True
    while improved:
        improved = False
        for L in range(1, max_len + 1):
            i = 0
            while i + L <= n:
                seg = p[i:i + L]
                prev = p[i - 1] if i > 0 else None
                nxt = p[i + L] if i + L < n else None
                remove_gain = ((d[prev, seg[0]] if prev is not None else 0)
                               + (d[seg[-1], nxt] if nxt is not None else 0)
                               - (d[prev, nxt] if prev is not None and nxt is not None else 0))
                rest = p[:i] + p[i + L:]
                r = np.array(rest)
                m = len(r)
                # insertion between r[k-1] and r[k], k = 0..m (ends included)
                left = np.concatenate(([-1], r))
                right = np.concatenate((r, [-1]))
                base = np.where((left >= 0) & (right >= 0), d[np.maximum(left, 0), np.maximum(right, 0)], 0)

                def ins_cost(first, last):
                    cl = np.where(left >= 0, d[np.maximum(left, 0), first], 0)
                    cr = np.where(right >= 0, d[last, np.maximum(right, 0)], 0)
                    return cl + cr - base

                fwd = ins_cost(seg[0], seg[-1])
                rev = ins_cost(seg[-1], seg[0])
                best = np.minimum(fwd, rev)
                best[i] = np.inf  # original spot
                k = int(np.argmin(best))
                if remove_gain - best[k] > 1e-9:
                    ins = seg if fwd[k] <= rev[k] else seg[::-1]
                    p = rest[:k] + ins + rest[k:]
                    improved = True
                i += 1
    return np.array(p)


def solve_path(d):
    p = greedy_path(d)
    best = None
    for _ in range(4):
        p = two_opt(d, p)
        p = or_opt(d, p)
        c = path_cost(d, p)
        if best is not None and c >= best - 1e-9:
            break
        best = c
    return list(p)


# ---------------------------------------------------------------- direction

def direction_score(logdetail, seg):
    """Positive if the frames in `seg` look like they run forwards in time.

    Frames pulled from a compressed video are sharpest at reference frames, and
    detail then sags until the next one: it jumps up suddenly and decays slowly. So in
    forward order the step-to-step changes in (log) detail are skewed positive: rare
    big rises, many small drops. Returns the skewness, summed over the segment so
    that longer segments carry more weight.
    """
    s = logdetail[np.asarray(seg)]
    if len(s) < 8:
        return 0.0
    ds = np.diff(s)
    ds = ds - np.median(ds)
    sd = ds.std()
    if sd < 1e-9:
        return 0.0
    return float(np.mean((ds / sd) ** 3)) * np.sqrt(len(ds))


def color_hist(thumb):
    """512-bin joint RGB histogram, normalised to sum to 1."""
    q = np.minimum((thumb * 8).astype(np.int32), 7)
    code = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    h = np.bincount(code.ravel(), minlength=512).astype(np.float32)
    return h / h.sum()


def split_shots(d, hists, path):
    """Cut the path at scene cuts.

    A step is a cut when the colours change a lot (histograms move little under
    motion, a lot across a cut) AND the step costs far more than the steps around it
    (which keeps smooth fades, where colours also shift, in one piece).
    """
    path = list(path)
    e = d[path[:-1], path[1:]]
    if len(e) < 3:
        return [path]
    h = np.abs(hists[path[:-1]] - hists[path[1:]]).sum(1) / 2
    h_base = np.median(h)
    shots, cur = [], [path[0]]
    for k in range(len(e)):
        lo, hi = max(0, k - 7), min(len(e), k + 8)
        local = np.median(np.concatenate((e[lo:k], e[k + 1:hi])))
        if h[k] > max(0.15, 4 * h_base) and e[k] > 2.5 * max(local, 1e-6):
            shots.append(cur)
            cur = []
        cur.append(path[k + 1])
    shots.append(cur)
    return shots


def chain_shots(d, shots):
    """Order whole shots (already oriented) so each shot's last frame leads into the
    next shot's first frame as smoothly as possible."""
    m = len(shots)
    if m == 1:
        return shots
    cost = np.array([[d[a[-1], b[0]] if i != j else np.inf for j, b in enumerate(shots)]
                     for i, a in enumerate(shots)])
    best, best_order = np.inf, None
    if m <= 8:
        from itertools import permutations
        for perm in permutations(range(m)):
            c = sum(cost[perm[k], perm[k + 1]] for k in range(m - 1))
            if c < best:
                best, best_order = c, perm
    else:
        for first in range(m):
            order, left, c = [first], set(range(m)) - {first}, 0.0
            while left:
                nxt = min(left, key=lambda j: cost[order[-1], j])
                c += cost[order[-1], nxt]
                order.append(nxt)
                left.remove(nxt)
            if c < best:
                best, best_order = c, order
    return [shots[i] for i in best_order]


def orient(d, hists, path, logdetail):
    """Give every shot its own direction, then put the shots in order."""
    shots = split_shots(d, hists, path)
    shots = [sh if direction_score(logdetail, sh) >= 0 else sh[::-1] for sh in shots]
    return [i for sh in chain_shots(d, shots) for i in sh]


def main():
    folder = sys.argv[1] if len(sys.argv) > 1 else "/frames"
    names = sorted(f for f in os.listdir(folder) if f.lower().endswith(".png"))
    if len(names) <= 1:
        print("\n".join(names))
        return
    loaded = load_all([os.path.join(folder, f) for f in names])
    thumbs = [t for t, _, _ in loaded]
    fine = np.stack([f.reshape(-1) for _, f, _ in loaded])
    logdetail = np.log(np.asarray([s for _, _, s in loaded]) + 1e-6)
    feats = np.stack([t.reshape(-1) for t in thumbs])
    d = refine(distance_matrix(feats), fine)
    hists = np.stack([color_hist(t) for t in thumbs])
    path = orient(d, hists, solve_path(d), logdetail)
    sys.stdout.write("".join(names[i] + "\n" for i in path))


if __name__ == "__main__":
    main()
