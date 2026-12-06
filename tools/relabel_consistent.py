"""Make per-frame SAM2 instance masks multi-view consistent for Semantic Foam.

The raw masks (data/sam2_masks_raw) reuse IDs inconsistently between frames, but
Semantic Foam trains a fixed classifier with cross-entropy and so needs one global
ID per physical object. We treat every (frame, local_id) segment as a node and
merge nodes with union-find using two kinds of evidence:

  1. COLMAP tracks: a 3D point observed in frames i and j links the segments it
     falls into. Two segments merge only if each receives >= MV_THRESH of the
     other's co-visible points (mutual dominance, so part/whole pairs such as
     "pen" vs "table" are not merged).
  2. Consecutive frames: two segments merge if their pixel overlap is >= T_THRESH
     of both segments' areas (covers textureless regions with few 3D points).

  Links are applied strongest-first and a merge is refused when both clusters
  already own a segment in the same frame (cannot-link).
  3. Loop closure: after 1+2, two global objects whose 3D points occupy the same
     voxels (>= CL_THRESH of the smaller one) are merged, since sequential COLMAP
     tracks never span a revisit.

Label 0 stays background. The largest objects get IDs 1..MAX_CLASSES-2; the rest
become IGNORE (255), so the loss neither calls them background nor a wrong class. Output: data/object_mask_2 (half resolution, uint8).
"""
import os
import sys
from collections import defaultdict

import numpy as np
import pycolmap
from PIL import Image
from tqdm import tqdm

DATA = sys.argv[1] if len(sys.argv) > 1 else "data"
RAW = os.path.join(DATA, "sam2_masks_raw")
OUT = os.environ.get("OUT", os.path.join(DATA, "object_mask_2"))
MV_THRESH = 0.6       # mutual fraction of co-visible 3D points
MV_MIN_POINTS = 8     # min co-visible points to trust a multi-view link
T_THRESH = 0.7        # mutual pixel-overlap fraction between nearby frames
T_SAMEID = float(os.environ.get("T_SAMEID", 0.3))       # looser threshold when SAM2 kept the same raw ID
T_GAP = int(os.environ.get("T_GAP", 3))            # link frames up to this many steps apart
CL_THRESH = float(os.environ.get("CL_THRESH", 0.5))  # shared-voxel fraction of the smaller cluster
CL_MIN_VOXELS = 15
VOXEL = float(os.environ.get("VOXEL", 0.25))  # scene units; room is ~25 units across, NN spacing ~0.02
CL_FRAME_TOL = float(os.environ.get("CL_FRAME_TOL", 0.1))  # loop closure may override cannot-link in <=10% of frames
IGNORE = 255
MIN_AREA = 200        # half-res pixels; smaller segments are never linked
MAX_TRACK = 60        # subsample very long tracks to bound pair counting
MAX_CLASSES = 256     # classifier outputs; ids 1..254 used, 255 = ignore
rng = np.random.default_rng(0)


class UF:
    def __init__(self, n):
        self.p = np.arange(n)

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[max(a, b)] = min(a, b)


rec = pycolmap.Reconstruction(os.path.join(DATA, "sparse/0"))
images = sorted(rec.images.values(), key=lambda im: im.name)
names = [im.name for im in images]
print(f"{len(names)} frames, {len(rec.points3D)} 3D points")

# ---- load masks, build node table -------------------------------------------
node_id = {}          # (frame, local) -> node
node_area = []
half = []             # half-res masks, kept for temporal linking and output
obs = []              # (point3D_id, frame, node or -1)
for f, im in enumerate(tqdm(images, desc="load")):
    full = np.array(Image.open(os.path.join(RAW, im.name))).astype(np.int32)
    h = full[::2, ::2]  # object_mask_2 in the original data == full[::2, ::2]
    half.append(h)
    ids, areas = np.unique(h, return_counts=True)
    for l, a in zip(ids, areas):
        if l != 0:
            node_id[(f, int(l))] = len(node_area)
            node_area.append(int(a))
    H, W = full.shape
    for p2d in im.points2D:
        if not p2d.has_point3D():
            continue
        x, y = int(p2d.xy[0]), int(p2d.xy[1])
        if 0 <= x < W and 0 <= y < H:
            l = int(full[y, x])
            n = node_id.get((f, l), -1) if l != 0 else -1
            obs.append((int(p2d.point3D_id), f, n))
node_area = np.array(node_area)
print(f"{len(node_area)} segments, {len(obs)} point observations")

# ---- multi-view co-visibility counts ------------------------------------------
tracks = defaultdict(list)
for pid, f, n in obs:
    tracks[pid].append((f, n))
nn_count = defaultdict(int)   # (a, b) -> shared points, a in frame i, b in frame j
nf_count = defaultdict(int)   # (a, j) -> points of a also observed in frame j
for tr in tqdm(tracks.values(), desc="tracks"):
    if len(tr) > MAX_TRACK:
        tr = [tr[k] for k in rng.choice(len(tr), MAX_TRACK, replace=False)]
    for f1, n1 in tr:
        for f2, n2 in tr:
            if f1 == f2 or n1 < 0:
                continue
            nf_count[(n1, f2)] += 1
            if n2 >= 0:
                nn_count[(n1, n2)] += 1

node_frame = np.empty(len(node_area), dtype=np.int64)
for (f, _), n in node_id.items():
    node_frame[n] = f

# Candidate links are collected first and applied strongest-first. A merge is
# refused if both clusters already own a segment in the same frame: SAM2 put
# them side by side in that frame, so they are different objects (cannot-link).
edges = []   # (score, a, b, kind)
for (a, b), s in nn_count.items():
    if a >= b or node_area[a] < MIN_AREA or node_area[b] < MIN_AREA:
        continue
    va = nf_count[(a, node_frame[b])]
    vb = nf_count[(b, node_frame[a])]
    if va < MV_MIN_POINTS or vb < MV_MIN_POINTS:
        continue
    score = min(s / va, nn_count[(b, a)] / vb)
    if score >= MV_THRESH:
        edges.append((score, a, b, 0))

for f in tqdm(range(len(half) - 1), desc="temporal"):
    for g in range(f + 1, min(f + 1 + T_GAP, len(half))):
        x, y = half[f].ravel(), half[g].ravel()
        m = (x != 0) & (y != 0)
        pair, cnt = np.unique(x[m].astype(np.int64) * 65536 + y[m], return_counts=True)
        for pv, c in zip(pair, cnt):
            la, lb = int(pv // 65536), int(pv % 65536)
            a, b = node_id[(f, la)], node_id[(g, lb)]
            if min(node_area[a], node_area[b]) < MIN_AREA:
                continue
            score = min(c / node_area[a], c / node_area[b])
            if score >= (T_SAMEID if la == lb else T_THRESH):
                edges.append((score, a, b, 1))

frames = {i: {int(node_frame[i])} for i in range(len(node_area))}


def try_union(a, b, tol=0.0):
    """Merge unless the clusters share more than tol of the smaller one's frames."""
    a, b = uf.find(a), uf.find(b)
    if a == b:
        return False
    if len(frames[a]) < len(frames[b]):
        a, b = b, a
    if len(frames[b] & frames[a]) > tol * len(frames[b]):
        return False
    uf.p[b] = a
    frames[a] |= frames.pop(b)
    return True


uf = UF(len(node_area))
edges.sort(key=lambda e: -e[0])
acc = [0, 0]
rej = [0, 0]
for score, a, b, kind in tqdm(edges, desc="link"):
    if uf.find(a) == uf.find(b):
        continue
    if try_union(a, b):
        acc[kind] += 1
    else:
        rej[kind] += 1
print(f"links accepted  multi-view {acc[0]}  temporal {acc[1]}")
print(f"links refused by cannot-link  multi-view {rej[0]}  temporal {rej[1]}")

# ---- cluster-level merge by 3D voxel overlap (loop closure) ----------------------
# COLMAP matched the video sequentially, so a revisited region gets new 3D points
# rather than extending old tracks. We compare where clusters sit in space: each 3D
# point votes its majority cluster into a voxel, and clusters occupying the same
# voxels are merged (still subject to the cannot-link frame test).
xyz = {pid: rec.points3D[pid].xyz for pid in tracks}
for it in range(5):
    roots = np.array([uf.find(i) for i in range(len(node_area))])
    vox = defaultdict(set)        # cluster -> voxels
    vox_cl = defaultdict(set)     # voxel -> clusters
    for pid, tr in tracks.items():
        cs = [roots[n] for _, n in tr if n >= 0]
        if len(cs) < 2:
            continue
        v, c = np.unique(cs, return_counts=True)
        if c.max() / len(cs) < 0.5:
            continue
        cl = int(v[c.argmax()])
        key = tuple(np.floor(xyz[pid] / VOXEL).astype(int))
        vox[cl].add(key)
        vox_cl[key].add(cl)
    shared = defaultdict(int)
    for cls in vox_cl.values():
        cls = sorted(cls)
        for i1 in range(len(cls)):
            for i2 in range(i1 + 1, len(cls)):
                shared[(cls[i1], cls[i2])] += 1
    cands = []
    for (c1, c2), s_ in shared.items():
        small = min(len(vox[c1]), len(vox[c2]))
        if s_ >= CL_MIN_VOXELS and s_ / small >= CL_THRESH:
            cands.append((s_ / small, c1, c2))
    merged = sum(try_union(c1, c2, CL_FRAME_TOL) for _, c1, c2 in sorted(cands, reverse=True))
    print(f"voxel merge pass {it}: {merged} merges ({len(cands)} candidates)")
    if merged == 0:
        break

# ---- assign global IDs by total area ------------------------------------------
roots = np.array([uf.find(i) for i in range(len(node_area))])
root_area = defaultdict(int)
for r, a in zip(roots, node_area):
    root_area[r] += a
ranked = sorted(root_area, key=root_area.get, reverse=True)
gid = {r: k + 1 for k, r in enumerate(ranked[: MAX_CLASSES - 2])}
covered = sum(root_area[r] for r in gid) / node_area.sum()
print(f"{len(ranked)} global objects; keeping {len(gid)} (cover {covered:.1%} of labelled pixels)")

os.makedirs(OUT, exist_ok=True)
for f, name in enumerate(tqdm(names, desc="write")):
    h = half[f]
    lut = {}
    for l in np.unique(h):
        l = int(l)
        lut[l] = 0 if l == 0 else gid.get(roots[node_id[(f, l)]], IGNORE)
    out = np.zeros_like(h, dtype=np.uint8)
    for l, g in lut.items():
        out[h == l] = g
    Image.fromarray(out).save(os.path.join(OUT, name))

# ---- consistency report ------------------------------------------------------------
def point_consistency(label_of):
    agree = total = 0
    for tr in tracks.values():
        labs = [label_of(f, n) for f, n in tr]
        labs = [l for l in labs if l != 0]
        if len(labs) < 2:
            continue
        v, c = np.unique(labs, return_counts=True)
        agree += c.max()
        total += len(labs)
    return agree / max(total, 1)

inv = {n: l for (f, l), n in node_id.items()}
before = point_consistency(lambda f, n: 0 if n < 0 else inv[n])
after = point_consistency(lambda f, n: 0 if n < 0 else gid.get(roots[n], 0))
print(f"ignored pixels: {1 - covered:.1%} of labelled pixels")
print(f"3D-point label consistency (majority agreement): before {before:.3f}  after {after:.3f}")
