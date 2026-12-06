# Semantic Foam on the Kinect room capture: fixed run

This folder is a corrected re-run of the stu1 Semantic Foam training. The original
`../semanticfoam/` and `../server_transfer/` are untouched.

## What was wrong

1. **Segmentation IDs were not consistent across frames (main problem).** `object_mask_2`
   was a copy of raw SAM2 masks. The same object got different IDs from frame to frame
   (only 33% of COLMAP 3D points had a consistent label across their views). Semantic Foam
   trains a fixed classifier with cross-entropy, so it needs one global ID per object
   across all frames, which is what DEVA provides in the paper. With inconsistent IDs the
   seg loss plateaued at ~1.7 nats and predictions were speckled.
2. **`tv_lambda: 0`** switched off the Voronoi-neighbourhood regulariser, the core of the method.
3. **`final_points: 600000`** was too few for 2,415 training frames (reference configs use 2–4M).
4. `test.py` writes next to the config it is given. Run it on `output/<run>/config.yaml`,
   not `configs/own_dataset.yaml`, otherwise results land in `configs/`.

## What was done

- `data/`: symlinks to `images`, `images_2` and `sparse` in `server_transfer`, plus a new
  **`object_mask_2`** made by `tools/relabel_consistent.py`. That script links per-frame
  SAM2 segments into global objects using:
  - shared COLMAP 3D points (mutual-dominance test)
  - pixel overlap between nearby frames
  - voxel overlap in 3D for loop closure (sequential COLMAP tracks never span a revisit)

  A **cannot-link rule** stops two segments that appear together in one frame from merging.
  The 254 largest objects get IDs 1–254, background is 0, and unlinkable fragments are
  255 (ignored by the loss). 3D label consistency went from 0.33 to 0.97.
- `code/`: a copy of the Python layer (the compiled `radfoam` extension is still used from
  `../semanticfoam/src`). The only changes are:
  - `radfoam_model/losses.py`: `ignore_index=255`
  - `train.py`: fixed normaliser `num_classes`
  - `configs/room_fixed.yaml`: `tv_lambda 300`, `final_points 2M`, batch 900k
  - new `eval_seg.py`: segmentation metrics on the test split
- `output/room_fixed/`: the new run. `output/student_baseline/` holds the old checkpoint
  (symlinked) and its re-evaluation.

## Results (345 test views, every 8th frame; seg metrics on 173 of them)

| | Student run | Fixed run |
|---|---|---|
| Seg pixel accuracy (majority-mapped) | 0.330 | **0.768** |
| Seg mIoU (majority-mapped) | 0.009 | **0.345** |
| PSNR | **27.12** | 26.61 |
| SSIM | 0.879 | **0.886** |
| LPIPS ↓ | 0.371 | **0.331** |
| Final train seg CE (nats) | 1.67 | 0.48 |

Segmentation is scored against the relabelled masks. There are no hand-drawn
`segmentation_labels/`, so these are not the paper's IoU numbers. "Mapped" maps each
predicted class to its majority GT class, so the old run's arbitrary IDs get a fair score.

Known limitations:
- The table still splits into two IDs across one revisit.
- The moving person cannot be modelled by a static scene.
- PSNR is 0.5 dB lower while SSIM and LPIPS are better. This is worth an ablation
  (`tv_lambda` 100/300, points 2M vs 4M).

## Reproduce

```bash
source ../venv/bin/activate
python tools/relabel_consistent.py data           # ~10 min, writes data/object_mask_2
cd code
python train.py -c configs/room_fixed.yaml        # ~3 h on the A100
python test.py -c ../output/room_fixed/config.yaml
python eval_seg.py -c ../output/room_fixed/config.yaml
```

## Interactive viewer (FoamViz)

A browser viewer that renders the real model on the GPU from any viewpoint: orbit, pan, zoom,
fly with WASD/QE, RGB or segmentation, isolate one object, and near-clip to see past floaters.

```bash
cd code
python -m foam_viewer.server -c ../output/room_fixed/config.yaml --port 8765
```

The server binds to 127.0.0.1 only. Reach it through a tunnel: the VS Code **Ports** tab
(forward 8765), or `ssh -L 8765:localhost:8765 <server>`. Then open http://localhost:8765.
To view another run, point `-c` at its `config.yaml`. Frames take ~30 ms at 480×270 while
dragging and ~70 ms at 960×540 when you let go. The server holds about 12 GB of GPU memory
while running; stop it with `pkill -f foam_viewer.server`.

`render_path.py` renders mp4s along the real capture path (`output/<run>/videos/`).
