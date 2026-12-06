"""Render RGB and segmentation videos along the real capture path.

test.py's synthetic orbits can pass through walls in an indoor scene, so this
follows the recorded Kinect camera poses instead (every --step-th frame, in time order).

usage: python render_path.py -c ../output/room_fixed/config.yaml [--step 4] [--fps 30]
writes <run>/videos/{path_rgb,path_seg,path_side_by_side}.mp4
"""
import os
import subprocess

import configargparse
import numpy as np
import pycolmap
import torch
from PIL import Image
from tqdm import tqdm

from configs import *
from data_loader.colmap import get_cam_ray_dirs
from radfoam_model.utils import visualize_obj
from utils import load_checkpoint


def ffmpeg_writer(path, w, h, fps):
    return subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", "-crf", "18", path],
        stdin=subprocess.PIPE)


def main():
    parser = configargparse.ArgParser()
    parser.add_argument("-c", "--config", is_config_file=True)
    parser.add_argument("--step", type=int, default=4, help="use every k-th capture frame")
    parser.add_argument("--fps", type=int, default=30)
    groups = [ModelParams(parser), PipelineParams(parser), OptimizationParams(parser),
              DatasetParams(parser), ClassifierParams(parser)]
    args, _ = parser.parse_known_args()
    model_args, pipeline_args, optimizer_args, dataset_args, classifier_args = [
        g.extract(args) for g in groups]
    device = torch.device("cuda")

    run_dir = os.path.dirname(args.config)
    model, classifier = load_checkpoint(model_args, classifier_args, optimizer_args, pipeline_args,
                                        device, os.path.join(run_dir, "checkpoints"), "full", eval=True)

    data_dir = os.path.join(dataset_args.data_path, dataset_args.scene)
    ds = min(dataset_args.downsample)
    rec = pycolmap.Reconstruction(os.path.join(data_dir, "sparse/0"))
    images = sorted(rec.images.values(), key=lambda im: im.name)[::args.step]
    w, h = Image.open(os.path.join(data_dir, f"images_{ds}", images[0].name)).size
    camera = list(rec.cameras.values())[0]
    camera.rescale(w, h)
    cam_dirs = get_cam_ray_dirs(camera)

    out_dir = os.path.join(run_dir, "videos")
    os.makedirs(out_dir, exist_ok=True)
    writers = {
        "rgb": ffmpeg_writer(os.path.join(out_dir, "path_rgb.mp4"), w, h, args.fps),
        "seg": ffmpeg_writer(os.path.join(out_dir, "path_seg.mp4"), w, h, args.fps),
        "sbs": ffmpeg_writer(os.path.join(out_dir, "path_side_by_side.mp4"), 2 * w, h, args.fps),
    }

    points, _, _, _ = model.get_trace_data()
    with torch.no_grad():
        for im in tqdm(images):
            c2w = torch.tensor(im.cam_from_world.inverse().matrix(), dtype=torch.float32)
            dirs = torch.einsum("ij,kj->ik", cam_dirs, c2w[:, :3])
            rays = torch.cat([c2w[:, 3] + torch.zeros_like(dirs), dirs], -1).reshape(h, w, 6).to(device)
            start = model.get_starting_point(rays[None, 0, 0], points, model.aabb_tree)[0]

            out, seg_out, *_ = model(rays, start)
            opacity = out[..., -1:]
            rgb = (out[..., :3] + (1 - opacity)).clip(0, 1)   # white background, as in training
            rgb = (rgb.cpu().numpy() * 255).astype(np.uint8)

            feats = seg_out[..., -classifier_args.input_dim:].reshape(-1, classifier_args.input_dim)
            pred = torch.cat([classifier(feats[j:j + 65536]).argmax(-1)
                              for j in range(0, feats.shape[0], 65536)]).reshape(h, w).cpu().numpy()
            seg = visualize_obj(pred, classifier_args.num_classes).astype(np.uint8)

            writers["rgb"].stdin.write(rgb.tobytes())
            writers["seg"].stdin.write(seg.tobytes())
            writers["sbs"].stdin.write(np.concatenate([rgb, seg], 1).tobytes())

    for wr in writers.values():
        wr.stdin.close()
        wr.wait()
    print("wrote", out_dir)


if __name__ == "__main__":
    main()
