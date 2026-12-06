"""Segmentation metrics on the test split against the consistent labels in data/object_mask_2.

This dataset has no hand-drawn segmentation_labels/, so test.py cannot compute IoU.
Here each test view is rendered and compared to the relabelled SAM2 masks (255 ignored).
Different runs use different class IDs, so every run is also scored after mapping each
predicted class to its majority ground-truth class ("mapped"). That gives an old
checkpoint trained on inconsistent IDs a fair comparison.

usage: python eval_seg.py -c ../output/room_fixed/config.yaml [--data_path DIR] [--stride 2]
"""
import json
import os
import sys

import configargparse
import numpy as np
import torch

import radfoam
from configs import *
from data_loader import DataHandler
from utils import load_checkpoint

IGNORE = 255


def confusion(pred, gt, n=256):
    m = gt != IGNORE
    return np.bincount(pred[m].astype(np.int64) * n + gt[m], minlength=n * n).reshape(n, n)


def scores(cm):
    """cm[pred, gt] -> pixel accuracy and mIoU over GT classes present."""
    tp = np.diag(cm)
    gt_tot, pred_tot = cm.sum(0), cm.sum(1)
    present = gt_tot > 0
    iou = tp[present] / (gt_tot[present] + pred_tot[present] - tp[present])
    return float(tp.sum() / cm.sum()), float(iou.mean())


def main():
    parser = configargparse.ArgParser()
    parser.add_argument("-c", "--config", is_config_file=True)
    parser.add_argument("--stride", type=int, default=2, help="evaluate every k-th test view")
    parser.add_argument("--eval_segmentation", action="store_true")
    groups = [ModelParams(parser), PipelineParams(parser), OptimizationParams(parser),
              DatasetParams(parser), ClassifierParams(parser)]
    args, _ = parser.parse_known_args()
    model_args, pipeline_args, optimizer_args, dataset_args, classifier_args = [
        g.extract(args) for g in groups]
    device = torch.device("cuda")

    run_dir = os.path.dirname(args.config)
    model, classifier = load_checkpoint(model_args, classifier_args, optimizer_args, pipeline_args,
                                        device, os.path.join(run_dir, "checkpoints"), "full", eval=True)

    ds = min(dataset_args.downsample)
    rgb_h = DataHandler(dataset_args, rays_per_batch=0, device=device)
    rgb_h.reload(split="test", downsample=ds)
    dataset_args.dataset = "segment"
    seg_h = DataHandler(dataset_args, rays_per_batch=0, device=device)
    seg_h.reload(split="test", downsample=ds)
    assert rgb_h.image_names == seg_h.image_names

    rays = rgb_h.rays
    points, _, _, _ = model.get_trace_data()
    start_points = model.get_starting_point(rays[:, 0, 0].cuda(), points, model.aabb_tree)

    cm = np.zeros((256, 256), dtype=np.int64)
    with torch.no_grad():
        for i in range(0, rays.shape[0], args.stride):
            _, seg_out, _, _, _, _ = model(rays[i].cuda(), start_points[i])
            feats = seg_out[..., -classifier_args.input_dim:].reshape(-1, classifier_args.input_dim)
            pred = torch.cat([classifier(feats[j:j + 65536]).argmax(-1)
                              for j in range(0, feats.shape[0], 65536)]).cpu().numpy()
            gt = seg_h.rgbs[i].reshape(-1).numpy().astype(np.int64)
            cm += confusion(pred, gt)

    acc, miou = scores(cm)
    mapping = cm.argmax(1)                 # predicted class -> majority GT class
    cm_mapped = np.zeros_like(cm)
    np.add.at(cm_mapped, mapping, cm)
    acc_m, miou_m = scores(cm_mapped)
    res = {"run": run_dir, "views": len(range(0, rays.shape[0], args.stride)),
           "direct_acc": acc, "direct_mIoU": miou, "mapped_acc": acc_m, "mapped_mIoU": miou_m}
    print(json.dumps(res, indent=2))
    with open(os.path.join(run_dir, "seg_metrics.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
