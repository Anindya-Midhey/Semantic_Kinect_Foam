"""Extract one semantic object as a white-background orbit video.

This script is independent of ``scene_editing_anindya.py``.  Use the same
object ID that was selected in the GUI, but this script loads the original
checkpoint and isolates that object instead of removing it from the scene.

Example:
    python Vis_ext.py -c ../output/room_fixed/config.yaml --object_id 22

The result is written as ``../Extract_vdo/22.mp4``.  The intermediate PNG
frames are kept in a temporary directory and are removed after encoding.
"""

import os
import tempfile
import warnings
from pathlib import Path

import configargparse
import numpy as np
import torch

from configs import (
    ClassifierParams,
    DatasetParams,
    ModelParams,
    OptimizationParams,
    PipelineParams,
)
from data_loader import DataHandler
from render_video import build_cameras, compute_object_center, render_object
from utils import load_checkpoint


PROJECT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "Extract_vdo"
POINT_CLASSIFICATION_BATCH_SIZE = 65_536

warnings.filterwarnings("ignore")
torch.manual_seed(42)
np.random.seed(42)


def classify_scene_points(features, classifier, classifier_args):
    """Classify scene points in batches so a large checkpoint fits in GPU memory."""
    labels = []
    semantic_features = features[..., -classifier_args.input_dim:]

    with torch.no_grad():
        for start in range(0, semantic_features.shape[0], POINT_CLASSIFICATION_BATCH_SIZE):
            batch = semantic_features[start:start + POINT_CLASSIFICATION_BATCH_SIZE]
            labels.append(classifier(batch).argmax(dim=-1))

    return torch.cat(labels, dim=0)


def build_parser():
    parser = configargparse.ArgParser(
        description="Render one selected semantic object on a white background."
    )
    parser.add_argument("-c", "--config", required=True, is_config_file=True,
                        help="Checkpoint configuration, for example ../output/room_fixed/config.yaml")
    parser.add_argument("--object_id", required=True, type=int,
                        help="Object/class ID selected in the GUI")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help="Directory for the final <object_id>.mp4 file")
    parser.add_argument("--trajectory_type", default="360",
                        choices=["360", "firstcam", "spiral"],
                        help="Camera path; 360 matches the existing scene-editing video")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--n_frames", type=int, default=200)
    parser.add_argument("--radius", type=float, default=3.5)
    parser.add_argument("--fov", type=float, default=0.7)
    parser.add_argument("--height", type=float, default=0.8)
    parser.add_argument("--forward_push", type=float, default=0.0)
    parser.add_argument("--n_rots", type=int, default=2)

    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    optimization_params = OptimizationParams(parser)
    dataset_params = DatasetParams(parser)
    classifier_params = ClassifierParams(parser)
    return parser, model_params, pipeline_params, optimization_params, dataset_params, classifier_params


def main():
    (parser, model_params, pipeline_params, optimization_params,
     dataset_params, classifier_params) = build_parser()
    args = parser.parse_args()

    if args.n_frames < 1:
        parser.error("--n_frames must be at least 1")
    if args.fps < 1:
        parser.error("--fps must be at least 1")
    if args.radius <= 0:
        parser.error("--radius must be greater than 0")

    device = torch.device("cuda")
    model_args = model_params.extract(args)
    pipeline_args = pipeline_params.extract(args)
    optimizer_args = optimization_params.extract(args)
    dataset_args = dataset_params.extract(args)
    classifier_args = classifier_params.extract(args)

    run_dir = Path(args.config).resolve().parent
    checkpoint_dir = run_dir / "checkpoints"
    model, classifier = load_checkpoint(
        model_args,
        classifier_args,
        optimizer_args,
        pipeline_args,
        device,
        str(checkpoint_dir),
        pipeline_args.chpt_iter,
        eval=True,
    )

    train_handler = DataHandler(dataset_args, rays_per_batch=0, device=device)
    train_handler.reload(split="train", downsample=min(dataset_args.downsample))

    _, features, _, _ = model.get_trace_data()
    point_labels = classify_scene_points(features, classifier, classifier_args)
    matching_points = (point_labels == args.object_id).sum().item()
    if matching_points == 0:
        raise ValueError(
            f"Object ID {args.object_id} was not found in this checkpoint. "
            "Select an ID from the GUI and use that exact value."
        )

    object_center = compute_object_center(model, point_labels, [args.object_id])
    cameras = build_cameras(
        args.trajectory_type, model, object_center, train_handler, args
    )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_video = output_dir / f"{args.object_id}.mp4"
    video_name = f"object_{args.object_id}"

    print(f"[EXTRACT] Object ID {args.object_id}: {matching_points} scene points")
    print(f"[EXTRACT] Rendering {args.n_frames} frames on a white background")

    # render_object already performs the semantic masking and white-background
    # composition used by the existing scene-editing workflow.  Rendering into
    # a temporary folder leaves Extract_vdo with only the requested MP4.
    with tempfile.TemporaryDirectory(prefix=f".extract_{args.object_id}_", dir=output_dir) as temp_dir:
        render_object(
            model,
            classifier,
            classifier_args,
            cameras,
            [args.object_id],
            temp_dir,
            video_name,
            args.fps,
        )

        encoded_video = Path(temp_dir) / f"{video_name}_obj" / f"{video_name}_obj.mp4"
        if not encoded_video.is_file():
            raise RuntimeError(
                "The object frames were rendered, but ffmpeg did not create the MP4. "
                "Install ffmpeg and run the command again."
            )
        os.replace(encoded_video, output_video)

    print(f"[EXTRACT] Saved -> {output_video}")


if __name__ == "__main__":
    main()
