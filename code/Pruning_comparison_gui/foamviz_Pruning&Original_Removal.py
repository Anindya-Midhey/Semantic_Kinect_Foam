"""Live Semantic Foam removal and pruning comparison for one object ID."""

import argparse
from contextlib import asynccontextmanager
import math
import os
from pathlib import Path
import sys
from threading import Lock, Timer
import webbrowser


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(REPO / "code"))

import cv2
import numpy as np
import pycolmap
import radfoam
import torch
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field, FiniteFloat

from data_loader import get_up
import pruning_bgd_anindya as pruning
from utils import load_checkpoint


KERNEL_CELLS = 2
MASK_PAD = 2
MAX_FOOTPRINT_FRACTION = 0.15


class Camera(BaseModel):
    pos: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    target: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    w: int = Field(default=960, ge=64, le=1920)
    h: int = Field(default=540, ge=36, le=1080)
    near: FiniteFloat = Field(default=0, ge=0)


class Frame(Camera):
    compare: bool = False
    quality: int = Field(default=85, ge=30, le=95)


class Pick(Camera):
    x: FiniteFloat = Field(ge=0)
    y: FiniteFloat = Field(ge=0)
    removed: bool = False


class Renderer:
    def __init__(self, config, object_id, data_path):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Use the project's RadFoam GPU environment.")

        model_args, pipeline, optimizer, dataset, self.classifier_args = (
            pruning._load_project_parameters(config)
        )
        max_id = min(self.classifier_args.num_classes, 256) - 1
        if not 0 <= object_id <= max_id:
            raise ValueError(f"Object ID must be between 0 and {max_id}.")
        self.object_ids = [object_id]
        checkpoint_dir = config.parent / "checkpoints"
        iteration = pipeline.chpt_iter
        suffix = "" if iteration in ("full", "final") else f"_{iteration}"
        for stem in ("model", "classifier"):
            checkpoint = checkpoint_dir / f"{stem}{suffix}.pt"
            if not checkpoint.is_file():
                raise FileNotFoundError(f"Missing checkpoint {checkpoint}")

        dataset_dir = Path(data_path or dataset.data_path).expanduser() / dataset.scene
        sparse = dataset_dir / "sparse" / "0"
        if not sparse.is_dir():
            raise FileNotFoundError(f"Missing COLMAP reconstruction {sparse}. Set --data_path to the dataset.")
        reconstruction = pycolmap.Reconstruction(str(sparse))
        images = sorted(reconstruction.images.values(), key=lambda image: image.name)
        if not images:
            raise ValueError(f"No registered camera poses in {sparse}.")
        intrinsics = reconstruction.cameras[images[0].camera_id]
        self.focal_over_w = intrinsics.focal_length_x / intrinsics.width
        poses = torch.from_numpy(np.stack([image.cam_from_world.inverse().matrix() for image in images])).float()
        captures = [{"name": image.name, "pos": pose[:3, 3].tolist(), "forward": pose[:3, 2].tolist()}
                    for image, pose in list(zip(images, poses))[::10]]
        # Match the training camera split used by the pruning script without loading images or masks.
        train_poses = poses[torch.arange(len(poses)) % 8 != 0]
        up = get_up(train_poses if len(train_poses) else poses)
        if not torch.isfinite(up).all() or up.norm() < 1e-8:
            raise ValueError("Cannot estimate the scene's up direction from the COLMAP poses.")
        up = up / up.norm()
        self.scene_up = up.numpy().astype(np.float64)

        self.device = torch.device("cuda")
        self.up = up.to(self.device)
        self.lock = Lock()
        self.model, self.classifier = load_checkpoint(
            model_args, self.classifier_args, optimizer, pipeline, self.device,
            str(checkpoint_dir), iteration, eval=True,
        )
        extent, focus, restored, added = self.prepare_scenes()
        self.info = {
            "object_id": object_id, "run": config.parent.name, "captures": captures,
            "focal_over_w": self.focal_over_w, "up": up.tolist(), "extent": extent,
            "initial_capture": self.initial_capture(captures, focus, extent),
        }
        print(f"[SUPPORT] {len(self.plans)} contact surfaces, {restored} restored sites, {added} new sites", flush=True)
        if not self.plans:
            print("No reliable contact surface was fitted. Showing the restored background.", flush=True)

    @staticmethod
    def initial_capture(captures, focus, extent):
        offset = focus - np.asarray([capture["pos"] for capture in captures])
        distance = np.linalg.norm(offset, axis=1)
        forward = np.asarray([capture["forward"] for capture in captures])
        alignment = np.sum(offset * forward, axis=1) / distance.clip(min=1e-6)
        # Prefer a capture facing the footprint while keeping the room in view.
        score = alignment.clip(min=0) ** 8 / distance.clip(min=max(extent * 0.1, 0.1))
        return int(score.argmax())

    @torch.no_grad()
    def prepare_scenes(self):
        model = self.model
        points = model.primal_points.detach().cpu().numpy()
        lo, hi = np.percentile(points, [5, 95], axis=0)
        extent = float(np.linalg.norm(hi - lo))
        point_features = model.identity_encoding[..., -self.classifier_args.input_dim:]
        labels = torch.cat([self.classifier(batch).argmax(dim=-1) for batch in point_features.split(65536)])
        target = labels == self.object_ids[0]
        if not target.any():
            raise ValueError(f"Object ID {self.object_ids[0]} has no classified points in this checkpoint.")
        target_points = points[target.cpu().numpy()]

        print(f"[PRUNE] Fitting support for object {self.object_ids[0]}", flush=True)
        self.plans = pruning._plan_contact_repairs(
            points, labels.cpu().numpy(), model.get_primal_density().cpu().numpy().reshape(-1),
            self.object_ids, self.scene_up, kernel_cells=KERNEL_CELLS,
        )
        focus_points = np.concatenate([plan["contact_points"] for plan in self.plans]) if self.plans else target_points
        focus = np.median(focus_points, axis=0)
        self.surface_ids = sorted({int(plan["surface_label"]) for plan in self.plans})
        self.original = pruning._capture_render_state(model, copy_topology=True) if self.plans else None
        adjacency = model.point_adjacency
        # Torch 2.5 cannot advanced-index CUDA uint32 tensors. Keep the native
        # topology for ray tracing, and give the halo helper an indexable view.
        model.point_adjacency = adjacency.long()
        try:
            halo_ids = pruning._removal_halo(model, target)
        finally:
            model.point_adjacency = adjacency
        halo_points = model.primal_points[halo_ids].detach()
        original_attributes = {
            name: getattr(model, name).detach()
            for name in ("density", "att_dc", "att_sh", "identity_encoding")
        }
        print(f"[REMOVE] Rebuilding the scene after removal of object {self.object_ids[0]}", flush=True)
        model.remove_points(target, density_thresh=0.01)
        self.removed = pruning._capture_render_state(model, copy_topology=True)
        restored, added = pruning._apply_contact_repairs(model, self.plans, original_attributes, halo_ids, halo_points)
        self.repaired = pruning._capture_render_state(model) if restored or added else self.removed
        return extent, focus, restored, added

    def camera_rays(self, request, pixel=None):
        pos = torch.tensor(request.pos, device=self.device, dtype=torch.float32)
        offset = torch.tensor(np.subtract(request.target, request.pos), device=self.device, dtype=torch.float32)
        distance = offset.norm()
        if not torch.isfinite(distance) or distance < 1e-6:
            raise HTTPException(status_code=422, detail="The camera needs a distinct position and target.")
        forward = offset / distance
        right = torch.linalg.cross(forward, self.up)
        if right.norm() < 1e-6:
            fallback = torch.tensor([1.0, 0.0, 0.0], device=self.device)
            if forward[0].abs() > 0.9:
                fallback = torch.tensor([0.0, 0.0, 1.0], device=self.device)
            right = torch.linalg.cross(forward, fallback)
        right = right / right.norm()
        camera_up = torch.linalg.cross(right, forward)
        focal = self.focal_over_w * request.w
        if pixel is None:
            xs = torch.arange(request.w, device=self.device) + 0.5
            ys = torch.arange(request.h, device=self.device) + 0.5
            ys, xs = torch.meshgrid(ys, xs, indexing="ij")
        else:
            xs, ys = (torch.tensor([coord], device=self.device) for coord in pixel)
        directions = (forward + ((xs - request.w / 2) / focal)[..., None] * right
                      - ((ys - request.h / 2) / focal)[..., None] * camera_up)
        directions = torch.nn.functional.normalize(directions, dim=-1)
        rays = torch.cat((pos + directions * request.near, directions), dim=-1).reshape(-1, 6)
        camera = {
            "position": request.pos, "forward": forward.cpu().numpy(), "right": right.cpu().numpy(),
            "up": camera_up.cpu().numpy(), "fov": 2 * math.atan(request.h / (2 * focal)),
        }
        return rays, camera

    def start_cells(self, scene, rays, near):
        origins = rays[:, :3] if near else rays[:1, :3]
        return radfoam.nn(scene["primal_points"], scene["aabb_tree"], origins.contiguous())

    def trace(self, scene, rays, request, with_depth=False):
        pruning._restore_render_state(self.model, scene)
        quantiles = torch.full((len(rays), 1), 0.5, device=self.device) if with_depth else None
        rgba, _, depth, *_ = self.model(rays, self.start_cells(scene, rays, request.near), depth_quantiles=quantiles)
        return rgba, depth

    @staticmethod
    def to_bgr(rgba, height, width):
        rgb = (rgba[..., :3] + (1 - rgba[..., 3:4])).clamp(0, 1).reshape(height, width, 3)
        return cv2.cvtColor((rgb.cpu().numpy() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def trace_labeled(self, scene, rays, request):
        pruning._restore_render_state(self.model, scene)
        return pruning._render_arrays(
            self.model, self.classifier, self.classifier_args, rays,
            self.start_cells(scene, rays, request.near), request.h, request.w,
        )

    def project_contacts(self, camera, height, width):
        projected = []
        for plan in self.plans:
            region = pruning._project_contact_region(plan["contact_points"], camera, height, width, halo_pixels=0)
            if region.any():
                cell_pixels = pruning._projected_cell_spacing(plan, camera, height, width)
                projected.append((plan, region, cell_pixels))
        return projected

    def repair_frame(self, request, rays, camera, projected):
        _, original_seg, original_depth = self.trace_labeled(self.original, rays, request)
        original_target = pruning._post_removal_target_mask(original_seg, self.object_ids)
        raw_rgba, raw_depth = self.trace(self.removed, rays, request, with_depth=True)
        geometry_rgb, geometry_seg, _ = self.trace_labeled(self.repaired, rays, request)

        # Apply the video's visibility and appearance steps to the current live camera.
        regions = np.zeros((request.h, request.w), dtype=bool)
        visible_fringe = np.zeros_like(regions)
        ring_width = 6
        for plan, region, cell_pixels in projected:
            halo = int(np.ceil(KERNEL_CELLS * cell_pixels)) + MASK_PAD
            ring_width = max(ring_width, int(np.ceil(3 * cell_pixels)) + 4)
            adaptive_halo = int(np.ceil(np.sqrt(np.count_nonzero(region)) * 0.10))
            region = pruning._dilate(region > 0, max(halo, adaptive_halo))
            vicinity = pruning._dilate(region, max(1, adaptive_halo * 2))
            region |= vicinity & original_target
            fringe = int(np.clip(np.sqrt(np.count_nonzero(region)) * 0.36, 5, 72))
            visible = pruning._visible_contact_mask(
                pruning._dilate(region, fringe), plan["contact_points"], self.scene_up, camera, rays, raw_depth,
                plane_normal=plan["normal"], plane_offset=plan["plane_offset"], spacing=plan["spacing"],
                original_depth=original_depth, original_target=original_target,
            )
            regions |= region & visible
            visible_fringe |= visible

        if regions.any():
            mask, _, _ = pruning._post_removal_mask(
                geometry_rgb, geometry_seg, self.object_ids, MASK_PAD, MAX_FOOTPRINT_FRACTION,
                contact_region=regions, surface_ids=self.surface_ids, ring_width=ring_width,
                original_target=original_target,
            )
            mask = pruning._extend_discoloured_edges(
                geometry_rgb, geometry_seg, mask, visible_fringe, self.surface_ids, MAX_FOOTPRINT_FRACTION,
            )
            geometry_rgb, _, _ = pruning._complete_footprints_from_surroundings(
                geometry_rgb, geometry_seg, mask, self.object_ids, 5.0, cv2.INPAINT_TELEA,
                surface_ids=self.surface_ids,
            )
        return geometry_rgb, raw_rgba

    @torch.no_grad()
    def frame(self, request):
        with self.lock:
            rays, camera = self.camera_rays(request)
            projected = self.project_contacts(camera, request.h, request.w)
            if projected:
                repaired, raw = self.repair_frame(request, rays, camera, projected)
            else:
                rgba, _ = self.trace(self.repaired, rays, request)
                repaired = self.to_bgr(rgba, request.h, request.w)
                if request.compare:
                    raw = rgba if self.repaired is self.removed else self.trace(self.removed, rays, request)[0]
            if request.compare:
                removed = self.to_bgr(raw, request.h, request.w)
                repaired = np.concatenate((repaired, removed), axis=1)
        ok, jpeg = cv2.imencode(".jpg", repaired, [cv2.IMWRITE_JPEG_QUALITY, request.quality])
        if not ok:
            raise RuntimeError("Could not encode the rendered frame.")
        return jpeg.tobytes()

    @torch.no_grad()
    def pick(self, request):
        if request.x >= request.w or request.y >= request.h:
            raise HTTPException(status_code=422, detail="The selected pixel is outside the view.")
        with self.lock:
            rays, _ = self.camera_rays(request, pixel=(request.x, request.y))
            scene = self.removed if request.removed else self.repaired
            _, depth = self.trace(scene, rays, request, with_depth=True)
            hit = float(depth.reshape(-1)[0])
            if not math.isfinite(hit) or hit <= 0:
                return {"point": None}
            return {"point": (rays[0, :3] + hit * rays[0, 3:]).tolist()}


def build_app(renderer, browser_url=None):
    @asynccontextmanager
    async def lifespan(_app):
        timer = None
        if browser_url:
            timer = Timer(0.5, webbrowser.open, args=(browser_url,))
            timer.daemon = True
            timer.start()
        try:
            yield
        finally:
            if timer:
                timer.cancel()

    app = FastAPI(lifespan=lifespan)

    @app.get("/")
    def index():
        return FileResponse(HERE / "index.html")

    @app.get("/api/info")
    def info():
        return renderer.info

    @app.post("/api/render")
    def render(request: Frame):
        return Response(renderer.frame(request), media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/pick")
    def pick(request: Pick):
        return renderer.pick(request)

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--object_id", "--object-id", type=int, required=True, help="Object to remove and compare.")
    parser.add_argument("-c", "--config", type=Path, default=pruning.DEFAULT_CONFIG, help="Trained run config.")
    parser.add_argument("--data_path", type=Path, help="Override the dataset path in the config.")
    parser.add_argument("--port", type=int, default=8766)
    local_desktop = bool(os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")) and not os.getenv("SSH_CONNECTION")
    parser.add_argument("--open", action=argparse.BooleanOptionalAction, default=local_desktop,
                        help="Open the browser automatically. Enabled by default on a local desktop.")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    config = args.config.expanduser().resolve()
    if not config.is_file():
        parser.error(f"Config does not exist: {config}")
    try:
        renderer = Renderer(config, args.object_id, args.data_path)
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))
    url = f"http://127.0.0.1:{args.port}"
    print(f"FoamViz for object {args.object_id} ready at {url}", flush=True)
    uvicorn.run(build_app(renderer, url if args.open else None), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
