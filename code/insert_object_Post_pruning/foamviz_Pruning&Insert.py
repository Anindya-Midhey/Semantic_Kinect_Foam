"""Live pointer-based Semantic Foam scene editor."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from threading import Lock, Thread

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "code"))

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
import numpy as np
from pydantic import BaseModel, Field, FiniteFloat
import torch
import uvicorn

import pruning_bgd_anindya as pruning


ATTRIBUTES = {
    "primal_points": "xyz",
    "density": "density",
    "att_dc": "color_dc",
    "att_sh": "color_sh",
    "identity_encoding": "identity_encoding",
}
KERNEL_CELLS = 2
MASK_PAD = 2
MAX_FOOTPRINT_FRACTION = 0.15
EXPORT_FPS = 30


class Camera(BaseModel):
    pos: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    target: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    w: int = Field(ge=80, le=1600)
    h: int = Field(ge=45, le=900)
    near: FiniteFloat = Field(default=0, ge=0)


class Mark(Camera):
    revision: int = Field(ge=0)
    x: FiniteFloat = Field(ge=0)
    y: FiniteFloat = Field(ge=0)


class Removal(BaseModel):
    object_id: int = Field(ge=0, lt=256)


class Insertion(BaseModel):
    object_id: int = Field(ge=0, lt=256)
    point: tuple[FiniteFloat, FiniteFloat, FiniteFloat]
    revision: int = Field(ge=0)


@dataclass
class Placement:
    object_id: int
    asset: dict
    base: np.ndarray
    position: np.ndarray
    bounds: tuple


def scene_basis(up):
    """Return two horizontal axes and the normalized scene-up axis as columns."""
    up = np.asarray(up, dtype=np.float64)
    norm = np.linalg.norm(up)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("The exported cameras do not define a valid scene up direction.")
    up = up / norm
    axis = np.eye(3)[np.argmin(np.abs(up))]
    horizontal = np.cross(up, axis)
    horizontal /= np.linalg.norm(horizontal)
    return np.column_stack((horizontal, np.cross(up, horizontal), up))


def object_inliers(points):
    """Filter isolated sites before measuring the object's bottom surface."""
    distance = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    median = np.median(distance)
    spread = np.median(np.abs(distance - median))
    return distance <= median + max(4.5 * spread, 0.2 * median, 1e-6)


def bottom_center(points, basis):
    """Use the middle of the lower band in both horizontal axes at its lowest level."""
    coordinates = np.asarray(points, dtype=np.float64) @ basis
    z = coordinates[:, 2]
    lowest = z.min()
    level = np.quantile(z, 0.10)
    base = coordinates[z <= max(level, lowest + 1e-7), :2]
    low, high = np.quantile(base, [0.05, 0.95], axis=0)
    return basis @ np.r_[(low + high) * 0.5, lowest]


def workspace_file(path, description):
    path = Path(path).expanduser().resolve()
    if not path.is_relative_to(REPO) or not path.is_file():
        raise ValueError(f"{description} must be a readable file inside {REPO}: {path}")
    return path


def load_cameras(config, camera_poses):
    """Recover the camera convention from the project's exported 360-degree views."""
    default = config.parent / "videos_edited" / "scene_360" / "scene_360.json"
    path = workspace_file(camera_poses or default, "Camera poses JSON")
    frames = json.loads(path.read_text())
    if not isinstance(frames, list) or not frames:
        raise ValueError(f"No camera poses in {path}.")
    poses = np.asarray([frame["world_view_transform"] for frame in frames], dtype=np.float64)
    fov = float(frames[0].get("fov", 0.7))
    if poses.shape != (len(frames), 4, 4) or not np.isfinite(poses).all() or not 0 < fov < math.pi:
        raise ValueError(f"Invalid camera matrices or field of view in {path}.")
    right, down, forward = (poses[:, :3, column] for column in range(3))
    _, vectors = np.linalg.eigh(right.T @ right + 0.02 * (forward.T @ forward))
    up = vectors[:, 0]
    if up @ down.sum(axis=0) > 0:
        up = -up
    stride = max(1, len(frames) // 32)
    captures = [
        {"name": f"View {index + 1}", "pos": pose[:3, 3].tolist(), "forward": pose[:3, 2].tolist()}
        for index, pose in enumerate(poses) if index % stride == 0
    ]
    orbit = [
        Camera(pos=tuple(pose[:3, 3]), target=tuple(pose[:3, 3] + pose[:3, 2]), w=960, h=540)
        for pose in poses
    ]
    return scene_basis(up), 9 / (32 * math.tan(fov * 0.5)), captures, orbit


def validate_export_path(path):
    if path.parent.is_symlink() or (path.parent.exists() and not path.parent.is_dir()):
        raise ValueError("The local output path must be a directory inside the editor folder.")
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"Cannot use {path.name} as an export folder.")
    if not path.exists():
        return
    for entry in path.iterdir():
        if entry.name == "rgb.mp4" and entry.is_file() and not entry.is_symlink():
            continue
        if entry.name == "rgb_img" and entry.is_dir() and not entry.is_symlink():
            if all(frame.is_file() and not frame.is_symlink() and
                   re.fullmatch(r"[1-9][0-9]*\.png", frame.name) for frame in entry.iterdir()):
                continue
        raise ValueError(f"Move {entry.name} out of {path.name} before rendering again.")


def write_orbit(path, orbit, render_frame, on_frame):
    """Write staged RGB PNGs and an MP4, then publish them together."""
    validate_export_path(path)
    path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=path.parent) as staging:
        staging = Path(staging)
        result = staging / "result"
        writer = pruning._FFmpegVideoWriter(result / "rgb.mp4", orbit[0].w, orbit[0].h, EXPORT_FPS)
        try:
            for index, camera in enumerate(orbit, 1):
                writer.write_bgr(render_frame(camera))
                on_frame(index)
        finally:
            writer.close()
        validate_export_path(path)
        previous = staging / "previous"
        if path.exists():
            path.rename(previous)
        try:
            result.rename(path)
        except OSError:
            if previous.exists():
                previous.rename(path)
            raise


def find_asset(config, object_id):
    names = (f"{object_id}.pt", f"obj_{object_id}.pt", f"object_{object_id}.pt")
    class_name = re.compile(rf"(?:^|[_-])class(?:\[\s*)?{object_id}(?:\s*\])?(?:$|[_-])")
    for directory in (HERE / "assets", HERE / "edit" / "assets", HERE / "show_edit" / "assets",
                      config.parent / "objects", config.parent / "assets"):
        if not directory.resolve().is_relative_to(REPO) or not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.pt")):
            if ((path.name in names or class_name.search(path.stem))
                    and path.resolve().is_relative_to(REPO) and path.is_file()):
                return path.resolve()
    return None


class Renderer:
    def __init__(self, config, camera_poses):
        if not torch.cuda.is_available():
            raise RuntimeError("Use the project's CUDA RadFoam environment to run the live viewer.")
        import radfoam
        from utils import load_checkpoint

        self.radfoam = radfoam
        self.config = config
        self.basis, self.focal_over_w, self.captures, self.orbit = load_cameras(config, camera_poses)
        self.scene_up = self.basis[:, 2].copy()
        self.device = torch.device("cuda")
        self.up = torch.as_tensor(self.scene_up, device=self.device, dtype=torch.float32)
        self.lock = Lock()
        model_args, pipeline, self.optimizer_args, _, self.classifier_args = pruning._load_project_parameters(config)
        self.pipeline_args = pipeline
        iteration = pipeline.chpt_iter
        suffix = "" if iteration in ("full", "final") else f"_{iteration}"
        checkpoint_dir = config.parent / "checkpoints"
        for name in ("model", "classifier"):
            workspace_file(checkpoint_dir / f"{name}{suffix}.pt", "Trained checkpoint")
        self.model, self.classifier = load_checkpoint(
            model_args, self.classifier_args, self.optimizer_args, pipeline, self.device,
            str(checkpoint_dir), iteration, eval=True,
        )
        self.original = pruning._capture_render_state(self.model, copy_topology=True)
        self.labels = None
        self.edited = self.original
        self.raw_removed = None
        self.removed_ids = ()
        self.plans = []
        self.placements = []
        self.revision = 0
        self.export_job = {"state": "idle"}
        with torch.no_grad():
            points = self.model.primal_points
            stride = max(1, len(points) // 160000)
            sample = points[::stride].detach().cpu().numpy().astype(np.float64)
            density = self.model.get_primal_density().reshape(-1)[::stride].cpu().numpy()
            valid = np.isfinite(sample).all(axis=1) & np.isfinite(density) & (density > 0.01)
            if valid.sum() < 16:
                raise ValueError("The checkpoint has too few visible sites to frame the scene.")
            sample = sample[valid] @ self.basis
        lo, hi = np.quantile(sample, [0.025, 0.975], axis=0)
        self.extent = max(float(np.linalg.norm(hi - lo)), 1e-3)
        self.center = self.basis @ ((lo + hi) * 0.5)

    def validate_id(self, object_id):
        limit = min(256, self.classifier_args.num_classes)
        if not 0 <= object_id < limit:
            raise ValueError(f"Object ID must be between 0 and {limit - 1}.")

    def classify_original(self):
        if self.labels is None:
            features = self.original["identity_encoding"][..., -self.classifier_args.input_dim:]
            self.labels = torch.cat([self.classifier(chunk).argmax(dim=-1)
                                     for chunk in features.split(65536)])
        return self.labels

    def load_asset(self, object_id):
        self.validate_id(object_id)
        path = find_asset(self.config, object_id)
        if path is None:
            selected = self.classify_original() == object_id
            tensors = {key: self.original[key][selected] for key in ATTRIBUTES}
            source = f"checkpoint class {object_id}"
        else:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if not isinstance(saved, dict) or any(not torch.is_tensor(saved.get(key))
                                                  for key in ATTRIBUTES.values()):
                raise ValueError(f"{path.name} must contain RadFoam geometry, appearance and semantic tensors.")
            tensors = {key: saved[stored] for key, stored in ATTRIBUTES.items()}
            source = str(path.relative_to(REPO))
        count = len(tensors["primal_points"])
        for key, value in tensors.items():
            expected = self.original[key]
            if value.shape != (count, *expected.shape[1:]):
                raise ValueError(f"{source} has incompatible {key} dimensions.")
        visible = torch.nn.functional.softplus(tensors["density"].reshape(-1).float(), beta=10) > 0.01
        valid = visible
        for value in tensors.values():
            valid = valid & torch.isfinite(value.flatten(1)).all(dim=1)
        if int(valid.sum()) < 8:
            raise ValueError(f"{source} has too few visible 3-D sites for insertion.")
        tensors = {key: value[valid] for key, value in tensors.items()}
        points = tensors["primal_points"].float().cpu().numpy().astype(np.float64)
        keep = object_inliers(points)
        if keep.sum() < 8:
            raise ValueError(f"{source} has too few connected object samples.")
        tensors = {key: value[torch.as_tensor(keep, device=value.device)] for key, value in tensors.items()}
        return {key: value.cpu() for key, value in tensors.items()}, bottom_center(points[keep], self.basis)

    def plan_repairs(self, object_ids, labels, target, halo):
        points = self.model.primal_points.detach().cpu().numpy()
        density = self.model.get_primal_density().reshape(-1).cpu().numpy()
        inputs = points, labels.cpu().numpy(), density, object_ids, self.scene_up
        plans = pruning._plan_contact_repairs(*inputs, kernel_cells=KERNEL_CELLS)
        fitted = {plan["object_id"] for plan in plans}
        hints = {}
        for object_id in object_ids:
            if object_id in fitted:
                continue
            adjacent = halo if len(object_ids) == 1 else pruning._removal_halo(self.model, labels == object_id)
            adjacent = adjacent[~target[adjacent]]
            counts = torch.bincount(labels[adjacent], minlength=self.classifier_args.num_classes)
            count, material = counts.max(dim=0)
            if int(material) != 0 and int(count) >= max(24, 0.65 * len(adjacent)):
                hints[object_id] = int(material)
        if hints:
            plans.extend(pruning._plan_contact_repairs(
                *inputs, kernel_cells=KERNEL_CELLS, surface_hints=hints
            ))
        return plans

    def insert_asset(self, asset, base, position):
        params = {key: value.to(device=self.device, dtype=getattr(self.model, key).dtype)
                  for key, value in asset.items()}
        translated = params["primal_points"] + torch.as_tensor(
            position - base, device=self.device, dtype=params["primal_points"].dtype
        )
        nearest = self.radfoam.nn(self.model.primal_points, self.model.aabb_tree,
                                  translated.contiguous()).long()
        separation = torch.linalg.vector_norm(self.model.primal_points[nearest] - translated, dim=1)
        keep = separation > max(self.extent * 1e-7, 1e-7)
        if not keep.any():
            raise ValueError("The placement overlaps an identical set of existing sites.")
        params["primal_points"] = translated
        params = {key: value[keep] for key, value in params.items()}
        self.model.densification_postfix(params)
        self.model.update_triangulation(rebuild=True)
        extent = translated.amax(dim=0) - translated.amin(dim=0)
        pad = max(float(extent.max()) * 0.025, self.extent * 0.0005)
        return translated.amin(dim=0) - pad, translated.amax(dim=0) + pad

    def start_edit(self, state):
        pruning._restore_render_state(self.model, state)
        self.model.declare_optimizer(self.optimizer_args, warmup=self.pipeline_args.densify_from,
                                     max_iterations=self.pipeline_args.iterations)

    @torch.no_grad()
    def remove(self, object_id):
        with self.lock:
            self.check_editable()
            self.validate_id(object_id)
            if object_id in self.removed_ids:
                raise ValueError(f"Object {object_id} has already been removed.")
            labels = self.classify_original()
            if not (labels == object_id).any():
                raise ValueError(f"No sites are classified as object {object_id}.")
            ids = [*self.removed_ids, object_id]
            target = torch.isin(labels, torch.as_tensor(ids, device=labels.device))
            self.start_edit(self.original)
            halo = pruning._removal_halo(self.model, target)
            plans = self.plan_repairs(ids, labels, target, halo)
            halo_points = self.model.primal_points[halo].detach()
            attributes = {key: self.original[key].detach() for key in ATTRIBUTES if key != "primal_points"}
            print(f"[REMOVE] Object {object_id}. Fitting {len(plans)} support patches.", flush=True)
            self.model.remove_points(target, density_thresh=0.01)
            raw = pruning._capture_render_state(self.model, copy_topology=True)
            pruning._apply_contact_repairs(self.model, plans, attributes, halo, halo_points)
            placed = [Placement(item.object_id, item.asset, item.base, item.position,
                                self.insert_asset(item.asset, item.base, item.position))
                      for item in self.placements]
            self.edited = pruning._capture_render_state(self.model, copy_topology=True)
            self.raw_removed, self.removed_ids, self.plans, self.placements = raw, tuple(ids), plans, placed
            self.revision += 1
            return self.metadata()

    @torch.no_grad()
    def insert(self, request):
        with self.lock:
            self.check_editable()
            self.check_revision(request.revision)
            position = np.asarray(request.point, dtype=np.float64)
            if np.linalg.norm(position - self.center) > 3 * self.extent:
                raise ValueError("Mark a visible surface in the scene before inserting.")
            asset, base = self.load_asset(request.object_id)
            self.start_edit(self.edited)
            print(f"[INSERT] Object {request.object_id} at {position.tolist()}", flush=True)
            bounds = self.insert_asset(asset, base, position)
            self.edited = pruning._capture_render_state(self.model, copy_topology=True)
            self.placements.append(Placement(request.object_id, asset, base, position, bounds))
            self.revision += 1
            return self.metadata()

    def check_revision(self, revision):
        if revision != self.revision:
            raise ValueError("The scene changed. Refresh the page and mark the new surface.")

    def check_editable(self):
        if self.export_job["state"] == "running":
            raise ValueError("Wait for the orbit render to finish before editing the scene.")

    def metadata(self):
        positions = np.array([capture["pos"] for capture in self.captures])
        forward = np.array([capture["forward"] for capture in self.captures])
        offsets = self.center - positions
        distance = np.linalg.norm(offsets, axis=1).clip(min=1e-6)
        alignment = np.einsum("ij,ij->i", forward, offsets) / distance
        best = int(np.argmax(alignment.clip(min=0) ** 8 / distance.clip(min=self.extent * 0.1)))
        return {"run": self.config.parent.name, "extent": self.extent, "up": self.scene_up.tolist(),
                "focal_over_w": self.focal_over_w, "captures": self.captures,
                "initial_capture": best, "revision": self.revision,
                "inserted_id": self.placements[-1].object_id if self.placements else None,
                "export": dict(self.export_job)}

    def camera(self, request, pixel=None):
        position = torch.tensor(request.pos, device=self.device, dtype=torch.float32)
        forward = torch.tensor(np.subtract(request.target, request.pos), device=self.device, dtype=torch.float32)
        distance = forward.norm()
        if not torch.isfinite(distance) or distance < 1e-6:
            raise ValueError("The camera needs a distinct position and target.")
        forward /= distance
        right = torch.linalg.cross(forward, self.up)
        if right.norm() < 1e-6:
            axis = [0., 0., 1.] if abs(float(forward[0])) > 0.9 else [1., 0., 0.]
            right = torch.linalg.cross(forward, torch.tensor(axis, device=self.device))
        right /= right.norm()
        up = torch.linalg.cross(right, forward)
        focal = self.focal_over_w * request.w
        if pixel is None:
            y, x = torch.meshgrid(torch.arange(request.h, device=self.device) + 0.5,
                                  torch.arange(request.w, device=self.device) + 0.5, indexing="ij")
        else:
            x, y = (torch.tensor([value], device=self.device) for value in pixel)
        directions = forward + ((x - request.w * 0.5) / focal)[..., None] * right
        directions -= ((y - request.h * 0.5) / focal)[..., None] * up
        directions = torch.nn.functional.normalize(directions, dim=-1).reshape(-1, 3)
        rays = torch.cat((position + directions * request.near, directions), dim=-1)
        camera = {"position": request.pos, "forward": forward.cpu().numpy(),
                  "right": right.cpu().numpy(), "up": up.cpu().numpy(),
                  "fov": 2 * math.atan(request.h / (2 * focal))}
        return rays, camera

    def start_cells(self, state, request, rays):
        origins = rays[:, :3] if request.near else rays[:1, :3]
        return self.radfoam.nn(state["primal_points"], state["aabb_tree"], origins.contiguous())

    def trace(self, state, request, rays):
        pruning._restore_render_state(self.model, state)
        return pruning._render_arrays(self.model, self.classifier, self.classifier_args, rays,
                                      self.start_cells(state, request, rays), request.h, request.w)

    @torch.no_grad()
    def mark(self, request):
        if request.x >= request.w or request.y >= request.h:
            raise ValueError("Click inside the scene.")
        with self.lock:
            self.check_revision(request.revision)
            rays, _ = self.camera(request, (request.x, request.y))
            pruning._restore_render_state(self.model, self.edited)
            quantile = torch.full((1, 1), 0.5, device=self.device)
            _, _, depth, *_ = self.model(
                rays, self.start_cells(self.edited, request, rays), depth_quantiles=quantile
            )
            hit = float(depth.reshape(-1)[0])
            origin, direction = rays[0].reshape(2, 3).cpu().numpy()
            hit = self.surface_depth(origin, direction, hit)
            if not math.isfinite(hit) or hit <= 0:
                raise ValueError("No visible surface there. Click a surface in the scene.")
            return {"point": (origin + hit * direction).tolist()}

    def surface_depth(self, origin, direction, hit):
        """Use the depth of the fitted support over a removed hole when needed."""
        found = hit if math.isfinite(hit) and hit > 0 else math.inf
        for plan in self.plans:
            normal = plan["normal"]
            denominator = float(direction @ normal)
            if denominator >= -0.04:
                continue
            depth = float((plan["plane_offset"] - origin @ normal) / denominator)
            if not 0 < depth < found - 2 * plan["spacing"]:
                continue
            basis = plan["basis"]
            point = (origin + depth * direction) @ basis
            footprint = plan["contact_points"] @ basis
            if pruning._inside_contact_polygon(point[None, :], footprint)[0]:
                found = depth
        return found

    def inserted_pixels(self, rays, depth, request):
        result = np.zeros((request.h, request.w), dtype=bool)
        if not self.placements:
            return result
        origin, direction = rays[:, :3], rays[:, 3:]
        parallel = direction.abs() < 1e-6
        safe = torch.where(parallel, torch.ones_like(direction), direction)
        hit = depth.reshape(-1)
        for placement in self.placements:
            lower, upper = placement.bounds
            first, last = (lower - origin) / safe, (upper - origin) / safe
            entry = torch.where(parallel, -torch.inf, torch.minimum(first, last)).amax(dim=1)
            exit = torch.where(parallel, torch.inf, torch.maximum(first, last)).amin(dim=1)
            outside = (parallel & ((origin < lower) | (origin > upper))).any(dim=1)
            visible = ~outside & (exit >= entry.clamp_min(0)) & (~(hit > 0) | (entry <= hit))
            result |= visible.reshape(request.h, request.w).cpu().numpy()
        return result

    def repair_frame(self, request, rays, camera):
        ids = list(self.removed_ids)
        before, before_seg, before_depth = self.trace(self.original, request, rays)
        raw, raw_seg, raw_depth = self.trace(self.raw_removed, request, rays)
        rgb, seg, depth = self.trace(self.edited, request, rays)
        anchor = pruning._post_removal_target_mask(before_seg, ids)
        targets = {object_id: (anchor if len(ids) == 1 else
                               pruning._post_removal_target_mask(before_seg, [object_id]))
                   for object_id in {plan["object_id"] for plan in self.plans}}
        inserted = self.inserted_pixels(rays, depth, request)
        intact = (~anchor & ~inserted & np.all(raw_seg == before_seg, axis=2) &
                  (np.max(cv2.absdiff(raw, before), axis=2) <= 6))
        rgb[intact], seg[intact] = raw[intact], raw_seg[intact]
        regions = np.zeros_like(anchor)
        fringe = np.zeros_like(anchor)
        surfaces = sorted({plan["surface_label"] for plan in self.plans})
        ring_width = 6
        for plan in self.plans:
            contact = plan["contact_points"]
            w, h = request.w, request.h
            core = pruning._project_contact_region(contact, camera, h, w, halo_pixels=0) > 0
            if not core.any():
                continue
            cell_size = pruning._projected_cell_spacing(plan, camera, h, w)
            adaptive = int(np.ceil(np.sqrt(core.sum()) * 0.1))
            core = pruning._dilate(core, max(adaptive, math.ceil(KERNEL_CELLS * cell_size) + MASK_PAD))
            near_target = pruning._dilate(core, 2 * adaptive) & targets[plan["object_id"]]
            core |= near_target
            expanded = pruning._dilate(core, int(np.clip(np.sqrt(core.sum()) * 0.36, 5, 72)))
            visible = pruning._visible_contact_mask(
                expanded, contact, self.scene_up, camera, rays, raw_depth, plan["normal"],
                plan["plane_offset"], plan["spacing"], before_depth, anchor,
            )
            if not near_target.any():
                visible &= pruning._dilate(np.max(cv2.absdiff(rgb, before), axis=2) > 12, 3)
            regions |= core & visible & ~inserted
            fringe |= visible & ~inserted
            ring_width = max(ring_width, math.ceil(3 * cell_size) + 4)
        mask = np.zeros_like(anchor)
        if regions.any():
            protected, uncertain = pruning._reference_contact_materials(
                rgb, seg, before, before_seg, anchor, fringe, surfaces
            )
            mask, _, _ = pruning._post_removal_mask(
                rgb, seg, ids, MASK_PAD, MAX_FOOTPRINT_FRACTION, contact_region=regions & ~protected,
                surface_ids=surfaces, ring_width=ring_width, original_target=anchor,
            )
            mask = pruning._extend_discoloured_edges(
                rgb, seg, mask, fringe & ~protected, surfaces, MAX_FOOTPRINT_FRACTION, uncertain
            ) > 0
            rgb, seg, _ = pruning._complete_footprints_from_surroundings(
                rgb, seg, mask, ids, 5.0, cv2.INPAINT_TELEA, surface_ids=surfaces,
                donor_exclusion=inserted if inserted.any() else None,
            )
        accepted = mask | inserted
        if np.any(anchor & ~accepted):
            before_hit, after_hit = before_depth.reshape(-1), depth.reshape(-1)
            same_depth = (torch.isfinite(before_hit) & torch.isfinite(after_hit) &
                          (before_hit > 0) & (after_hit > 0) &
                          ((after_hit - before_hit).abs() <= before_hit * 0.006))
            fallback = pruning._image_fallback_mask(
                rgb, seg, before, anchor, ids, accepted, MASK_PAD, MAX_FOOTPRINT_FRACTION,
                same_depth.reshape(request.h, request.w).cpu().numpy(),
            )
            if fallback.any():
                rgb, _, _ = pruning._complete_footprints_from_surroundings(
                    rgb, seg, fallback, ids, 5.0, cv2.INPAINT_TELEA,
                    donor_exclusion=anchor | inserted,
                )
        return rgb

    @torch.no_grad()
    def render_rgb(self, request):
        with self.lock:
            rays, camera = self.camera(request)
            if self.removed_ids:
                rgb = self.repair_frame(request, rays, camera)
            else:
                rgb, _, _ = self.trace(self.edited, request, rays)
            return rgb, self.revision

    def render(self, request):
        rgb, revision = self.render_rgb(request)
        ok, image = cv2.imencode(".jpg", rgb, (cv2.IMWRITE_JPEG_QUALITY, 85))
        if not ok:
            raise RuntimeError("Could not encode the view.")
        return image.tobytes(), revision

    def start_export(self):
        with self.lock:
            if self.export_job["state"] == "running":
                return dict(self.export_job)
            if not self.placements:
                raise ValueError("Insert an object before rendering.")
            object_id = self.placements[-1].object_id
            destination = HERE / "output" / f"edit_obj_{object_id}"
            validate_export_path(destination)
            self.export_job = {"state": "running", "completed": 0, "total": len(self.orbit),
                               "folder": destination.relative_to(HERE).as_posix()}
            try:
                Thread(target=self.export_orbit, args=(destination,), daemon=True).start()
            except RuntimeError:
                self.export_job = {"state": "idle"}
                raise
            return dict(self.export_job)

    def export_status(self):
        with self.lock:
            return dict(self.export_job)

    def export_orbit(self, destination):
        def frame_written(index):
            with self.lock:
                self.export_job["completed"] = index

        try:
            write_orbit(destination, self.orbit, lambda camera: self.render_rgb(camera)[0], frame_written)
        except Exception as exc:
            with self.lock:
                self.export_job.update(state="failed", error=str(exc))
            print(f"[RENDER] Export failed: {exc}", flush=True)
            return
        with self.lock:
            self.export_job["state"] = "done"
        print(f"[RENDER] Saved {len(self.orbit)} frames and RGB video to {destination}", flush=True)


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FoamViz · Scene editor</title>
<style>
:root{color-scheme:dark;font-family:"Instrument Sans","Segoe UI",sans-serif;background:#14191b;color:#ecf1ee;--line:#39464a;--muted:#aab9b8;--accent:#a0f3d0}
*{box-sizing:border-box}
body{margin:0}
[hidden]{display:none!important}
header{display:flex;align-items:center;gap:16px;padding:15px clamp(14px,3vw,36px);border-bottom:1px solid var(--line);min-height:69px}
h1,h2,p{margin:0}
h1{font-size:21px;letter-spacing:-.03em}
h2{font-size:15px;font-weight:650}
.spacer{flex:1}
.workspace{display:flex;gap:14px;margin:auto;max-width:1850px;padding:14px}
.scene{flex:1;min-width:0}
aside{width:284px;flex:0 0 284px;display:flex;flex-direction:column;gap:12px}
.panel{background:#1e2729;border:1px solid var(--line);border-radius:10px;padding:16px;display:flex;flex-direction:column;gap:11px}
form,.field{display:flex;flex-direction:column;gap:7px}
label,#run,.hint,.status,footer{font-size:13px;color:var(--muted)}
.hint,.status{line-height:1.4}
.status{min-height:18px;overflow-wrap:anywhere}
.status[data-error="true"]{color:#ffb7a8}
button,input,select{min-width:0;padding:8px 10px;font:inherit;font-size:13px;border:1px solid #46565b;border-radius:6px;background:#253034;color:inherit}
button{cursor:pointer}
button:hover:not(:disabled),button[aria-pressed="true"]{background:#2d4540;border-color:#6c9e90}
button:focus-visible,input:focus-visible,select:focus-visible,.viewport:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button:disabled{opacity:.44;cursor:default}
.primary{background:var(--accent);border-color:var(--accent);color:#123027;font-weight:650}
.primary:hover:not(:disabled){background:#c3fce7;color:#123027}
#pointer{white-space:nowrap}
.viewport{position:relative;min-height:360px;height:min(76svh,1000px);overflow:hidden;background:#0d1112;border:1px solid var(--line);border-radius:11px;cursor:grab;touch-action:none}
.viewport.placing{cursor:crosshair}
.viewport.dragging{cursor:grabbing}
#frame{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;pointer-events:none}
#frame:not([src]){visibility:hidden}
#marker,#pen,#loading{position:absolute;pointer-events:none}
#marker{width:17px;height:17px;transform:translate(-50%,-50%);border:2px solid #d4ffe9;border-radius:50%;box-shadow:0 0 0 2px #182b28;background:#193229bd}
#marker::after{content:"";position:absolute;left:50%;top:50%;transform:translate(-50%,-50%);width:5px;height:5px;border-radius:50%;background:#d9ff8b}
#marker.pending{opacity:.5}
#pen{color:#e7ffed;font-size:27px;line-height:1;text-shadow:1px 1px 3px #08120e;transform:translate(4px,-100%)}
#loading{top:50%;left:50%;transform:translate(-50%,-50%);padding:10px 14px;background:#172223e8;border:1px solid var(--line);border-radius:6px;text-align:center;max-width:85%}
footer{display:flex;flex-wrap:wrap;gap:9px 14px;align-items:center;padding:9px 0}
footer label{display:flex;gap:7px;align-items:center}
.navigation-tools{display:inline-flex;gap:4px;align-items:center}
.zoom-label{margin-left:6px}
#frame-status{margin-left:auto}
@media(max-width:760px){.workspace{flex-direction:column;padding:8px;gap:8px}aside{width:100%;flex:1;flex-direction:row;flex-wrap:wrap}.panel{flex:1;min-width:220px}.viewport{height:52svh;min-height:230px}header{gap:10px}}
</style>
</head>
<body>
  <header>
    <h1>FoamViz Scene Editor</h1>
    <button id="pointer" type="button" aria-pressed="false" disabled><span aria-hidden="true">✎</span> Pointer</button>
    <span class="spacer"></span><output id="run">Connecting…</output>
  </header>
  <main class="workspace">
    <section class="scene" aria-label="Interactive 3D scene">
      <div class="viewport" id="viewport" tabindex="0">
        <img id="frame" alt="Live Semantic Foam scene">
        <span id="marker" role="img" aria-label="Marked insertion point" hidden></span>
        <span id="pen" aria-hidden="true" hidden>✎</span>
        <p id="loading" role="status">Loading scene…</p>
      </div>
      <footer>
        <div class="navigation-tools" role="group" aria-label="Pan and zoom controls">
          <button type="button" id="orbit-mode" aria-pressed="true" disabled>Orbit</button>
          <button type="button" id="pan-mode" aria-pressed="false" disabled>Pan</button>
          <span class="zoom-label">Zoom</span>
          <button type="button" id="zoom-out" aria-label="Zoom out" disabled>−</button>
          <button type="button" id="zoom-in" aria-label="Zoom in" disabled>+</button>
        </div>
        <label>Camera <select id="capture" disabled></select></label>
        <button id="reset" type="button" disabled>Reset view</button>
        <p>Drag to move · Scroll to zoom</p>
        <output id="frame-status"></output>
      </footer>
    </section>
    <aside aria-label="Scene editing tools">
      <section class="panel">
        <h2>Remove and prune</h2>
        <form id="remove-form">
          <label for="remove-id">Object ID (optional)</label>
          <input id="remove-id" type="number" min="0" max="255" step="1" required placeholder="Enter ID">
          <button id="remove" type="submit" disabled>Remove and prune</button>
        </form>
        <p class="status" id="remove-status" role="status"></p>
      </section>
      <section class="panel">
        <h2>Insert an object</h2>
        <p class="hint" id="point-status" role="status">Use Pointer to mark a surface.</p>
        <form id="insert-form">
          <label for="insert-id">Object ID</label>
          <input id="insert-id" type="number" min="0" max="255" step="1" required placeholder="Enter ID">
          <button class="primary" id="insert" type="submit" disabled>Insert</button>
        </form>
        <p class="status" id="insert-status" role="status"></p>
      </section>
      <section class="panel">
        <button class="primary" id="render" type="button" disabled>Render</button>
        <p class="status" id="export-status" role="status"></p>
      </section>
    </aside>
  </main>
<script>
"use strict";
const $ = (id) => document.getElementById(id);
const viewport = $("viewport"), image = $("frame"), marker = $("marker"), pen = $("pen");
const add = (a,b) => a.map((v,i) => v+b[i]);
const sub = (a,b) => a.map((v,i) => v-b[i]);
const scale = (a,s) => a.map((v) => v*s);
const dot = (a,b) => a.reduce((n,v,i) => n+v*b[i],0);
const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
const length = (a) => Math.hypot(...a);
const unit = (a) => scale(a,1/(length(a)||1));
const rotate = (a,axis,t) => add(add(scale(a,Math.cos(t)),scale(cross(axis,a),Math.sin(t))),
                                 scale(axis,dot(axis,a)*(1-Math.cos(t))));

let info, pos, target, displayed, url, drag, mark, pending;
let placing = false, busy = false, rendering = false, dirty = false, sharp = false;
let updated = 0, viewVersion = 0, pickVersion = 0;
let dragMode = "orbit", exportPending = false, exportJob = {state:"idle"};

function status(id,text,error=false) {
  $(id).textContent = text;
  $(id).dataset.error = String(error);
}

async function request(route,value) {
  const response = await fetch("/api/"+route, value === undefined ? {} : {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(value)
  });
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : "Request failed ("+response.status+").");
  }
  return response;
}

function invalidate() { dirty=true; sharp=false; updated=performance.now(); }

function axes(frame) {
  const forward = unit(sub(frame.target,frame.pos));
  let right = cross(forward,info.up);
  if (length(right)<1e-6) right = cross(forward,Math.abs(forward[0])>.9 ? [0,0,1] : [1,0,0]);
  right = unit(right);
  return {forward,right,up:cross(right,forward)};
}

function imageRect(frame) {
  const w=viewport.clientWidth, h=viewport.clientHeight, scale=Math.min(w/frame.w,h/frame.h);
  return {scale,x:(w-scale*frame.w)/2,y:(h-scale*frame.h)/2,w:frame.w*scale,h:frame.h*scale};
}

function coordinates(event) {
  const box=viewport.getBoundingClientRect();
  return [event.clientX-box.left-viewport.clientLeft,event.clientY-box.top-viewport.clientTop];
}

function positionElement(element,x,y) {
  element.style.left=x+"px"; element.style.top=y+"px"; element.hidden=false;
}

function redrawMark() {
  marker.hidden=true;
  if (pending) { positionElement(marker,...pending); return; }
  if (!mark || !displayed) return;
  const box=imageRect(displayed), camera=axes(displayed), offset=sub(mark.point,displayed.pos);
  const depth=dot(offset,camera.forward);
  if (depth<=1e-5) return;
  const focal=info.focal_over_w*box.w;
  const x=box.x+box.w*.5+focal*dot(offset,camera.right)/depth;
  const y=box.y+box.h*.5-focal*dot(offset,camera.up)/depth;
  if (x>=box.x && x<=box.x+box.w && y>=box.y && y<=box.y+box.h) positionElement(marker,x,y);
}

async function renderFrame(width) {
  rendering=true;
  const frame={pos:pos.slice(),target:target.slice(),w:width,h:Math.round(width*9/16)};
  const version=viewVersion;
  let next;
  try {
    const response=await request("render",frame);
    frame.revision=Number(response.headers.get("X-Scene-Revision"));
    next=URL.createObjectURL(await response.blob());
    const decoded=new Image();
    decoded.src=next;
    await decoded.decode();
    if (busy || version!==viewVersion) return;
    if (url) URL.revokeObjectURL(url);
    url=next; image.src=url; displayed=frame;
    $("loading").hidden=true;
    status("frame-status",frame.w+" × "+frame.h);
    redrawMark();
  } catch (error) {
    status("frame-status",error.message,true);
    if (!displayed) $("loading").textContent=error.message;
  } finally {
    if (next && next!==url) URL.revokeObjectURL(next);
    rendering=false;
  }
}

function loop(now) {
  if (info && !rendering && !busy) {
    if (dirty) { dirty=false; renderFrame(480); }
    else if (!sharp && now-updated>220) {
      sharp=true; renderFrame(viewport.clientWidth>970 ? 1120 : 960);
    }
  }
  requestAnimationFrame(loop);
}

function mode(enabled) {
  placing=enabled;
  viewport.classList.toggle("placing",enabled);
  $("pointer").setAttribute("aria-pressed",String(enabled));
  if (!enabled) pen.hidden=true;
}

function controls() {
  const editingBlocked=busy||exportPending||exportJob.state==="running";
  $("pointer").disabled=!info||busy;
  $("remove").disabled=!info||editingBlocked;
  $("insert").disabled=editingBlocked||!mark||Boolean(pending);
  $("render").disabled=editingBlocked||info?.inserted_id==null;
  $("capture").disabled=!info||busy;
  $("reset").disabled=!info||busy;
  for (const id of ["orbit-mode","pan-mode","zoom-in","zoom-out"]) $(id).disabled=!info||busy;
}

async function markAt(event) {
  if (!displayed || busy || !placing) return;
  if (displayed.revision < info.revision) {
    status("point-status","Wait for the updated view, then mark a surface.");
    return;
  }
  const clicked=coordinates(event), frame=displayed, box=imageRect(frame);
  const x=(clicked[0]-box.x)/box.scale, y=(clicked[1]-box.y)/box.scale;
  if (x<0 || y<0 || x>=frame.w || y>=frame.h) return;
  const version=++pickVersion;
  pending=clicked; mark=undefined;
  marker.classList.add("pending"); redrawMark(); controls();
  status("point-status","Locating surface…");
  try {
    const result=await (await request("mark",{...frame,x,y})).json();
    if (version!==pickVersion) return;
    mark={point:result.point,revision:frame.revision};
    mode(false);
    status("point-status","Position marked. Enter the object ID and click Insert.");
  } catch (error) {
    if (version===pickVersion) status("point-status",error.message,true);
  } finally {
    if (version===pickVersion) {
      pending=undefined; marker.classList.remove("pending"); redrawMark(); controls();
    }
  }
}

$("pointer").addEventListener("click",() => {
  if (busy || !info) return;
  mode(!placing);
  if (placing) status("point-status","Click the surface where the object should sit.");
});

viewport.addEventListener("contextmenu",(event)=>event.preventDefault());
viewport.addEventListener("pointerdown",(event)=>{
  if (!info||busy||drag) return;
  viewport.setPointerCapture(event.pointerId);
  const alternate=event.button!==0||event.shiftKey;
  drag={id:event.pointerId,x:event.clientX,y:event.clientY,pan:alternate||dragMode==="pan",alternate,moved:false};
});
viewport.addEventListener("pointermove",(event)=>{
  if (placing && !busy && !drag?.moved) positionElement(pen,...coordinates(event));
  if (!drag || drag.id!==event.pointerId) return;
  const x=event.clientX, y=event.clientY, dx=x-drag.x, dy=y-drag.y;
  if (!drag.moved && Math.hypot(dx,dy)<4) return;
  drag.moved=true; drag.x=x; drag.y=y; pen.hidden=true;
  viewport.classList.add("dragging");
  const camera=axes({pos,target});
  if (drag.pan || event.shiftKey) {
    const gain=.4*length(sub(pos,target))/(info.focal_over_w*viewport.clientWidth);
    const move=add(scale(camera.right,-dx*gain),scale(camera.up,dy*gain));
    pos=add(pos,move); target=add(target,move);
  } else {
    const offset=rotate(sub(pos,target),info.up,-dx*.003);
    const pitched=rotate(offset,camera.right,-dy*.003);
    pos=add(target,Math.abs(dot(unit(pitched),info.up))<.998 ? pitched : offset);
  }
  invalidate();
});
viewport.addEventListener("pointerleave",()=>{ pen.hidden=true; });
for (const type of ["pointerup","pointercancel","lostpointercapture"]) {
  viewport.addEventListener(type,(event)=>{
    if (!drag || drag.id!==event.pointerId) return;
    const clicked=type==="pointerup"&&!drag.alternate&&!drag.moved;
    drag=undefined; viewport.classList.remove("dragging");
    if (clicked) markAt(event);
  });
}
function zoom(amount) {
  if (!info||busy) return;
  const offset=sub(pos,target);
  const distance=Math.max(info.extent*.002,Math.min(info.extent*4,length(offset)*Math.exp(amount)));
  pos=add(target,scale(unit(offset),distance)); invalidate();
}
viewport.addEventListener("wheel",(event)=>{
  if (!info||busy) return;
  event.preventDefault();
  const step=event.deltaY*(event.deltaMode===1?16:event.deltaMode===2?100:1);
  zoom(Math.max(-120,Math.min(120,step))*.00055);
},{passive:false});
$("zoom-in").addEventListener("click",()=>zoom(-.085));
$("zoom-out").addEventListener("click",()=>zoom(.085));
for (const name of ["orbit","pan"]) {
  $(name+"-mode").addEventListener("click",()=>{
    dragMode=name;
    $("orbit-mode").setAttribute("aria-pressed",String(name==="orbit"));
    $("pan-mode").setAttribute("aria-pressed",String(name==="pan"));
  });
}
window.addEventListener("keydown",(event)=>{
  if (!info||busy||event.target.matches("input,select,button")||event.ctrlKey||event.metaKey||event.altKey) return;
  const camera=axes({pos,target});
  const direction={w:camera.forward,s:scale(camera.forward,-1),a:scale(camera.right,-1),
                   d:camera.right,e:info.up,q:scale(info.up,-1)}[event.key.toLowerCase()];
  if (!direction) return;
  event.preventDefault();
  const distance=scale(direction,info.extent*.008);
  pos=add(pos,distance); target=add(target,distance); invalidate();
});

function changeCapture(index) {
  const capture=info.captures[index]||info.captures[0];
  pos=capture.pos.slice();
  target=add(pos,scale(capture.forward,info.extent*.48));
  invalidate();
}
$("capture").addEventListener("change",()=>changeCapture(Number($("capture").value)));
$("reset").addEventListener("click",()=>{
  $("capture").value=info.initial_capture; changeCapture(info.initial_capture);
});
new ResizeObserver(redrawMark).observe(viewport);

async function applyEdit(event,route) {
  event.preventDefault();
  if (!info || busy || exportPending || exportJob.state==="running" || (route==="insert"&&!mark)) return;
  const objectId=Number($(route+"-id").value), payload={object_id:objectId};
  if (route==="insert") Object.assign(payload,mark);
  busy=true; viewVersion++; pickVersion++; pending=undefined;
  marker.classList.remove("pending"); mode(false); redrawMark(); controls();
  status(route+"-status",route==="remove"?"Removing object and repairing the footprint…":"Inserting object and rebuilding the scene…");
  try {
    info=await (await request(route,payload)).json();
    status(route+"-status","Object "+objectId+(route==="remove"?" removed and pruned.":" inserted."));
    mark=undefined;
    status("point-status","Use Pointer to mark a surface.");
  } catch (error) {
    status(route+"-status",error.message,true);
  } finally {
    busy=false; redrawMark(); controls(); invalidate();
  }
}
$("remove-form").addEventListener("submit",(event)=>applyEdit(event,"remove"));
$("insert-form").addEventListener("submit",(event)=>applyEdit(event,"insert"));

function showExport(job) {
  exportJob=job;
  if (job.state==="running") status("export-status","Rendering "+job.completed+" of "+job.total+" frames…");
  if (job.state==="done") status("export-status","Saved "+job.total+" frames and rgb.mp4 in "+job.folder);
  if (job.state==="failed") status("export-status",job.error,true);
  controls();
}

async function pollExport() {
  try {
    showExport(await (await request("export")).json());
  } catch (error) {
    status("export-status","Waiting to reconnect to the render job.",true);
  }
  if (exportJob.state==="running") setTimeout(pollExport,900);
}

$("render").addEventListener("click",async()=>{
  if (!info || busy || exportPending || exportJob.state==="running" || info.inserted_id==null) return;
  exportPending=true;
  controls();
  status("export-status","Preparing orbit render…");
  try {
    showExport(await (await request("export",{})).json());
    if (exportJob.state==="running") setTimeout(pollExport,500);
  } catch (error) {
    status("export-status",error.message,true);
  } finally {
    exportPending=false;
    controls();
  }
});

request("info").then((response)=>response.json()).then((state)=>{
  info=state; $("run").textContent=info.run;
  $("capture").replaceChildren(...info.captures.map((capture,i)=>new Option(capture.name,i)));
  $("capture").value=info.initial_capture;
  showExport(info.export);
  if (exportJob.state==="running") setTimeout(pollExport,500);
  controls(); changeCapture(info.initial_capture);
}).catch((error)=>{
  $("run").textContent="Connection failed"; $("loading").textContent=error.message;
});
requestAnimationFrame(loop);
</script>
</body>
</html>"""


def build_app(renderer):
    app = FastAPI()

    @app.get("/")
    def index():
        return HTMLResponse(PAGE)

    @app.get("/api/info")
    def info():
        return renderer.metadata()

    @app.post("/api/render")
    def render(request: Camera):
        try:
            image, revision = renderer.render(request)
            return Response(image, media_type="image/jpeg",
                            headers={"Cache-Control": "no-store", "X-Scene-Revision": str(revision)})
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/mark")
    def mark(request: Mark):
        try:
            return renderer.mark(request)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/remove")
    def remove(request: Removal):
        try:
            return renderer.remove(request.object_id)
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/insert")
    def insert(request: Insertion):
        try:
            return renderer.insert(request)
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/api/export", status_code=202)
    def export():
        try:
            return renderer.start_export()
        except (ValueError, RuntimeError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.get("/api/export")
    def export_status():
        return renderer.export_status()

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-c", "--config", type=Path, default=pruning.DEFAULT_CONFIG)
    parser.add_argument("--camera-poses", type=Path, help="A local exported 360-degree camera JSON file.")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535.")
    try:
        renderer = Renderer(workspace_file(args.config, "Config"), args.camera_poses)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Scene editor ready at http://127.0.0.1:{args.port}", flush=True)
    uvicorn.run(build_app(renderer), host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()


