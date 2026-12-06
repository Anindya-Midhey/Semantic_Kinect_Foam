"""FoamViz: interactive browser viewer for a trained Semantic Foam model.

The browser sends a camera pose; the GPU renders the real model from that pose
and returns a JPEG. Runs on the remote GPU box; open it through a tunnel:

    cd semanticfoam_fixed/code
    python -m foam_viewer.server -c ../output/room_fixed/config.yaml --port 8765
    # VS Code forwards the port automatically, or: ssh -L 8765:localhost:8765 <server>
    # then open http://localhost:8765
"""
import io
import os
import threading

import configargparse
import numpy as np
import pycolmap
import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image
from pydantic import BaseModel

from configs import *
from data_loader import get_up
from radfoam_model.utils import visualize_obj
from utils import load_checkpoint

STATIC = os.path.join(os.path.dirname(__file__), "static")


class Camera(BaseModel):
    pos: list[float]
    target: list[float]
    w: int = 960
    h: int = 540
    near: float = 0.0          # clip distance: rays start this far from the camera


class RenderReq(Camera):
    mode: str = "rgb"          # rgb | seg | sbs
    cls: int = -1              # >= 0: dim everything except this class
    quality: int = 80


class PickReq(Camera):
    x: float                   # pixel coords in the w x h image
    y: float


class Renderer:
    def __init__(self, config):
        parser = configargparse.ArgParser()
        parser.add_argument("-c", "--config", is_config_file=True)
        groups = [ModelParams(parser), PipelineParams(parser), OptimizationParams(parser),
                  DatasetParams(parser), ClassifierParams(parser)]
        args, _ = parser.parse_known_args(["-c", config])
        model_args, pipeline_args, optimizer_args, dataset_args, self.cls_args = [
            g.extract(args) for g in groups]
        run_dir = os.path.dirname(config)
        self.device = torch.device("cuda")
        self.model, self.classifier = load_checkpoint(
            model_args, self.cls_args, optimizer_args, pipeline_args, self.device,
            os.path.join(run_dir, "checkpoints"), "full", eval=True)
        self.points = self.model.get_trace_data()[0]
        self.lock = threading.Lock()

        # Capture cameras: intrinsics for the virtual camera, poses as starting views.
        rec = pycolmap.Reconstruction(os.path.join(dataset_args.data_path, dataset_args.scene, "sparse/0"))
        cam = list(rec.cameras.values())[0]
        self.focal_over_w = cam.focal_length_x / cam.width
        imgs = sorted(rec.images.values(), key=lambda im: im.name)
        c2ws = torch.stack([torch.tensor(im.cam_from_world.inverse().matrix(), dtype=torch.float32) for im in imgs])
        self.up = get_up(c2ws).tolist()
        self.captures = [{"name": im.name,
                          "pos": c2w[:3, 3].tolist(),
                          "forward": c2w[:3, 2].tolist()}
                         for im, c2w in list(zip(imgs, c2ws))[::10]]
        pts = self.points.detach().cpu().numpy()
        lo, hi = np.percentile(pts, [5, 95], axis=0)
        self.scene = {"center": ((lo + hi) / 2).tolist(), "extent": float(np.linalg.norm(hi - lo))}
        self.info = {"up": self.up, "captures": self.captures, "scene": self.scene,
                     "run": run_dir, "num_points": int(pts.shape[0]),
                     "focal_over_w": self.focal_over_w}

    def rays(self, cam: Camera, pix=None):
        """Pinhole rays, COLMAP convention (x right, y down, z forward)."""
        pos = torch.tensor(cam.pos, dtype=torch.float32)
        fwd = torch.tensor(cam.target, dtype=torch.float32) - pos
        fwd = fwd / fwd.norm().clamp(min=1e-8)
        up = torch.tensor(self.up, dtype=torch.float32)
        right = torch.linalg.cross(fwd, up)
        if right.norm() < 1e-6:                      # looking straight up/down
            right = torch.linalg.cross(fwd, torch.tensor([1.0, 0.0, 0.0]))
        right = right / right.norm()
        down = torch.linalg.cross(fwd, right)
        f = self.focal_over_w * cam.w
        if pix is None:
            ys, xs = torch.meshgrid(torch.arange(cam.h) + 0.5, torch.arange(cam.w) + 0.5, indexing="ij")
        else:
            xs, ys = torch.tensor([[pix[0]]]), torch.tensor([[pix[1]]])
        d = (((xs - cam.w / 2) / f)[..., None] * right + ((ys - cam.h / 2) / f)[..., None] * down + fwd)
        d = d / d.norm(dim=-1, keepdim=True)
        o = pos + d * max(cam.near, 0.0)
        return torch.cat([o, d], -1).to(self.device)

    @torch.no_grad()
    def trace(self, rays, want_depth=False):
        flat = rays.reshape(-1, 6)
        if torch.equal(flat[0, :3], flat[-1, :3]):    # shared origin: one start cell
            start = self.model.get_starting_point(flat[:1], self.points, self.model.aabb_tree)[0]
        else:                                         # near clip: each ray starts in its own cell
            start = self.model.get_starting_point(flat, self.points, self.model.aabb_tree).reshape(rays.shape[:-1])
        q = torch.full((*rays.shape[:-1], 1), 0.5, device=self.device) if want_depth else None
        with self.lock:
            out, seg, depth, *_ = self.model(rays, start, depth_quantiles=q)
            feats = seg[..., -self.cls_args.input_dim:].reshape(-1, self.cls_args.input_dim)
            pred = torch.cat([self.classifier(feats[j:j + 65536]).argmax(-1)
                              for j in range(0, feats.shape[0], 65536)]).reshape(rays.shape[:-1])
        rgb = (out[..., :3] + (1 - out[..., 3:])).clamp(0, 1)
        return rgb, pred, depth

    def render(self, req: RenderReq):
        rgb, pred, _ = self.trace(self.rays(req))
        rgb = (rgb.cpu().numpy() * 255).astype(np.uint8)
        pred = pred.cpu().numpy()
        if req.cls >= 0:                             # isolate one object: dim the rest
            dim = pred != req.cls
            rgb[dim] = (rgb[dim] * 0.22).astype(np.uint8)
        if req.mode == "rgb":
            img = rgb
        else:
            seg = visualize_obj(pred, self.cls_args.num_classes).astype(np.uint8)
            if req.cls >= 0:
                seg[pred != req.cls] = (seg[pred != req.cls] * 0.22).astype(np.uint8)
            img = seg if req.mode == "seg" else np.concatenate([rgb, seg], 1)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, "JPEG", quality=int(np.clip(req.quality, 30, 95)))
        return buf.getvalue()

    def pick(self, req: PickReq):
        rays = self.rays(req, pix=(req.x, req.y))
        _, pred, depth = self.trace(rays, want_depth=True)
        t = float(depth.reshape(-1)[0])
        if not np.isfinite(t) or t <= 0:
            return {"hit": False}
        o, d = rays.reshape(-1, 6)[0, :3], rays.reshape(-1, 6)[0, 3:]
        return {"hit": True, "point": (o + d * t).tolist(), "depth": t + req.near, "cls": int(pred.reshape(-1)[0])}


def build_app(renderer: Renderer):
    app = FastAPI()

    def clamp(c: Camera):
        c.w, c.h = max(64, min(c.w, 1920)), max(36, min(c.h, 1080))

    @app.get("/")
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"))

    @app.get("/api/info")
    def info():
        return JSONResponse(renderer.info)

    @app.post("/api/render")
    def render(req: RenderReq):
        clamp(req)
        return Response(renderer.render(req), media_type="image/jpeg",
                        headers={"Cache-Control": "no-store"})

    @app.post("/api/pick")
    def pick(req: PickReq):
        clamp(req)
        return JSONResponse(renderer.pick(req))

    return app


def main():
    p = configargparse.ArgParser()
    p.add_argument("-c", "--config", required=True)
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = reachable only through an SSH/VS Code tunnel; 0.0.0.0 exposes it on the network")
    p.add_argument("--port", type=int, default=8765)
    a = p.parse_args()
    renderer = Renderer(a.config)
    print(f"FoamViz ready: {renderer.info['num_points']} points -> http://{a.host}:{a.port}")
    uvicorn.run(build_app(renderer), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
