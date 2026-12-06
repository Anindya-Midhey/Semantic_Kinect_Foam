"""Remove selected objects and repair only their supporting-surface footprints.

Run, for example: ``python code/pruning_bgd_anindya.py --object_id 22``.
The checkpoint and dataset are read without modifying them.  Object removal is
performed in memory with the project's existing removal implementation.  The
object's classified 3-D points locate its bottom. The repaired render restores
non-target neighbours deleted by the raw removal. New Voronoi sites fill gaps
at the surrounding surface's level, spacing and layer thickness. They inherit
density, view-dependent colour and semantics from nearby cells of the same material.

The original scene provides foreground depth for image-space repair. Smooth
surfaces use a lighting gradient fitted to the local background, while textured
surfaces retain compatible detail from the repaired 3-D render. A colour check
can extend the repair to the visible fringe around the contact. Unresolved
residue is checked against the original target and nearby background in each view.

RGB removal and repaired RGB/segmentation videos and their numbered PNG frames
are written under the config's ``GenAI_pruning_video`` folder. Source files are not
modified. Requires the project's CUDA RadFoam environment, dataset and FFmpeg.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

# Importing project modules must not create or update __pycache__ files.
sys.dont_write_bytecode = True

import cv2
import numpy as np
from radfoam_model.utils import id2rgb


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_DIR = SCRIPT_DIR.parent
DEFAULT_CONFIG = REPO_DIR / "output" / "room_fixed" / "config.yaml"


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Remove selected objects and repair compact, background-supported "
            "contact footprints with neighbouring surfaces."
        )
    )
    parser.add_argument(
        "--kernel_cells", type=int, choices=(1, 2), default=2,
        help=("Repair the footprint plus 1 or 2 neighbouring cell widths; "
              "take 3-D colour/density/semantic donors from a clean outer ring (default: 2)."),
    )
    parser.add_argument(
        "-c",
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Run config; defaults to output/room_fixed/config.yaml.",
    )
    parser.add_argument(
        "--object_id",
        type=int,
        nargs="+",
        required=True,
        help="Object IDs to remove and then repair, for example: --object_id 22",
    )
    parser.add_argument(
        "--trajectory_type",
        choices=("360", "firstcam", "spiral"),
        default="360",
        help="Shared camera trajectory for removal and repaired videos (default: 360).",
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--n_frames", type=int, default=200)
    parser.add_argument("--radius", type=float, default=3.5)
    parser.add_argument("--fov", type=float, default=0.7)
    parser.add_argument("--height", type=float, default=0.8)
    parser.add_argument("--forward_push", type=float, default=0.0)
    parser.add_argument("--n_rots", type=int, default=2)
    parser.add_argument("--data_path", type=Path, default=None,
                        help="Override the dataset path in the config without changing that file.")
    parser.add_argument(
        "--mask_pad",
        type=int,
        default=2,
        help=(
            "Pixels added around each accepted footprint only.  This covers the "
            "small triangulation halo left by pruning (default: 2)."
        ),
    )
    parser.add_argument(
        "--max_footprint_fraction",
        type=float,
        default=0.15,
        help=(
            "Largest accepted footprint as a fraction of one frame (default: 0.15). "
            "Larger regions are left untouched rather than being treated as a whole object."
        ),
    )
    parser.add_argument(
        "--max_new_cells",
        type=int,
        default=12000,
        help="Maximum new support sites across the contact patches (default: 12000).",
    )
    parser.add_argument(
        "--inpaint_radius",
        type=float,
        default=5.0,
        help="OpenCV fill radius for textured backgrounds in pixels (default: 5).",
    )
    parser.add_argument(
        "--inpaint_method",
        choices=("telea", "ns"),
        default="telea",
        help="OpenCV fill method for textured backgrounds (default: telea).",
    )
    parser.add_argument(
        "--blend_iterations", type=int, default=3001,
        help=("Maximum screened-Poisson passes per smooth surface "
              "(default: 3001; 0 disables iterative blending)."),
    )
    parser.add_argument(
        "--geometry_weight", type=float, default=0.65,
        help=("Maximum fraction of credible repaired 3-D RGB texture retained "
              "inside the footprint (0..1; default: 0.65). Obvious grey/black "
              "residue is instead reconstructed from the background."),
    )
    parser.add_argument(
        "--attribute_neighbors", type=int, default=6,
        help="Number of same-surface 3-D donor sites used for new cell appearance (default: 6).",
    )
    parser.add_argument(
        "--attribute_blend", type=float, default=0.45,
        help="Weighted-neighbour share for new 3-D site appearance (0..1; default: 0.45).",
    )
    return parser.parse_args()


def _expand_mask(mask: np.ndarray, pad: int) -> np.ndarray:
    """Close one accepted component, then include only its small halo."""
    mask_u8 = mask.astype(np.uint8) * 255
    # This is deliberately called per accepted component.  Applying it to the
    # whole frame can join a real nearby object to a footprint.
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_u8 = cv2.morphologyEx(mask_u8, cv2.MORPH_CLOSE, close_kernel)
    if pad > 0:
        diameter = 2 * pad + 1
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
        mask_u8 = cv2.dilate(mask_u8, dilate_kernel)
    return mask_u8


def _post_removal_target_mask(segmentation_bgr: np.ndarray, object_ids: list[int]) -> np.ndarray:
    """Find residual target-ID pixels in the already-erased segmentation frame.

    The segmentation PNG is lossless and ``visualize_obj`` has a deterministic
    ID-to-colour mapping.  Therefore this uses the post-removal output itself;
    it does not render or inspect the object before removal.
    """
    target_mask = np.zeros(segmentation_bgr.shape[:2], dtype=bool)
    for object_id in object_ids:
        # OpenCV reads BGR, whereas id2rgb returns RGB.
        target_bgr = id2rgb(int(object_id))[::-1]
        target_mask |= np.all(segmentation_bgr == target_bgr, axis=2)
    return target_mask


def _colour_codes(image_bgr: np.ndarray) -> np.ndarray:
    """Pack lossless BGR segmentation colours into one comparable integer."""
    image_u32 = image_bgr.astype(np.uint32)
    return (image_u32[..., 0] << 16) | (image_u32[..., 1] << 8) | image_u32[..., 2]


def _target_colour_codes(object_ids: list[int]) -> set[int]:
    """Return packed segmentation colours for the removed IDs."""
    return {
        int((int(colour[0]) << 16) | (int(colour[1]) << 8) | int(colour[2]))
        for object_id in object_ids
        for colour in (id2rgb(int(object_id))[::-1],)
    }


def _dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    """Return a circular binary dilation without changing the caller's mask."""
    if radius <= 0:
        return mask.astype(bool, copy=True)
    diameter = 2 * radius + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (diameter, diameter))
    return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)


def _surface_support(
    segmentation_codes: np.ndarray,
    component: np.ndarray,
    excluded: np.ndarray,
    target_mask: np.ndarray,
    target_codes: set[int],
    allowed_codes: set[int] | None = None,
    ring_width: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float, int] | None:
    """Find reliable local background labels around one footprint component.

    The returned seed pixels are an annulus around the component.  Their labels
    become the local *2-D* Voronoi seeds used for both the semantic and RGB
    repair.  This is an image-space completion step; it does not claim to add
    new 3-D RadFoam cells.
    """
    area = int(component.sum())
    if area == 0:
        return None

    # The annulus grows gently with a footprint, but is intentionally local so
    # a distant instance of the same class cannot donate the wrong material.
    if ring_width is None:
        outer_radius = int(np.clip(np.sqrt(area) * 0.7 + 12, 12, 72))
        inner_radius = min(max(1, outer_radius // 6), 6)
    else:
        outer_radius = max(2, int(ring_width))
        inner_radius = 0
    if outer_radius >= 48:
        distance = cv2.distanceTransform((~component).astype(np.uint8), cv2.DIST_L2, 5)
        annulus = (distance <= outer_radius) & (distance > inner_radius)
    else:
        annulus = _dilate(component, outer_radius) & ~_dilate(component, inner_radius)
    known = annulus & ~excluded & ~target_mask
    if allowed_codes is not None:
        known &= np.isin(segmentation_codes, list(allowed_codes))
    known_count = int(known.sum())
    if known_count < 16:
        return None

    values, counts = np.unique(segmentation_codes[known], return_counts=True)
    order = np.argsort(counts)[::-1]
    min_count = max(12, int(np.ceil(known_count * 0.03)))
    selected: list[int] = []
    selected_count = 0
    dominant_fraction = 0.0
    for index in order:
        code = int(values[index])
        count = int(counts[index])
        if code in target_codes or count < min_count:
            continue
        if not selected:
            dominant_fraction = count / known_count
        selected.append(code)
        selected_count += count
        # Two surfaces cover an ordinary intersection; a third is sufficient
        # for a small table/mattress/floor junction without inviting far-away
        # semantic noise into the repair.
        if selected_count / known_count >= 0.85 or len(selected) == 3:
            break

    coverage = selected_count / known_count
    if not selected or coverage < 0.70:
        return None

    selected_array = np.asarray(selected, dtype=segmentation_codes.dtype)
    seeds = known & np.isin(segmentation_codes, selected_array)
    if int(seeds.sum()) < 16:
        return None
    return seeds, selected_array, dominant_fraction, coverage, outer_radius


def _grey_artifact_mask(
    rgb_bgr: np.ndarray,
    target_mask: np.ndarray,
    allowed_region: np.ndarray | None = None,
) -> np.ndarray:
    """Return dark/neutral *candidate* residue, never the target-ID mask itself.

    A target label is only a location hint later in the pipeline.  The old
    ``retained | target_mask`` behaviour is deliberately absent here: it was
    the reason a complete residual object silhouette could become an inpaint
    hole even when only its contact footprint needed repair.
    """
    del target_mask  # Kept in the signature for callers from earlier versions.
    hsv = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2HSV)
    saturation = hsv[..., 1]
    value = hsv[..., 2]
    blue, green, red = cv2.split(rgb_bgr)
    chroma = np.maximum(np.maximum(blue, green), red) - np.minimum(np.minimum(blue, green), red)

    # Use local contrast as well as an absolute grey test.  A genuine black
    # object is normally dark throughout, while a triangulation footprint is a
    # dark patch inside a lighter surface.  The later semantic check rejects
    # real dark objects whose label differs from their surroundings.
    sigma = max(7.0, min(value.shape) / 36.0)
    if allowed_region is not None and np.any(allowed_region):
        # A wide, uniformly hazy footprint must not lose its centre merely
        # because a small blur sees only other hazy pixels there.
        sigma = max(sigma, np.sqrt(np.count_nonzero(allowed_region)) * 0.65)
    local_value = cv2.GaussianBlur(value, (0, 0), sigmaX=sigma, sigmaY=sigma)
    locally_dark = local_value.astype(np.int16) - value.astype(np.int16) >= 14
    neutral = (saturation < 95) & (chroma < 80)
    candidate = neutral & (value < 205) & locally_dark
    if allowed_region is not None:
        if allowed_region.shape != candidate.shape:
            raise ValueError("The contact region must have the frame's height and width.")
        # Restrict BEFORE connectivity/morphology: a dark seam leading outside
        # the contact must not turn the whole object silhouette into one hole.
        candidate &= allowed_region > 0

    # Fragmented triangular cells frequently have one-pixel gaps.  The small
    # close joins only those cells; final expansion happens per component.
    candidate_u8 = cv2.morphologyEx(
        candidate.astype(np.uint8),
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    if allowed_region is not None:
        candidate_u8[allowed_region == 0] = 0

    component_count, component_labels, statistics, _centroids = cv2.connectedComponentsWithStats(
        candidate_u8, connectivity=8
    )
    height, width = candidate.shape
    max_visual_area = int(height * width * 0.08)
    min_visual_area = 16
    retained = np.zeros_like(candidate, dtype=bool)

    for label in range(1, component_count):
        x, y, component_width, component_height, area = statistics[label]
        component = component_labels == label
        touches_border = x == 0 or y == 0 or x + component_width == width or y + component_height == height

        fill_ratio = area / max(1, component_width * component_height)
        if (
            min_visual_area <= area <= max_visual_area
            and not touches_border
            and component_width < width * 0.60
            and component_height < height * 0.60
            # Isolated marker strokes and seams tend to have a much lower fill
            # ratio than a footprint or a cluster of missing Voronoi cells.
            and fill_ratio >= 0.025
        ):
            retained |= component

    return retained


def _post_removal_mask(
    rgb_bgr: np.ndarray,
    segmentation_bgr: np.ndarray,
    object_ids: list[int],
    pad: int,
    max_footprint_fraction: float = 0.03,
    location_guided: bool = False,
    contact_region: np.ndarray | None = None,
    surface_ids: list[int] | None = None,
    ring_width: int = 6,
    original_target: np.ndarray | None = None,
) -> tuple[np.ndarray, int, int]:
    """Select only small, background-supported post-removal footprints.

    A component must be dark/neutral, locally darker than its surrounding
    surface, size-bounded, and semantically compatible with its annulus. The
    supplied contact_region restricts detection before connectivity and bounds
    the final padded mask. The legacy location_guided option alone is only a
    detection hint; its caller must supply its own spatial restriction. Target
    labels are never added to the repair mask.
    """
    target_mask = _post_removal_target_mask(segmentation_bgr, object_ids)
    if contact_region is not None:
        return _contact_patch_mask(
            rgb_bgr, segmentation_bgr, contact_region, object_ids,
            surface_ids, max_footprint_fraction, ring_width, original_target,
        )
    candidate_mask = _grey_artifact_mask(rgb_bgr, target_mask, contact_region)
    if not candidate_mask.any():
        return np.zeros(candidate_mask.shape, dtype=np.uint8), int(target_mask.sum()), 0

    height, width = candidate_mask.shape
    frame_area = height * width
    max_area = max(32, int(frame_area * max_footprint_fraction))
    segmentation_codes = _colour_codes(segmentation_bgr)
    target_codes = _target_colour_codes(object_ids)
    allowed_codes = None if surface_ids is None else _target_colour_codes(surface_ids)
    luminance = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
    excluded = _dilate(candidate_mask, 1)
    global_codes, global_counts = np.unique(segmentation_codes, return_counts=True)
    global_area_by_code = {
        int(code): int(count) for code, count in zip(global_codes, global_counts)
    }

    # Distance to a target remnant is evaluated only as evidence for a dark
    # component.  It does not expand, copy, or otherwise turn that remnant into
    # a repair region.
    target_distance = None
    if target_mask.any():
        target_distance = cv2.distanceTransform((~target_mask).astype(np.uint8), cv2.DIST_L2, 5)

    component_count, component_labels, statistics, _centroids = cv2.connectedComponentsWithStats(
        candidate_mask.astype(np.uint8), connectivity=8
    )
    selected = np.zeros_like(candidate_mask, dtype=bool)
    selected_core_pixels = 0
    for label in range(1, component_count):
        x, y, component_width, component_height, area = statistics[label]
        if area > max_area or area < 16:
            continue
        if x == 0 or y == 0 or x + component_width == width or y + component_height == height:
            continue
        if component_width > width * 0.40 or component_height > height * 0.40:
            continue

        component = component_labels == label
        support = _surface_support(
            segmentation_codes, component, excluded, target_mask, target_codes, allowed_codes
        )
        if support is None:
            continue
        seed_pixels, surface_codes, dominant_fraction, coverage, _outer_radius = support

        # A footprint should already be classified as one of the nearby
        # background surfaces.  This distinguishes a dark missing table patch
        # from an actual black mouse, marker, or furniture edge.
        compatible_codes = surface_codes
        if location_guided:
            # A true missing region can have the unlabeled black segmentation
            # code or a remaining target label instead of the support label.
            compatible_codes = np.concatenate((surface_codes, np.asarray(
                [0, *target_codes], dtype=segmentation_codes.dtype)))
        semantic_match = float(np.isin(segmentation_codes[component], compatible_codes).mean())
        local_contrast = float(np.median(luminance[seed_pixels]) - np.median(luminance[component]))
        if semantic_match < 0.70 or local_contrast < 12.0:
            continue

        anchored = False
        if target_distance is not None:
            anchor_radius = int(np.clip(np.sqrt(area) * 0.55 + 10, 16, 64))
            anchored = float(target_distance[component].min()) <= anchor_radius

        if not location_guided and target_distance is not None and not anchored:
            # When any residual target label survives, it is the only reliable
            # location cue available after removal.  Do not guess at unrelated
            # dark regions elsewhere in the scene.
            continue

        # If the remover leaves no target-labelled pixels at all, allow a
        # stricter fallback only for a sizeable patch embedded in a broad local
        # surface.  This covers a cleanly labelled table/floor footprint while
        # rejecting the narrow dark strokes and small objects that can also be
        # neutral and locally dark.
        if target_distance is None and not location_guided:
            component_aspect = component_width / max(component_height, 1)
            component_surface_codes, component_surface_counts = np.unique(
                segmentation_codes[component], return_counts=True
            )
            best_index = int(np.argmax(component_surface_counts))
            best_code = int(component_surface_codes[best_index])
            best_fraction = int(component_surface_counts[best_index]) / area
            is_broad_background = global_area_by_code.get(best_code, 0) >= int(frame_area * 0.12)
            min_unanchored_area = max(48, int(frame_area * 0.001))
            if (
                area < min_unanchored_area
                or not 0.75 <= component_aspect <= 5.0
                or best_fraction < 0.75
                or not is_broad_background
                or semantic_match < 0.88
                or coverage < 0.82
                or local_contrast < 22.0
            ):
                continue
        elif not location_guided and dominant_fraction < 0.55 and not (len(surface_codes) == 2 and coverage >= 0.85):
            # An anchored component at a complex multi-surface junction has no
            # sufficiently stable donor material.  A clean two-surface split is
            # still allowed so a real table/floor boundary can be continued.
            continue

        expanded = _expand_mask(component, pad).astype(bool)
        if contact_region is not None:
            expanded &= contact_region > 0
        if int(expanded.sum()) > int(max_area * 1.35):
            continue
        selected |= expanded
        selected_core_pixels += int(area)

    return selected.astype(np.uint8) * 255, int(target_mask.sum()), selected_core_pixels


def _contact_patch_mask(
    rgb_bgr, segmentation_bgr, contact_region, object_ids, surface_ids,
    max_fraction, ring_width, original_target=None,
):
    """Select the entire CLOSED, supported contact footprint, not just seams.

    This mask deliberately includes the footprint's interior even when its
    pixels have already acquired the correct table/floor semantic label. It
    is bounded by the estimated object's BOTTOM patch, not its upper volume.
    Foreground labels are excluded; actual visible foreground occlusion was
    rejected by the depth test upstream.
    """
    region = np.asarray(contact_region) > 0
    if region.shape != rgb_bgr.shape[:2]:
        raise ValueError("The contact region must match the rendered frame.")
    codes = _colour_codes(segmentation_bgr)
    target = _post_removal_target_mask(segmentation_bgr, object_ids)
    target_codes = _target_colour_codes(object_ids)
    allowed = None if surface_ids is None else _target_colour_codes(surface_ids)
    if allowed is not None:
        compatible = np.isin(codes, [0, *target_codes, *allowed])
        if original_target is not None:
            if np.shape(original_target) != region.shape:
                raise ValueError("Original target mask must match the rendered frame.")
            # Pixels actually occupied by the removed object can be assigned
            # a spurious label by the enlarged post-removal cells.
            compatible |= np.asarray(original_target, dtype=bool)
        region &= compatible
    selected = np.zeros(region.shape, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8), 8)
    max_area = int(region.size * max_fraction)
    core = 0
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < 16 or area > max_area:
            continue
        component = labels == label
        support = _surface_support(
            codes, component, region, target, target_codes,
            allowed, ring_width=ring_width,
        )
        if support is None:
            continue
        # The camera-plane intersection and depth/semantic checks already
        # restrict this component to the actual support footprint.  The old
        # median-colour difference test frequently rejected a hole that had
        # already inherited the correct *label* but not correct RGB/geometry.
        # Treat every supported footprint pixel as damaged, not only its dark
        # triangles, so the seam and the 1-2-cell halo are completed together.
        selected[component] = 255
        core += area
    return selected, int(target.sum()), core


def _copy_nearest_known_pixels(image: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """Fill categorical segmentation colours without introducing blended labels.

    ``distanceTransformWithLabels`` gives every hole pixel the ID of its nearest
    zero (known) pixel.  Looking up that source colour is a nearest-neighbour
    fill, unlike normal image inpainting, which would create invalid mixed
    segmentation colours.
    """
    if not np.any(hole_mask):
        return image.copy()
    if np.all(hole_mask):
        raise RuntimeError("The removal mask covers the entire frame; no background remains to fill it.")

    binary_hole = (hole_mask > 0).astype(np.uint8)
    _distance, labels = cv2.distanceTransformWithLabels(
        binary_hole,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )

    result = image.copy()
    known = binary_hole == 0
    # In DIST_LABEL_PIXEL mode every zero pixel owns a unique positive label.
    # Build the lookup from those known pixels instead of assuming scan order.
    source_labels = labels[known]
    source_colours = image[known]
    lookup = np.zeros((int(labels.max()) + 1, image.shape[2]), dtype=image.dtype)
    lookup[source_labels] = source_colours
    result[~known] = lookup[labels[~known]]
    return result


def _nearest_seed_labels(seed_pixels: np.ndarray) -> np.ndarray:
    """Label every pixel by its closest local support seed.

    OpenCV's pixel-labelled distance transform gives the desired Voronoi map
    without interpolating semantic colours.  Only the caller's small annular
    support is supplied as a seed set.
    """
    if not seed_pixels.any():
        raise ValueError("A semantic footprint repair needs at least one surrounding seed pixel.")
    distance_input = np.ones(seed_pixels.shape, dtype=np.uint8)
    distance_input[seed_pixels] = 0
    _distance, labels = cv2.distanceTransformWithLabels(
        distance_input,
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    return labels


def _screened_poisson_blend(
    guide_bgr: np.ndarray,
    boundary_bgr: np.ndarray,
    destination: np.ndarray,
    iterations: int,
    screen_weight: float = 0.25,
) -> np.ndarray:
    """Refine a CLOSED 2-D footprint using fixed same-surface boundary pixels.

    This is a screened Poisson solver, NOT repeated Gaussian smoothing. It
    preserves the texture gradients of the synthesized/3-D-guided source while
    forcing the reconstructed patch to meet its intact neighbours. Only the
    destination pixels change; the passes do not alter any 3-D topology.
    The caller crops to one footprint to keep cost modest.
    """
    guide = guide_bgr.astype(np.float32)
    if iterations <= 0 or not destination.any() or destination.all():
        return np.uint8(np.clip(np.rint(guide), 0, 255))
    # Solve for a correction to the guide. At clean exterior pixels the
    # correction is the measured colour minus the synthesized background.
    correction = boundary_bgr.astype(np.float32) - guide
    correction[destination] = 0
    neighbour_kernel = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], np.float32)
    for step in range(iterations):
        neighbours = cv2.filter2D(correction, -1, neighbour_kernel, borderType=cv2.BORDER_REFLECT_101)
        updated = neighbours[destination] / (4.0 + screen_weight)
        converged = step % 8 == 0 and np.max(np.abs(updated - correction[destination])) < 0.02
        correction[destination] = updated
        if converged:
            break
    return np.uint8(np.clip(np.rint(guide + correction), 0, 255))


def _trim_colour_outlier_donors(image_bgr: np.ndarray, donors: np.ndarray) -> np.ndarray:
    """Exclude a small number of extreme same-label donors when well supported.

    Surface labels can cover a few damaged cells beyond the mask. A robust
    colour-distance fence prevents those cells from being extended into the
    hole. If too much of the material would be discarded, retain all samples:
    it may be a genuinely patterned or multi-coloured surface.
    """
    count = int(np.count_nonzero(donors))
    if count < 64:
        return donors
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    values = lab[donors]
    median = np.median(values, axis=0)
    distance = np.linalg.norm(values - median, axis=1)
    q1, q3 = np.quantile(distance, [0.25, 0.75])
    cutoff = q3 + 1.5 * max(float(q3 - q1), 2.0)
    inliers = distance <= cutoff
    removed = count - int(inliers.sum())
    if removed == 0 or removed > count * 0.12 or int(inliers.sum()) < 32:
        return donors
    filtered = donors.copy()
    filtered[donors] = inliers
    return filtered


def _fit_support_colour(image_bgr, donors):
    """Estimate the lighting gradient of a locally smooth supporting surface."""
    y, x = np.nonzero(donors)
    if len(y) < 64:
        return None, donors
    height, width = donors.shape
    x_axis = np.linspace(-1, 1, width, dtype=np.float32)
    y_axis = np.linspace(-1, 1, height, dtype=np.float32)
    design = np.column_stack((np.ones_like(x_axis[x]), x_axis[x], y_axis[y]))
    values = image_bgr[donors].astype(np.float32)
    stride = max(1, len(values) // 12000)
    samples, colours = design[::stride], values[::stride]
    coefficients = np.vstack((np.median(colours, axis=0), np.zeros((2, 3))))
    for _ in range(6):
        error = np.max(np.abs(samples @ coefficients - colours), axis=1)
        scale = max(4.0, min(16.0, float(np.median(error))))
        weight = 1 / (1 + np.square(error / scale))
        root_weight = np.sqrt(weight)
        coefficients, _, rank, _ = np.linalg.lstsq(
            samples * root_weight[:, None], colours * root_weight[:, None], rcond=None
        )
        if rank < 3:
            return None, donors

    error = np.max(np.abs(design @ coefficients - values), axis=1)
    typical = float(np.quantile(error, 0.65))
    if typical > 18:
        return None, donors
    inliers = error <= np.clip(typical * 2.2, 10, 28)
    clean = donors.copy()
    clean[donors] = inliers
    low, high = np.quantile(values[inliers], [0.05, 0.95], axis=0)
    prior = (coefficients[0] + x_axis[None, :, None] * coefficients[1] +
             y_axis[:, None, None] * coefficients[2])
    prior = np.clip(prior, low - 8, high + 8).astype(np.float32)
    return prior, clean


def _extend_discoloured_edges(
    rgb, segmentation, mask, visible, surface_ids, max_fraction, uncertain=None,
):
    """Include connected fringe pixels whose colour disagrees with a smooth support."""
    initial = mask > 0
    if not initial.any() or not np.any(visible & ~initial):
        return mask
    codes = _colour_codes(segmentation)
    support_codes = _target_colour_codes(surface_ids)
    known_support = np.isin(codes, list(support_codes))
    unknown = codes == 0
    if uncertain is not None:
        unknown |= uncertain
    unknown &= ~known_support
    count, components, stats, _ = cv2.connectedComponentsWithStats(
        initial.astype(np.uint8), connectivity=8
    )
    result = initial.copy()
    height, width = initial.shape
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        radius = int(np.clip(np.sqrt(area) * 0.36, 5, 72))
        rows = slice(max(y - 2 * radius, 0), min(y + h + 2 * radius, height))
        cols = slice(max(x - 2 * radius, 0), min(x + w + 2 * radius, width))
        component = components[rows, cols] == label
        exterior = ~initial[rows, cols]
        image = rgb[rows, cols]
        local_codes = codes[rows, cols]
        outer_ring = _dilate(component, 2 * radius) & ~_dilate(component, radius // 2)
        near = _dilate(component, radius) & visible[rows, cols] & exterior
        seam_neighbourhood = _dilate(component, int(np.clip(np.sqrt(area) * 0.08, 2, 12)))
        grown = component.copy()
        for code in support_codes.intersection(np.unique(local_codes[outer_ring])):
            material = local_codes == code
            if not np.any(material & seam_neighbourhood):
                continue
            prior, clean = _fit_support_colour(image, outer_ring & exterior & material)
            if prior is None:
                continue
            error = np.max(np.abs(image.astype(np.float32) - prior), axis=2)
            noise = float(np.quantile(error[clean], 0.8))
            eligible = near & (material | unknown[rows, cols])
            anomaly = eligible & (error > max(10, noise * 1.7))
            _, joined = cv2.connectedComponents((seam_neighbourhood | anomaly).astype(np.uint8))
            attached = anomaly & np.isin(joined, np.unique(joined[component]))
            grown |= _dilate(attached, 3) & eligible
        closed = cv2.morphologyEx(
            grown.astype(np.uint8), cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        ).astype(bool)
        grown |= closed & near & (known_support[rows, cols] | unknown[rows, cols])
        if np.count_nonzero(grown) <= max_fraction * initial.size:
            result[rows, cols] |= grown
    return result.astype(np.uint8) * 255


def _reference_contact_materials(
    rgb, segmentation, original_rgb, original_segmentation, original_target, visible, surface_ids,
):
    """Use observed labels to separate the support and adjacent materials."""
    original_codes = _colour_codes(original_segmentation)
    on_support = np.isin(original_codes, list(_target_colour_codes(surface_ids)))
    foreign = visible & ~original_target & ~on_support & (original_codes != 0)
    protected = np.zeros_like(visible)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    for code in np.unique(original_codes[foreign]):
        material = original_codes == code
        interior = cv2.morphologyEx(material.astype(np.uint8), cv2.MORPH_OPEN, kernel) > 0
        protected |= _dilate(interior, 2) & material & foreign
    observed_support = visible & on_support & ~original_target
    rgb[protected] = original_rgb[protected]
    known = protected | observed_support
    segmentation[known] = original_segmentation[known]
    uncertain = visible & ~protected & (original_target | foreign | (original_codes == 0))
    return protected, uncertain


def _image_fallback_mask(
    rgb, segmentation, original_rgb, anchor, object_ids,
    accepted, pad, max_fraction, same_depth=None,
):
    """Repair visible residue within a former target using its local background."""
    selected = np.zeros_like(anchor)
    budget = int(anchor.size * max_fraction) - int(np.count_nonzero(accepted & anchor))
    if not anchor.any() or budget < 8:
        return selected
    residual = _post_removal_target_mask(segmentation, object_ids)
    target_codes = _target_colour_codes(object_ids)
    codes = _colour_codes(segmentation)
    colour_change = np.max(cv2.absdiff(rgb, original_rgb), axis=2)
    max_distance = float(np.clip(np.sqrt(budget) * 0.45, 16, 96))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(anchor.astype(np.uint8))
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        if area < 8:
            continue
        padding = int(max_distance) + 8
        rows = slice(max(0, y - padding), min(anchor.shape[0], y + h + padding))
        cols = slice(max(0, x - padding), min(anchor.shape[1], x + w + padding))
        component = labels[rows, cols] == label
        available = component & ~accepted[rows, cols]
        if not available.any():
            continue
        local_codes = codes[rows, cols]
        remaining = residual[rows, cols]
        support = _surface_support(
            local_codes, component, anchor[rows, cols] | accepted[rows, cols],
            remaining, target_codes,
        )
        if support is None:
            continue
        seeds, surface_codes, _, _, _ = support
        distance = cv2.distanceTransform((~seeds).astype(np.uint8), cv2.DIST_L2, 5)
        changed = colour_change[rows, cols]
        local_rgb = rgb[rows, cols]
        known_surface = np.isin(local_codes, surface_codes)
        missing = (local_codes == 0) & ~known_surface
        damage = remaining | ((changed >= 10) & missing)
        matches_background = np.zeros_like(available)
        for code in surface_codes:
            donors = seeds & (local_codes == code)
            prior, clean = _fit_support_colour(local_rgb, donors)
            if prior is not None:
                error = np.max(np.abs(local_rgb.astype(np.float32) - prior), axis=2)
                outlier = error > max(14, 2 * float(np.quantile(error[clean], 0.8)))
            else:
                low, high = np.quantile(local_rgb[donors], [0.05, 0.95], axis=0)
                margin = np.maximum(10, (high - low) * 0.15)
                outlier = np.any((local_rgb < low - margin) | (local_rgb > high + margin), axis=2)
            matches_background |= ~outlier
            damage |= (changed >= 10) & (local_codes == code) & outlier
        # A relabelled remnant still resembles the old target and is at its
        # depth. Newly revealed objects are normally farther away.
        lingering = np.zeros_like(available)
        if same_depth is not None:
            lingering = same_depth[rows, cols] & (changed <= 18) & ~matches_background
            damage |= lingering
        usable = available & (distance <= max_distance)
        compatible = remaining | missing | known_surface | lingering
        repair = _expand_mask(damage & usable, pad).astype(bool) & usable & compatible
        indices = np.flatnonzero(repair)
        if len(indices) > budget:
            closest = np.argsort(distance.ravel()[indices], kind="stable")[:budget]
            repair.fill(False)
            repair.flat[indices[closest]] = True
        selected[rows, cols] |= repair
    return selected


def _continue_support_shading(guide, geometry, donors, area):
    """Continue lighting variation from clean pixels around the footprint."""
    residual = geometry.astype(np.float32) - guide
    residual[~donors] = 0
    weights = donors.astype(np.float32)
    sigma = float(np.clip(np.sqrt(area) * 0.13, 4, 27))
    colour = cv2.GaussianBlur(residual, (0, 0), sigma)
    support = cv2.GaussianBlur(weights, (0, 0), sigma)
    return guide + colour / (support[..., None] + 0.04)


def _inpaint_surface_partitions(
    raw_rgb_bgr: np.ndarray,
    segmentation_codes: np.ndarray,
    full_repair_mask: np.ndarray,
    component: np.ndarray,
    assigned_codes: np.ndarray,
    result_rgb_bgr: np.ndarray,
    inpaint_radius: float,
    method: int,
    context_radius: int,
    blend_iterations: int = 3001,
    geometry_weight: float = 0.65,
) -> None:
    """Repair the complete enclosed footprint, one material at a time.

    Smooth materials follow a robust lighting gradient fitted to their clean
    neighbours. Patterned surfaces use same-material inpainting and retain
    compatible detail from the repaired geometry.
    """
    height, width = component.shape
    surface_codes = np.unique(assigned_codes[component])
    padding = max(context_radius, int(np.ceil(inpaint_radius * 3)), 12)

    for surface_code in surface_codes:
        destination = component & (assigned_codes == surface_code)
        if not destination.any():
            continue
        ys, xs = np.nonzero(destination)
        y0 = max(0, int(ys.min()) - padding)
        y1 = min(height, int(ys.max()) + padding + 1)
        x0 = max(0, int(xs.min()) - padding)
        x1 = min(width, int(xs.max()) + padding + 1)
        geometry = raw_rgb_bgr[y0:y1, x0:x1]
        codes_crop = segmentation_codes[y0:y1, x0:x1]
        hole = full_repair_mask[y0:y1, x0:x1]
        dest = destination[y0:y1, x0:x1]
        donors = (codes_crop == surface_code) & ~hole
        if int(donors.sum()) < 16:
            continue
        donors &= _dilate(dest, padding)
        if np.count_nonzero(donors) < 16:
            continue
        interior = cv2.distanceTransform(dest.astype(np.uint8), cv2.DIST_L2, 5)
        feather = float(np.clip(np.sqrt(dest.sum()) * 0.09, 4, 16))
        edge_weight = 1 - np.clip((interior[dest] - 1) / feather, 0, 1)
        geometry_limit = geometry_weight + (1 - geometry_weight) * edge_weight
        same_material = codes_crop[dest] == surface_code
        guide, clean = _fit_support_colour(geometry, donors & ~_dilate(hole, 3))
        if guide is not None:
            guide = _continue_support_shading(guide, geometry, clean, int(dest.sum()))
            residual = np.max(np.abs(geometry.astype(np.float32) - guide), axis=2)
            noise = float(np.quantile(residual[clean], 0.75))
            boundary = guide.copy()
            boundary[clean] = geometry[clean]
            # Keep intact edge samples without propagating a residual shadow
            # from the removed object back into the footprint.
            edge = donors & _dilate(dest, 1) & (residual <= max(9, noise * 2))
            boundary[edge] = geometry[edge]
            completed = _screened_poisson_blend(
                guide, boundary, dest, blend_iterations, screen_weight=0.08
            )
            agreement = np.clip((residual[dest] - max(3, noise)) / max(7, noise), 0, 1)
            trust = geometry_limit * (1 - agreement) * same_material
        else:
            donors = _trim_colour_outlier_donors(geometry, donors)
            source = geometry.copy()
            foreign = ~donors & ~hole
            if foreign.any():
                nearest = _nearest_seed_labels(donors)
                lookup = np.zeros((int(nearest.max()) + 1, 3), dtype=geometry.dtype)
                lookup[nearest[donors]] = geometry[donors]
                source[foreign] = lookup[nearest[foreign]]
            synthesized = cv2.inpaint(source, hole.astype(np.uint8) * 255, inpaint_radius, method)
            geometry_lab = cv2.cvtColor(geometry, cv2.COLOR_BGR2LAB).astype(np.float32)
            synthesized_lab = cv2.cvtColor(synthesized, cv2.COLOR_BGR2LAB).astype(np.float32)
            difference = np.linalg.norm(geometry_lab - synthesized_lab, axis=2)
            spread = np.ptp(np.quantile(geometry_lab[donors], [0.1, 0.9], axis=0), axis=0)
            agreement = float(np.clip(np.linalg.norm(spread) * 0.55, 12, 30))
            trust = geometry_limit * np.exp(-np.square(difference[dest] / agreement)) * same_material
            completed = synthesized
        fill = completed[dest].astype(np.float32)
        fill += trust[:, None] * (geometry[dest].astype(np.float32) - fill)
        result_rgb_bgr[y0:y1, x0:x1][dest] = np.uint8(np.clip(np.rint(fill), 0, 255))


def _complete_footprints_from_surroundings(
    raw_rgb_bgr: np.ndarray,
    raw_segmentation_bgr: np.ndarray,
    repair_mask: np.ndarray,
    object_ids: list[int],
    inpaint_radius: float,
    method: int,
    surface_ids: list[int] | None = None,
    blend_iterations: int = 3001,
    geometry_weight: float = 0.65,
    donor_exclusion: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Fill accepted CLOSED footprints with local semantic-background completion.

    The segmentation is assigned from a local Voronoi map first.  RGB then uses
    per-surface inpainting with same-label donors, which preserves a boundary
    through a table/floor or mattress/table footprint rather than smearing one
    side across the other.
    """
    full_repair_mask = repair_mask > 0
    if not full_repair_mask.any():
        return raw_rgb_bgr.copy(), raw_segmentation_bgr.copy(), 0
    excluded = full_repair_mask if donor_exclusion is None else full_repair_mask | donor_exclusion

    segmentation_codes = _colour_codes(raw_segmentation_bgr)
    target_mask = _post_removal_target_mask(raw_segmentation_bgr, object_ids)
    target_codes = _target_colour_codes(object_ids)
    allowed_codes = None if surface_ids is None else _target_colour_codes(surface_ids)
    component_count, component_labels, _statistics, _centroids = cv2.connectedComponentsWithStats(
        full_repair_mask.astype(np.uint8), connectivity=8
    )

    result_rgb = raw_rgb_bgr.copy()
    result_segmentation = raw_segmentation_bgr.copy()
    completed_pixels = 0
    for label in range(1, component_count):
        component = component_labels == label
        support = _surface_support(
            segmentation_codes,
            component,
            excluded,
            target_mask,
            target_codes,
            allowed_codes,
            ring_width=96 if donor_exclusion is not None else None,
        )
        if support is None:
            # A mask that lost its semantic annulus is safer left untouched
            # than filled from a distant or incompatible surface.
            continue
        seed_pixels, surface_codes, _dominant_fraction, _coverage, context_radius = support

        # A second annulus label is useful only when the missing patch itself
        # reaches that label.  Otherwise it is usually an adjacent object (for
        # example, the black keyboard beside a table) and allowing it to claim
        # part of the hole creates a new ring-shaped artefact.  A real
        # table/floor or mattress/table crossing occupies a meaningful portion
        # of the footprint on both sides and retains both labels.
        component_values, component_counts = np.unique(
            segmentation_codes[component], return_counts=True
        )
        component_fraction = {
            int(code): int(count) / int(component.sum())
            for code, count in zip(component_values, component_counts)
        }
        present_surface_codes = np.asarray(
            [
                int(code)
                for code in surface_codes
                if component_fraction.get(int(code), 0.0) >= 0.05
            ],
            dtype=segmentation_codes.dtype,
        )
        if present_surface_codes.size == 0:
            # A pad pixel can make a very small component miss the threshold;
            # fall back to the dominant annular surface rather than broadening
            # the repair to a foreign label.
            present_surface_codes = surface_codes[:2]
        seed_pixels &= np.isin(segmentation_codes, present_surface_codes)
        if not seed_pixels.any():
            continue
        nearest_labels = _nearest_seed_labels(seed_pixels)
        source_labels = nearest_labels[seed_pixels]
        max_label = int(nearest_labels.max())

        # Each zero seed owns a distinct label in DIST_LABEL_PIXEL mode.  Use
        # that identity to retrieve its exact RGB and segmentation colour.
        semantic_lookup = np.zeros(max_label + 1, dtype=segmentation_codes.dtype)
        semantic_lookup[source_labels] = segmentation_codes[seed_pixels]
        assigned_codes = semantic_lookup[nearest_labels]
        # Keep observed table/floor/mattress boundaries exactly where reliable.
        # Voronoi continuation is needed only for missing/target/unknown labels.
        trusted = component & np.isin(segmentation_codes, present_surface_codes)
        assigned_codes[trusted] = segmentation_codes[trusted]
        segmentation_lookup = np.zeros((max_label + 1, 3), dtype=raw_segmentation_bgr.dtype)
        segmentation_lookup[source_labels] = raw_segmentation_bgr[seed_pixels]
        result_segmentation[component] = segmentation_lookup[nearest_labels[component]]
        result_segmentation[trusted] = raw_segmentation_bgr[trusted]
        # Do NOT overwrite the repaired 3-D geometry with nearest-neighbour
        # RGB. That discarded real texture and produced a smooth glass-like
        # patch. Use neighbour colours only to guide missing-semantic regions;
        # the surface-aware solver below determines the final RGB.

        _inpaint_surface_partitions(
            raw_rgb_bgr,
            segmentation_codes,
            excluded,
            component,
            assigned_codes,
            result_rgb,
            inpaint_radius,
            method,
            context_radius,
            blend_iterations=blend_iterations,
            geometry_weight=geometry_weight,
        )
        completed_pixels += int(component.sum())

    return result_rgb, result_segmentation, completed_pixels


class _FFmpegVideoWriter:
    """Write H.264 and preserve every input frame in ``<video stem>_img``."""

    def __init__(self, output_path: Path, width: int, height: int, fps: int):
        if width <= 0 or height <= 0 or fps <= 0:
            raise ValueError("Video dimensions and frame rate must be positive.")
        self.output_path = Path(output_path)
        self.frame_dir = self.output_path.with_name(self.output_path.stem + "_img")
        self.width = width
        self.height = height
        self.frames_written = 0
        self.closed = False
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-vf",
            "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "18",
            str(self.output_path),
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            # This directory is reserved for this video's generated frames.
            # Preserve unrelated files and remove only old positive-number PNGs
            # so rerunning with fewer frames cannot leave stale trailing images.
            for path in self.frame_dir.iterdir():
                if (path.is_file() and path.suffix.lower() == ".png" and
                        path.stem.isascii() and path.stem.isdecimal() and int(path.stem) > 0):
                    path.unlink()
        except Exception:
            self.process.terminate()
            self.process.communicate()
            raise

    def write_bgr(self, frame: np.ndarray) -> None:
        if self.closed or self.process.stdin is None:
            raise RuntimeError("The video writer is closed or its input pipe is unavailable.")
        if frame.dtype != np.uint8 or frame.shape != (self.height, self.width, 3):
            raise ValueError("A video frame must be uint8 BGR with the configured height and width.")
        frame_path = self.frame_dir / f"{self.frames_written + 1}.png"
        try:
            if not cv2.imwrite(str(frame_path), frame):
                raise OSError(f"Could not save video input frame: {frame_path}")
            data = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()
            if self.process.stdin.write(data) != len(data):
                raise OSError(f"FFmpeg accepted an incomplete frame for {self.output_path}")
        except Exception:
            frame_path.unlink(missing_ok=True)
            raise
        self.frames_written += 1

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        pipe_error = None
        if self.process.stdin is not None:
            try:
                self.process.stdin.close()
            except BrokenPipeError as exc:
                pipe_error = exc
        error_text = self.process.stderr.read().decode("utf-8", errors="replace") if self.process.stderr else ""
        status = self.process.wait()
        if self.process.stderr is not None:
            self.process.stderr.close()
        if status != 0 or pipe_error is not None:
            self.output_path.unlink(missing_ok=True)
            for frame_index in range(1, self.frames_written + 1):
                (self.frame_dir / f"{frame_index}.png").unlink(missing_ok=True)
            raise RuntimeError(f"FFmpeg failed while writing {self.output_path}: {error_text.strip()}")


def _estimate_contact_points(points: np.ndarray, scene_up: np.ndarray) -> np.ndarray:
    """Estimate a target's bottom from its pre-removal 3-D classified points.

    This is a location cue, not a physical contact or support-plane estimate.
    Scattered classification outliers are removed before taking the lower slice.
    Each object ID should be processed separately so disconnected objects do not
    produce a single large convex hull.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]
    up = np.asarray(scene_up, dtype=np.float64).reshape(3)
    norm = np.linalg.norm(up)
    if len(points) < 8 or not np.isfinite(norm) or norm < 1e-8:
        return np.empty((0, 3), dtype=np.float64)
    up /= norm
    center = np.median(points, axis=0)
    distance = np.linalg.norm(points - center, axis=1)
    median = np.median(distance)
    mad = np.median(np.abs(distance - median))
    # MAD suppresses isolated misclassified points but does not assume world
    # axes or a particular object size.
    limit = median + max(3.5 * mad, median * 0.15, 1e-6)
    inliers = points[distance <= limit]
    if len(inliers) < 8:
        return np.empty((0, 3), dtype=np.float64)
    heights = inliers @ up
    low, high = np.quantile(heights, [0.03, 0.97])
    if high - low < 1e-8:
        return inliers
    # A thin lower section estimates the contact footprint while excluding the
    # tall body.  The upper threshold includes enough points for sparse models.
    return inliers[(heights >= low - 0.05 * (high - low)) &
                   (heights <= low + 0.18 * (high - low))]


def _project_contact_region(
    contact_points: np.ndarray,
    camera: dict,
    height: int,
    width: int,
    halo_pixels: int | None = None,
) -> np.ndarray:
    """Project one object's estimated 3-D bottom into a small image-space ROI.

    Camera axes match ``render_video._cam_to_rays``. Camera tensors are accepted
    as well as NumPy arrays. No visibility/occlusion test is implied by the
    projection; callers must gate *detected residue*, not fill this whole ROI.
    """
    def as_numpy(value):
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        return np.asarray(value, dtype=np.float64)

    points = as_numpy(contact_points).reshape(-1, 3)
    result = np.zeros((height, width), dtype=np.uint8)
    if len(points) < 3 or height < 2 or width < 2:
        return result
    right = as_numpy(camera["right"]).reshape(3)
    up = as_numpy(camera["up"]).reshape(3)
    forward = as_numpy(camera["forward"]).reshape(3)
    position = as_numpy(camera["position"]).reshape(3)
    tangent = np.tan(float(camera["fov"]) / 2.0)
    if not np.isfinite(tangent) or tangent <= 0:
        return result
    relative = points - position
    depth = relative @ forward
    valid = np.isfinite(relative).all(axis=1) & (depth > 1e-4)
    relative, depth = relative[valid], depth[valid]
    if len(depth) < 3:
        return result
    x = ((relative @ right) / (depth * tangent * width / height) + 1.0) * (width - 1) / 2.0
    y = (1.0 - (relative @ up) / (depth * tangent)) * (height - 1) / 2.0
    # A footprint can intersect the image even when its vertices are outside.
    if x.max() < 0 or x.min() >= width or y.max() < 0 or y.min() >= height:
        return result
    xy = np.stack([x, y], axis=1)
    xy[:, 0] = np.clip(xy[:, 0], -4 * width, 5 * width)
    xy[:, 1] = np.clip(xy[:, 1], -4 * height, 5 * height)
    # A few very distant projected outliers can otherwise create an enormous
    # hull.  Use robust image-space quantiles only for sufficiently dense sets.
    if len(xy) >= 30:
        lo = np.quantile(xy, 0.02, axis=0)
        hi = np.quantile(xy, 0.98, axis=0)
        trimmed = xy[np.all((xy >= lo) & (xy <= hi), axis=1)]
        if len(trimmed) >= 3:
            xy = trimmed
    hull = cv2.convexHull(np.rint(xy).astype(np.int32))
    cv2.fillConvexPoly(result, hull, 255)
    box = cv2.boundingRect(hull)
    # For planned 3-D contact patches, derive the halo from real cell spacing
    # projected into this camera; do not expand by an arbitrary 12% of the box.
    radius = (int(np.clip(round(max(box[2], box[3]) * 0.12), 3, 24))
              if halo_pixels is None else max(0, int(halo_pixels)))
    return (_dilate(result > 0, radius).astype(np.uint8) * 255)


def _projected_cell_spacing(plan: dict, camera: dict, height: int, width: int) -> float:
    """Approximate one 3-D support-cell width in pixels in this camera.

    Project basis vectors along the fitted plane to account for both distance
    and foreshortening.
    """
    def arr(x):
        return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)

    center = np.asarray(plan["contact_points"], dtype=np.float64).mean(axis=0)
    basis = np.asarray(plan["basis"], dtype=np.float64)
    cell = float(plan["spacing"])
    probes = np.stack((center, center + basis[:, 0] * cell,
                       center + basis[:, 1] * cell))
    position = arr(camera["position"]).reshape(3)
    right = arr(camera["right"]).reshape(3)
    up = arr(camera["up"]).reshape(3)
    forward = arr(camera["forward"]).reshape(3)
    relative = probes - position
    depth = relative @ forward
    if np.any(depth <= 1e-5):
        return 1.0
    tangent = np.tan(float(camera["fov"]) / 2)
    pixel_x = (1.0 + (relative @ right) / (depth * tangent * width / height)) * (width - 1) / 2
    pixel_y = (1.0 - (relative @ up) / (depth * tangent)) * (height - 1) / 2
    pixels = np.column_stack((pixel_x, pixel_y))
    lengths = np.linalg.norm(pixels[1:] - pixels[0], axis=1)
    return float(np.clip(np.median(lengths), 0.5, 30.0))


def _nearest_local_samples(samples: np.ndarray, queries: np.ndarray, k: int = 1):
    """Return nearby original samples without constructing a dense distance matrix."""
    samples = np.ascontiguousarray(samples, dtype=np.float32)
    queries = np.ascontiguousarray(queries, dtype=np.float32)
    k = min(int(k), len(samples))
    if not len(samples) or k < 1:
        raise ValueError("Nearest-surface lookup requires a nonempty donor set.")
    if not len(queries):
        return np.empty((0, k), np.int32), np.empty((0, k), np.float32)
    index = cv2.flann_Index(samples, dict(algorithm=1, trees=4))
    neighbours, distance_squared = index.knnSearch(queries, k, params=dict(checks=64))
    return neighbours, np.sqrt(np.maximum(distance_squared, 0))


def _fit_local_support_plane(points: np.ndarray, up: np.ndarray, tolerance: float):
    """Fit a locally flat support while rejecting vertical sides and sparse outliers."""
    if len(points) < 16:
        return None
    rng = np.random.default_rng(731)
    sample = points
    if len(sample) > 4096:
        sample = sample[rng.choice(len(sample), 4096, replace=False)]
    best = None
    best_count = 0
    for _ in range(80):
        a, b, c = sample[rng.choice(len(sample), 3, replace=False)]
        normal = np.cross(b - a, c - a)
        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            continue
        normal /= norm
        if normal @ up < 0:
            normal = -normal
        if normal @ up < 0.90:
            continue
        inside = np.abs(sample @ normal - a @ normal) <= tolerance
        count = int(inside.sum())
        if count > best_count:
            best, best_count = inside, count
    if best is None or best_count < max(16, int(len(sample) * 0.25)):
        return None
    selected = sample[best]
    center = np.median(selected, axis=0)
    _u, singular_values, vt = np.linalg.svd(selected - center, full_matrices=False)
    if len(singular_values) < 2 or singular_values[1] < max(tolerance * 0.25, 1e-8):
        return None
    normal = vt[-1]
    if normal @ up < 0:
        normal = -normal
    if normal @ up < 0.90:
        return None
    offset = float(np.median(selected @ normal))
    inliers = np.abs(points @ normal - offset) <= tolerance
    if int(inliers.sum()) < 16:
        return None
    return normal, offset, inliers


def _inside_contact_polygon(xy: np.ndarray, polygon: np.ndarray, margin: float = 0):
    """Evaluate a convex bottom-contact polygon in world-space plane coordinates."""
    # Scaling the half-plane products by each edge length makes margin a world
    # distance, so a small halo does not depend on polygon vertex spacing.
    polygon = np.asarray(polygon, dtype=np.float64).reshape(-1, 2)
    edges = np.roll(polygon, -1, axis=0) - polygon
    orientation = np.sign(cv2.contourArea(polygon.astype(np.float32), oriented=True))
    if orientation == 0:
        return np.zeros(len(xy), dtype=bool)
    inside = np.ones(len(xy), dtype=bool)
    for vertex, edge in zip(polygon, edges):
        side = (xy[:, 0] - vertex[0]) * edge[1] - (xy[:, 1] - vertex[1]) * edge[0]
        inside &= -orientation * side >= -margin * np.linalg.norm(edge) - 1e-10
    return inside


def _plan_contact_repairs(
    points: np.ndarray,
    labels: np.ndarray,
    densities: np.ndarray,
    object_ids: list[int],
    scene_up: np.ndarray,
    max_new_cells: int = 12000,
    kernel_cells: int = 2,
    surface_hints: dict[int, int] | None = None,
) -> list[dict]:
    """Plan small 3-D support patches using original cells as material donors.

    A Voronoi tessellation already fills space after deletion.  These sites
    constrain the enlarged cells near the contact to a locally fitted surface;
    copying a donor's optical density and appearance does not prescribe an
    exact Voronoi-cell volume. A second pass can use a wider search around
    the dominant adjacent material of objects without a standard fit.
    All returned donor indices refer to the original, unpruned model.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    labels = np.asarray(labels).reshape(-1)
    densities = np.asarray(densities).reshape(-1)
    up = np.asarray(scene_up, dtype=np.float64).reshape(3)
    if len(points) != len(labels) or len(points) != len(densities):
        raise ValueError("Points, labels and densities must describe the same original cells.")
    if max_new_cells < 1 or kernel_cells not in (1, 2) or not np.isfinite(up).all() or np.linalg.norm(up) < 1e-8:
        return []
    up = up / np.linalg.norm(up)
    axis = np.eye(3)[int(np.argmin(np.abs(up)))]
    first = np.cross(up, axis)
    first /= np.linalg.norm(first)
    basis = np.stack((first, np.cross(up, first)), axis=1)
    finite = np.isfinite(points).all(axis=1) & np.isfinite(densities)
    background = finite & ~np.isin(labels, object_ids) & (densities >= 0.01)
    all_xy = points @ basis
    all_height = points @ up
    plans = []
    per_object_budget = max_new_cells // max(1, len(object_ids))
    if per_object_budget < 1:
        return []

    for object_id in object_ids:
        hint = None if surface_hints is None else surface_hints.get(object_id)
        if surface_hints is not None and hint is None:
            continue
        wider_search = hint is not None
        object_points = points[finite & (labels == object_id)]
        if len(object_points) < 12:
            continue
        center = np.median(object_points, axis=0)
        radial = np.linalg.norm(object_points - center, axis=1)
        median = np.median(radial)
        mad = np.median(np.abs(radial - median))
        object_points = object_points[radial <= median + max(3.5 * mad, median * 0.15, 1e-6)]
        if len(object_points) < 12:
            continue
        object_height = object_points @ up
        low, high = np.quantile(object_height, [0.03, 0.97])
        object_span = max(float(high - low), 1e-6)
        # This is only the bottom band, never the object's full projected body.
        lower_band = low - object_span * (0.12 if wider_search else 0.03)
        bottom = object_points[(object_height >= lower_band) &
                               (object_height <= low + object_span * 0.10)]
        if len(bottom) < 6:
            continue
        bottom_xy = bottom @ basis
        polygon = cv2.convexHull(bottom_xy.astype(np.float32)).reshape(-1, 2)
        area = float(cv2.contourArea(polygon))
        if len(polygon) < 3 or area < 1e-10:
            continue
        footprint_center = np.median(bottom_xy, axis=0)
        radius = max(float(np.quantile(np.linalg.norm(bottom_xy - footprint_center, axis=1), 0.95)), 1e-5)
        # Classified sites are volumetric cell centres, not physical surface
        # samples: an object's lowest centres can lie below its support. Keep
        # the bottom polygon as the spatial anchor, but search the lower body
        # for actual intersection with a separately fitted background plane.
        contact_candidates = object_points[(object_height >= lower_band) &
                                           (object_height <= low + object_span * 0.35)]
        candidate_xy = contact_candidates @ basis
        reach = max(radius * 0.8, object_span * 0.10)
        lower_xy, upper_xy = polygon.min(axis=0) - reach, polygon.max(axis=0) + reach
        height_range = max(radius * 0.30, object_span * (0.28 if wider_search else 0.15), 1e-5)
        local = (background & np.all((all_xy >= lower_xy) & (all_xy <= upper_xy), axis=1) &
                 (all_height >= low - height_range) & (all_height <= low + height_range))
        if wider_search:
            local &= labels == hint
        local_indices = np.flatnonzero(local)
        if len(local_indices) < 24:
            continue
        values, counts = np.unique(labels[local_indices], return_counts=True)
        surfaces = []
        for value_index in np.argsort(counts)[::-1][:8]:
            if counts[value_index] < 24:
                continue
            surface_label = int(values[value_index])
            support_indices = local_indices[labels[local_indices] == surface_label]
            support_points = points[support_indices]
            probe = support_points[::max(1, len(support_points) // 512)][:512]
            _near, distances = _nearest_local_samples(support_points, probe, k=2)
            neighbour_distances = distances[:, -1]
            neighbour_distances = neighbour_distances[neighbour_distances > 1e-7]
            if not len(neighbour_distances):
                continue
            spacing = max(float(np.median(neighbour_distances)), radius / 150, 1e-6)
            tolerance = max(spacing * 1.5, object_span * 0.012,
                            radius * (0.05 if wider_search else 0.012))
            plane = _fit_local_support_plane(support_points, up, tolerance)
            if plane is None:
                continue
            normal, offset, plane_inliers = plane
            support_indices = support_indices[plane_inliers]
            # A nearby object's top can also fit a horizontal plane. Require
            # donor coverage on several sides rather than accepting one small
            # elevated cluster beside the contact. Half-surface junctions can
            # still contribute three or more of eight angular sectors.
            displacement = all_xy[support_indices] - footprint_center
            ring = np.linalg.norm(displacement, axis=1) >= radius * 0.50
            angle = np.arctan2(displacement[ring, 1], displacement[ring, 0])
            sectors = np.floor((angle + np.pi) * (4 / np.pi)).astype(int) % 8
            sector_counts = np.bincount(sectors, minlength=8)
            if int((sector_counts >= max(4, int(len(sectors) * 0.02))).sum()) < 3:
                continue
            gap = (contact_candidates @ normal - offset) / float(normal @ up)
            # The proposed surface must actually approach the object's bottom.
            # A distant floor below a cup's table cannot become its donor.
            contact_gap = max(spacing * 3, object_span * (0.15 if wider_search else 0.07),
                              radius * (0.14 if wider_search else 0.06))
            touches = np.abs(gap) <= contact_gap
            touches &= _inside_contact_polygon(candidate_xy, polygon, max(spacing * 2, radius * 0.04))
            if int(touches.sum()) < max(3, int(len(contact_candidates) * 0.025)):
                continue
            contact_xy = candidate_xy[touches]
            contact_polygon = cv2.convexHull(contact_xy.astype(np.float32)).reshape(-1, 2)
            if len(contact_polygon) < 3 or cv2.contourArea(contact_polygon) < area * 0.01:
                continue
            # A clean donor ring must be OUTSIDE the *entire removed object's*
            # bottom hull, not merely outside the much smaller cluster of
            # points that happened to touch the fitted plane. The latter was
            # silently copying damaged cells from inside the footprint.
            support_xy = all_xy[support_indices]
            outside = ~_inside_contact_polygon(support_xy, polygon, spacing * 0.5)
            ring_radius = spacing * (kernel_cells + 0.75)
            ring_donors = support_indices[
                outside & _inside_contact_polygon(support_xy, polygon, ring_radius)]
            # Sparse tessellations may need a slightly wider local ring to
            # supply enough independent cells of this same supporting surface.
            ring_limit = max(spacing * 8.0, radius * (0.45 if wider_search else 0.20))
            while len(ring_donors) < 12 and ring_radius < ring_limit:
                ring_radius = min(ring_radius * 1.5, ring_limit)
                ring_donors = support_indices[
                    outside & _inside_contact_polygon(support_xy, polygon, ring_radius)]
            if len(ring_donors) < 8:
                continue
            donor_floor = float(np.quantile(densities[ring_donors], 0.15))
            strong_donors = ring_donors[densities[ring_donors] >= donor_floor]
            if len(strong_donors) >= 8:
                ring_donors = strong_donors
            # A nearest-site distance within the thick fit band can be much
            # smaller than the spacing between sites along the surface.
            _, ring_distances = _nearest_local_samples(
                all_xy[ring_donors], all_xy[ring_donors], k=6
            )
            surface_spacing = float(np.clip(0.85 * np.median(ring_distances[:, -1]),
                                            spacing, 2.5 * spacing))
            heights = points[ring_donors] @ normal
            level = float(np.clip(np.median(heights), offset - tolerance, offset + tolerance))
            surfaces.append(dict(surface_label=surface_label, normal=normal,
                                 plane_offset=level, spacing=surface_spacing,
                                 clearance=0.75 * spacing,
                                 heights=heights,
                                 donor_indices=ring_donors,
                                 polygon=polygon))
            if len(surfaces) == 3:
                break
        if not surfaces:
            continue

        # The donor Voronoi partition supplies material ownership at a junction;
        # each side is projected to its own plane, including unequal heights.
        donor_indices = np.concatenate([s["donor_indices"] for s in surfaces])
        donor_xy = all_xy[donor_indices]
        grid_spacing = max(min(s["spacing"] for s in surfaces), np.sqrt(area / max(1, per_object_budget * 0.70)))
        halo_world = kernel_cells * grid_spacing
        lower = polygon.min(axis=0) - halo_world
        upper = polygon.max(axis=0) + halo_world
        gx = np.arange(lower[0], upper[0] + grid_spacing * 0.5, grid_spacing)
        gy = np.arange(lower[1], upper[1] + grid_spacing * 0.5, grid_spacing)
        # Extremely long thin contacts must not allocate an unbounded mesh.
        if len(gx) * len(gy) > per_object_budget * 12:
            continue
        xx, yy = np.meshgrid(gx, gy)
        xx[1::2] += 0.5 * grid_spacing
        grid_xy = np.column_stack((xx.ravel(), yy.ravel()))
        grid_xy = grid_xy[_inside_contact_polygon(grid_xy, polygon, halo_world)]
        if not len(grid_xy):
            continue
        nearest, distance = _nearest_local_samples(donor_xy, grid_xy)
        assigned_donors = donor_indices[nearest[:, 0]]
        within_reach = distance[:, 0] <= max(radius * 1.15, grid_spacing * 6)
        remaining = per_object_budget
        for surface in surfaces:
            normal, offset = surface["normal"], surface["plane_offset"]
            surface_mask = (within_reach & (labels[assigned_donors] == surface["surface_label"]) &
                            _inside_contact_polygon(grid_xy, surface["polygon"], halo_world))
            xy = grid_xy[surface_mask]
            surface_budget = min(remaining, max(1, int(np.ceil(
                per_object_budget * len(xy) / max(1, len(grid_xy))))))
            if not len(xy) or surface_budget < 1:
                continue
            base = xy @ basis.T
            positions = base + ((offset - base @ normal) / float(up @ normal))[:, None] * up
            if len(positions) > surface_budget:
                take = np.linspace(0, len(positions) - 1, surface_budget, dtype=int)
                positions = positions[take]
            # Distribute the sites through the observed shallow support layer.
            # Spread quantiles spatially so no row forms a dense raised sheet.
            ranks = (np.arange(len(positions)) * 0.61803398875 + 0.5) % 1
            layer = np.quantile(surface["heights"], 0.1 + 0.8 * ranks) - offset
            positions += layer[:, None] * normal
            vertices = surface["polygon"] @ basis.T
            contact_points = vertices + ((offset - vertices @ normal) / float(up @ normal))[:, None] * up
            tangent_basis = basis - np.outer(up, normal @ basis) / float(up @ normal)
            plans.append(dict(object_id=int(object_id), surface_label=surface["surface_label"],
                              contact_points=contact_points, normal=normal,
                              plane_offset=offset, spacing=grid_spacing,
                              clearance=surface["clearance"],
                              positions=positions, basis=tangent_basis,
                              outer_donor_points=points[surface["donor_indices"]],
                              outer_donor_indices=surface["donor_indices"]))
            remaining -= len(positions)
            if remaining <= 0:
                break
    return plans


def _removal_halo(model, target_mask):
    """Get the non-target Voronoi neighbours deleted by the raw remover."""
    import torch

    target = torch.where(target_mask)[0]
    offsets = model.point_adjacency_offsets.long()
    first = offsets[target]
    degree = offsets[target + 1] - first
    starts = degree.cumsum(0) - degree
    rows = torch.repeat_interleave(first - starts, degree)
    edge_indices = rows + torch.arange(len(rows), device=rows.device)
    # RadFoam exposes adjacency as uint32, which CUDA cannot index directly.
    neighbours = model.point_adjacency.long()[edge_indices]
    neighbours = neighbours[~target_mask[neighbours]]
    return torch.unique(neighbours)


def _apply_contact_repairs(
    model, plans: list[dict], original_attributes: dict, halo_ids, halo_points,
    attribute_neighbors: int = 6, attribute_blend: float = 0.45,
) -> tuple[int, int]:
    """Restore background cells and insert locally spaced sites in support gaps."""
    import torch
    import radfoam

    restored_count = len(halo_points)
    new_params = {name: original[halo_ids] for name, original in original_attributes.items()}
    new_params["primal_points"] = halo_points
    inserted_count = 0
    if plans:
        positions = np.concatenate([plan["positions"] for plan in plans])
        spacing = np.concatenate([np.full(len(plan["positions"]), plan["spacing"]) for plan in plans])
        clearance = np.concatenate([
            np.full(len(plan["positions"]), plan["clearance"]) for plan in plans
        ])
        quantum = max(float(spacing.min()) * 0.12, 1e-7)
        bins = np.rint(positions / quantum).astype(np.int64)
        _, unique = np.unique(bins, axis=0, return_index=True)
        unique.sort()
        points = model.primal_points
        candidates = torch.as_tensor(positions[unique], device=points.device, dtype=points.dtype)
        nearby = radfoam.nn(points, model.aabb_tree, candidates).long()
        distance = torch.linalg.vector_norm(points[nearby] - candidates, dim=-1).cpu().numpy()
        if restored_count:
            _, halo_distance = _nearest_local_samples(halo_points.cpu().numpy(), positions[unique])
            distance = np.minimum(distance, halo_distance[:, 0])
        keep = np.isfinite(distance) & (distance > clearance[unique])
        inserted_count = int(keep.sum())
        if inserted_count:
            new_params["primal_points"] = torch.cat((halo_points, candidates[keep]))
            accepted = np.zeros(len(positions), dtype=bool)
            accepted[unique[keep]] = True
            start = 0
            additions = {name: [] for name in original_attributes}
            for plan in plans:
                stop = start + len(plan["positions"])
                queries = plan["positions"][accepted[start:stop]]
                start = stop
                if not len(queries):
                    continue
                neighbours, distances = _nearest_local_samples(
                    plan["outer_donor_points"], queries, k=attribute_neighbors
                )
                donor_ids = plan["outer_donor_indices"][neighbours]
                indices = torch.as_tensor(donor_ids, device=points.device, dtype=torch.long)
                weights = 1.0 / np.square(distances + max(plan["spacing"] * 0.25, 1e-6))
                height_difference = ((plan["outer_donor_points"][neighbours] - queries[:, None])
                                     @ plan["normal"])
                weights /= 1.0 + np.square(height_difference / plan["clearance"])
                weights /= weights.sum(axis=1, keepdims=True)
                for name, chunks in additions.items():
                    original = original_attributes[name]
                    if name == "identity_encoding":
                        chunks.append(original[indices[:, 0]])
                        continue
                    values = original[indices]
                    shape = weights.shape + (1,) * (values.ndim - 2)
                    weight = torch.as_tensor(weights, device=values.device, dtype=values.dtype).reshape(shape)
                    if name == "density":
                        # Match optical density in the renderer's activated space.
                        optical = torch.nn.functional.softplus(values, beta=10)
                        mixed = torch.lerp(optical[:, 0], (optical * weight).sum(dim=1), attribute_blend)
                        mixed = mixed.clamp_min(torch.finfo(mixed.dtype).tiny)
                        chunks.append(mixed + torch.log(-torch.expm1(-10 * mixed)) / 10)
                    else:
                        chunks.append(torch.lerp(values[:, 0], (values * weight).sum(dim=1), attribute_blend))
            for name, chunks in additions.items():
                new_params[name] = torch.cat((new_params[name], *chunks))
    if restored_count or inserted_count:
        model.densification_postfix(new_params)
        model.update_triangulation(rebuild=True)
    return restored_count, inserted_count


def _load_project_parameters(config: Path):
    """Parse the existing config using the same parameter groups as the renderer."""
    import configargparse
    from configs import ModelParams, PipelineParams, OptimizationParams, DatasetParams, ClassifierParams

    parser = configargparse.ArgParser()
    parser.add_argument("-c", "--config", is_config_file=True)
    model = ModelParams(parser)
    pipeline = PipelineParams(parser)
    optimizer = OptimizationParams(parser)
    dataset = DatasetParams(parser)
    classifier = ClassifierParams(parser)
    parsed = parser.parse_args(["-c", str(config)])
    return (model.extract(parsed), pipeline.extract(parsed), optimizer.extract(parsed),
            dataset.extract(parsed), classifier.extract(parsed))


def _visible_contact_mask(
    region, contact_points, scene_up, camera, rays, rendered_depth,
    plane_normal=None, plane_offset=None, spacing=None,
    original_depth=None, original_target=None,
):
    """Gate the contact by its fitted plane and foreground occlusion depth.

    A distant wall seen through a missing support is allowed; a nearer object
    is protected. Grazing/back-facing views and invalid depths are skipped.
    """
    import torch
    up = np.asarray(scene_up if plane_normal is None else plane_normal,
                    dtype=np.float64).reshape(3).copy()
    up /= np.linalg.norm(up)
    plane_height = (float(np.quantile(contact_points @ up, 0.05))
                    if plane_offset is None else float(plane_offset))
    position = camera["position"]
    if hasattr(position, "detach"):
        position = position.detach().cpu().numpy()
    if float(np.asarray(position) @ up) <= plane_height:
        return np.zeros(region.shape, dtype=bool)
    span = np.quantile(contact_points, .95, axis=0) - np.quantile(contact_points, .05, axis=0)
    tolerance = (max(1e-4, float(spacing) * 2.0) if spacing is not None
                 else max(0.01, float(np.linalg.norm(span)) * 0.08))
    up_tensor = torch.as_tensor(up, device=rays.device, dtype=rays.dtype)
    denominator = rays[:, 3:] @ up_tensor
    numerator = plane_height - (rays[:, :3] @ up_tensor)
    safe_denominator = torch.where(denominator.abs() > 1e-4, denominator, torch.ones_like(denominator))
    plane_depth = numerator / safe_denominator
    depth = rendered_depth.reshape(-1)
    # A post-removal hit can be a defective cell rather than an occluder. Use
    # original depth when available, and allow original target pixels, while
    # keeping genuine nearer foreground objects out of the repair. Invalid
    # original depth falls back to the post-removal visibility test.
    def clear_of_foreground(hit_depth):
        return (plane_depth - hit_depth) * (-denominator) <= tolerance

    no_visible_hit = (~torch.isfinite(depth)) | (depth <= 0)
    clear = no_visible_hit | clear_of_foreground(depth)
    if original_depth is not None:
        before = original_depth.reshape(-1)
        before_valid = torch.isfinite(before) & (before > 0)
        clear = torch.where(before_valid, clear_of_foreground(before), clear)
        if original_target is not None:
            target = torch.as_tensor(original_target, device=rays.device, dtype=torch.bool).reshape(-1)
            clear |= target
    visible = ((denominator < -0.04) & torch.isfinite(plane_depth) &
               (plane_depth > 0) & clear)
    return (region > 0) & visible.reshape(region.shape).cpu().numpy()


_RENDER_STATE_NAMES = (
    "primal_points", "density", "att_dc", "att_sh", "identity_encoding",
    "aabb_tree", "point_adjacency", "point_adjacency_offsets",
)


def _capture_render_state(model, copy_topology=False):
    """Keep two in-memory render states without retriangulating every frame."""
    state = {name: getattr(model, name) for name in _RENDER_STATE_NAMES}
    if copy_topology:
        for name in ("aabb_tree", "point_adjacency", "point_adjacency_offsets"):
            state[name] = state[name].clone()
    return state


def _restore_render_state(model, state):
    for name, value in state.items():
        setattr(model, name, value)


def _render_arrays(model, classifier, classifier_args, rays, start, h, w):
    """Render RGB, categorical labels and depth from the currently bound state."""
    import torch
    from radfoam_model.utils import visualize_obj
    quantiles = torch.full((len(rays), 1), 0.5, device=rays.device)
    output, seg_features, depth, *_ = model(rays, start, depth_quantiles=quantiles)
    if depth is None:
        raise RuntimeError("The renderer did not return contact visibility depth.")
    rgb = (output[..., :3] + (1 - output[..., 3:4])).reshape(h, w, 3).clamp(0, 1)
    rgb = (rgb.cpu().numpy() * 255).astype(np.uint8)
    frame_features = seg_features[..., -classifier_args.input_dim:]
    prediction = torch.cat([
        classifier(frame_features[i:i + 65536]).argmax(dim=-1)
        for i in range(0, len(frame_features), 65536)
    ])
    segmentation = visualize_obj(
        prediction.reshape(h, w).cpu().numpy(), classifier_args.num_classes
    ).astype(np.uint8)
    return (cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            cv2.cvtColor(segmentation, cv2.COLOR_RGB2BGR), depth)


def _run_pipeline(args: argparse.Namespace, config: Path) -> tuple[Path, Path, Path]:
    """Render removal and repair in memory; write videos only to the output folder."""
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run this script in the GPU environment used for the RadFoam project.")
    try:
        import radfoam
        from data_loader import DataHandler
        from utils import load_checkpoint
        from render_video import build_cameras, compute_object_center, _cam_to_rays
    except ImportError as exc:
        raise RuntimeError("The RadFoam renderer is not installed in this Python environment. Use the project's working GPU environment.") from exc

    model_args, pipeline_args, optimizer_args, dataset_args, classifier_args = _load_project_parameters(config)
    if args.data_path is not None:
        dataset_args.data_path = str(args.data_path.expanduser().resolve())
    data_path = Path(dataset_args.data_path).expanduser()
    if not data_path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {data_path}. Use --data_path to select the dataset without editing the config.")
    checkpoint_dir = config.parent / "checkpoints"
    iteration = pipeline_args.chpt_iter
    suffix = "" if iteration in ("full", "final") else f"_{iteration}"
    for filename in (f"model{suffix}.pt", f"classifier{suffix}.pt"):
        if not (checkpoint_dir / filename).is_file():
            raise FileNotFoundError(f"Required trained checkpoint is missing: {checkpoint_dir / filename}")
    if any(object_id < 0 or object_id >= classifier_args.num_classes for object_id in args.object_id):
        raise ValueError(f"Object IDs must be between 0 and {classifier_args.num_classes - 1}.")
    if any(object_id >= 256 for object_id in args.object_id):
        raise ValueError("The project's segmentation palette supports object IDs below 256.")

    device = torch.device("cuda")
    model, classifier = load_checkpoint(model_args, classifier_args, optimizer_args,
                                        pipeline_args, device, str(checkpoint_dir),
                                        pipeline_args.chpt_iter, eval=True)
    handler = DataHandler(dataset_args, rays_per_batch=0, device=device)
    handler.reload(split="train", downsample=min(dataset_args.downsample))
    scene_up = handler.viewer_up.detach().cpu().numpy().astype(np.float64)
    if not np.isfinite(scene_up).all() or np.linalg.norm(scene_up) < 1e-8:
        raise ValueError("Cannot estimate contact surfaces: the scene up direction is invalid.")
    scene_up /= np.linalg.norm(scene_up)

    with torch.no_grad():
        points, features, _, _ = model.get_trace_data()
        point_features = features[..., -classifier_args.input_dim:]
        predictions = torch.cat([classifier(point_features[i:i + 65536]).argmax(dim=-1)
                                 for i in range(0, len(point_features), 65536)])
        target_mask = torch.zeros_like(predictions, dtype=torch.bool)
        for object_id in args.object_id:
            selected = predictions == object_id
            if not selected.any():
                raise ValueError(f"Object ID {object_id} has no classified points in this checkpoint.")
            target_mask |= selected
        plan_inputs = (
            points.detach().cpu().numpy(), predictions.cpu().numpy(),
            model.get_primal_density().detach().cpu().numpy().reshape(-1),
            args.object_id, scene_up, args.max_new_cells, args.kernel_cells,
        )
        plans = _plan_contact_repairs(*plan_inputs)
        standard_ids = {plan["object_id"] for plan in plans}
        halo_ids = _removal_halo(model, target_mask)
        surface_hints = {}
        for object_id in args.object_id:
            if object_id in standard_ids:
                continue
            halo = (halo_ids if len(args.object_id) == 1
                    else _removal_halo(model, predictions == object_id))
            halo = halo[~target_mask[halo]]
            counts = torch.bincount(predictions[halo], minlength=classifier_args.num_classes)
            count, label = counts.max(dim=0)
            if int(label) != 0 and int(count) >= max(24, 0.65 * len(halo)):
                surface_hints[object_id] = int(label)
        if surface_hints:
            plans.extend(_plan_contact_repairs(*plan_inputs, surface_hints=surface_hints))
        del plan_inputs
        planned_ids = {plan["object_id"] for plan in plans}
        # Retain the original render state long enough to distinguish a real
        # foreground occluder and locate residue for objects with no plane.
        original_state = _capture_render_state(model, copy_topology=True)
        halo_points = model.primal_points[halo_ids].detach()
        # Removal replaces model Parameters while retaining original attributes
        # for restoration and for interpolating the newly inserted sites.
        original_attributes = {
            name: getattr(model, name).detach()
            for name in ("density", "att_dc", "att_sh", "identity_encoding")
        }
        del points, features, point_features, predictions
        # This calls exactly the project's existing remove operation, including
        # its neighbour handling, but leaves the checkpoint unchanged on disk.
        print(f"[REMOVE] Removing {int(target_mask.sum().item())} classified points in memory")
        model.remove_points(target_mask, density_thresh=0.01)
        del target_mask
        video_classes = pipeline_args.video_target_class
        if video_classes != [-1]:
            _, features, _, _ = model.get_trace_data()
            point_features = features[..., -classifier_args.input_dim:]
            labels = torch.cat([classifier(point_features[i:i + 65536]).argmax(dim=-1)
                                for i in range(0, len(point_features), 65536)])
            scene_target = compute_object_center(model, labels, video_classes)
            del features, point_features, labels
        else:
            scene_target = model.primal_points.mean(dim=0).detach()
        cameras = build_cameras(args.trajectory_type, model, scene_target, handler, args)
        width, height = handler.img_wh
        points, _, _, _ = model.get_trace_data()
        positions = torch.stack([cam["position"] for cam in cameras]).to(device)
        raw_starts = radfoam.nn(points, model.aabb_tree, positions)
        del points
        original_starts = radfoam.nn(original_state["primal_points"], original_state["aabb_tree"], positions)
        removed_state = _capture_render_state(model, copy_topology=True)
        restored_cells, added_cells = _apply_contact_repairs(
            model, plans, original_attributes, halo_ids, halo_points,
            attribute_neighbors=args.attribute_neighbors,
            attribute_blend=args.attribute_blend,
        )
        del original_attributes, halo_ids, halo_points
        repaired_state = _capture_render_state(model)
        repaired_starts = radfoam.nn(model.primal_points, model.aabb_tree, positions)
        del positions
        print(f"[SUPPORT] {len(plans)} fitted contact surfaces; "
              f"{restored_cells} background sites restored, {added_cells} support sites added")
        print(f"[MEND] Closed footprint; {args.blend_iterations} screened-Poisson "
              f"appearance passes; {args.attribute_neighbors} same-material 3-D donors")
        surface_ids = sorted({int(plan["surface_label"]) for plan in plans})
        if planned_ids != set(args.object_id):
            missing_ids = [object_id for object_id in args.object_id if object_id not in planned_ids]
            print(f"[SUPPORT] Image-space repair will check objects without a fitted plane: {missing_ids}")

        output_dir = config.parent / "GenAI_pruning_video"
        output_dir.mkdir(parents=True, exist_ok=True)
        tag = "_".join(str(i) for i in args.object_id)
        removed_path = output_dir / f"{tag}_rgb_removed.mp4"
        rgb_path = output_dir / f"{tag}_rgb_GenAI.mp4"
        seg_path = output_dir / f"{tag}_segment_GenAI.mp4"
        writers = []
        repaired_frames = 0
        method = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}[args.inpaint_method]
        try:
            for path in (removed_path, rgb_path, seg_path):
                writers.append(_FFmpegVideoWriter(path, width, height, args.fps))
            for index, camera in enumerate(cameras):
                rays, h, w = _cam_to_rays(camera, device)
                _restore_render_state(model, original_state)
                original_rgb, original_segmentation, original_depth = _render_arrays(
                    model, classifier, classifier_args, rays, original_starts[index], h, w)
                original_target = _post_removal_target_mask(original_segmentation, args.object_id)
                visible_targets = {
                    object_id: (original_target if len(args.object_id) == 1 else
                                _post_removal_target_mask(original_segmentation, [object_id]))
                    for object_id in planned_ids
                }
                _restore_render_state(model, removed_state)
                raw_rgb, raw_segmentation, depth = _render_arrays(
                    model, classifier, classifier_args, rays, raw_starts[index], h, w)
                if restored_cells or added_cells:
                    _restore_render_state(model, repaired_state)
                    geometry_rgb, geometry_seg, geometry_depth = _render_arrays(
                        model, classifier, classifier_args, rays, repaired_starts[index], h, w)
                    # Preserve already-clean observations where the removal
                    # did not change the original colour or material.
                    intact = (~original_target &
                              np.all(raw_segmentation == original_segmentation, axis=2) &
                              (np.max(cv2.absdiff(raw_rgb, original_rgb), axis=2) <= 6))
                    geometry_rgb[intact] = raw_rgb[intact]
                    geometry_seg[intact] = raw_segmentation[intact]
                else:
                    geometry_rgb, geometry_seg = raw_rgb.copy(), raw_segmentation.copy()
                    geometry_depth = depth
                regions = np.zeros((h, w), dtype=bool)
                visible_fringe = np.zeros_like(regions)
                projected_count = 0
                frame_ring_width = 6
                changed_background = None
                for plan in plans:
                    contact = plan["contact_points"]
                    cell_pixels = _projected_cell_spacing(plan, camera, h, w)
                    halo_pixels = int(np.ceil(args.kernel_cells * cell_pixels)) + args.mask_pad
                    frame_ring_width = max(frame_ring_width, int(np.ceil(3 * cell_pixels)) + 4)
                    region = _project_contact_region(contact, camera, h, w, halo_pixels=0)
                    if region.any():
                        # Deletion affects a neighbourhood of the object's
                        # support cells. Scale the halo to both projected site
                        # spacing and footprint size, so it adapts to distance
                        # and image resolution. Visibility is applied after it.
                        adaptive_halo = int(np.ceil(np.sqrt(np.count_nonzero(region)) * 0.10))
                        region = _dilate(region > 0, max(halo_pixels, adaptive_halo))
                        # The projected halo can reach pixels higher in the
                        # image that were occupied by the removed object.
                        vicinity = _dilate(region, max(1, adaptive_halo * 2))
                        target_near_contact = vicinity & visible_targets[plan["object_id"]]
                        region |= target_near_contact
                        projected_count += int(np.count_nonzero(region))
                        fringe_radius = int(np.clip(np.sqrt(np.count_nonzero(region)) * 0.36, 5, 72))
                        visible = _visible_contact_mask(
                            _dilate(region, fringe_radius), contact, scene_up, camera, rays, depth,
                            plane_normal=plan["normal"], plane_offset=plan["plane_offset"],
                            spacing=plan["spacing"], original_depth=original_depth,
                            original_target=original_target)
                        if not target_near_contact.any():
                            # A projected contact can be visible while the
                            # removed object was hidden or subpixel. Require
                            # evidence of a change before repainting it.
                            if changed_background is None:
                                changed_background = _dilate(
                                    np.max(cv2.absdiff(geometry_rgb, original_rgb), axis=2) > 12, 3
                                )
                            visible &= changed_background
                        regions |= region & visible
                        visible_fringe |= visible
                if regions.any():
                    protected, uncertain = _reference_contact_materials(
                        geometry_rgb, geometry_seg, original_rgb, original_segmentation,
                        original_target, visible_fringe, surface_ids
                    )
                    regions &= ~protected
                    visible_fringe &= ~protected
                    candidate, _, _ = _post_removal_mask(
                        geometry_rgb, geometry_seg, args.object_id, args.mask_pad,
                        args.max_footprint_fraction, contact_region=regions,
                        surface_ids=surface_ids, ring_width=frame_ring_width,
                        original_target=original_target)
                    candidate = _extend_discoloured_edges(
                        geometry_rgb, geometry_seg, candidate, visible_fringe,
                        surface_ids, args.max_footprint_fraction, uncertain=uncertain
                    )
                else:
                    candidate = np.zeros((h, w), np.uint8)
                filled_rgb, filled_seg, completed_pixels = _complete_footprints_from_surroundings(
                    geometry_rgb, geometry_seg, candidate, args.object_id,
                    args.inpaint_radius, method, surface_ids=surface_ids,
                    blend_iterations=args.blend_iterations,
                    geometry_weight=args.geometry_weight)
                fallback_pixels = 0
                accepted = candidate > 0
                if np.any(original_target & ~accepted):
                    before = original_depth.reshape(-1)
                    after = geometry_depth.reshape(-1)
                    same_depth = (torch.isfinite(before) & torch.isfinite(after) &
                                  (before > 0) & (after > 0) &
                                  ((after - before).abs() <= before * 0.006))
                    fallback = _image_fallback_mask(
                        filled_rgb, filled_seg, original_rgb, original_target,
                        args.object_id, accepted, args.mask_pad,
                        args.max_footprint_fraction, same_depth.reshape(h, w).cpu().numpy(),
                    )
                    if fallback.any():
                        filled_rgb, filled_seg, fallback_pixels = _complete_footprints_from_surroundings(
                            filled_rgb, filled_seg, fallback, args.object_id,
                            args.inpaint_radius, method, blend_iterations=args.blend_iterations,
                            geometry_weight=args.geometry_weight, donor_exclusion=original_target,
                        )
                completed = int(np.count_nonzero(np.any(filled_rgb != raw_rgb, axis=2)))
                if completed:
                    repaired_frames += 1
                writers[0].write_bgr(raw_rgb)
                writers[1].write_bgr(filled_rgb)
                writers[2].write_bgr(filled_seg)
                print(f"[FRAME] {index + 1}/{len(cameras)}: "
                      f"projected={projected_count}, visible={int(np.count_nonzero(regions))}, "
                      f"support mask={int(np.count_nonzero(candidate))}, "
                      f"completed={completed_pixels}, fallback={fallback_pixels}, "
                      f"changed={completed} RGB pixels")
        finally:
            _restore_render_state(model, repaired_state)
            errors = []
            for writer in writers:
                try:
                    writer.close()
                except Exception as exc:
                    errors.append(exc)
            if errors:
                raise errors[0]
        print(f"[INFO] Repaired {repaired_frames}/{len(cameras)} frames; other frames were unchanged.")
        if not repaired_frames:
            print("[WARN] No frames were repaired. Check projected, visible and support-mask counts above.")
        print(f"[DONE] Removal: {removed_path}\n[DONE] RGB: {rgb_path}\n[DONE] Segmentation: {seg_path}")
        return removed_path, rgb_path, seg_path


def main() -> None:
    args = _parse_args()
    if args.fps <= 0 or args.n_frames <= 0:
        raise ValueError("--fps and --n_frames must be greater than zero.")
    if args.mask_pad < 0 or not 0 < args.max_footprint_fraction < 1 or args.inpaint_radius <= 0 or args.max_new_cells <= 0:
        raise ValueError("Check --mask_pad, --max_footprint_fraction, --inpaint_radius and --max_new_cells.")
    if (args.blend_iterations < 0 or not 0 <= args.geometry_weight <= 1
            or not 1 <= args.attribute_neighbors <= 16 or not 0 <= args.attribute_blend <= 1):
        raise ValueError("Use nonnegative blend iterations, 0..1 geometry weight/blend, and 1..16 donor neighbours.")
    if not 0 < args.fov < np.pi or args.radius <= 0 or args.n_rots <= 0:
        raise ValueError("--fov must be in (0, pi); --radius and --n_rots must be positive.")
    if len(set(args.object_id)) != len(args.object_id):
        raise ValueError("Object IDs must be unique.")
    config = args.config.expanduser().resolve()
    if not config.is_file():
        raise FileNotFoundError(f"Config file not found: {config}")
    _run_pipeline(args, config)


if __name__ == "__main__":
    main()
