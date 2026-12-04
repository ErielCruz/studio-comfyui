"""4K background replacement with an explicitly protected subject interior."""
import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from scipy import sparse
from scipy.sparse.linalg import spsolve

import comfy.utils
from comfy_api.latest import ComfyExtension, io


def closed_form_alpha(image, raw, core, band_width=16):
    """Solve the RGB matting Laplacian only in the uncertain boundary band."""
    h, w = raw.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_width + 1, 2 * band_width + 1))
    support = cv2.dilate((raw > 0.005).astype(np.uint8), k).astype(bool)
    unknown = support & ~core
    unknown[[0, -1], :] = False
    unknown[:, [0, -1]] = False
    fixed = core.astype(np.float64)
    fixed[[0, -1], :] = raw[[0, -1], :]
    fixed[:, [0, -1]] = raw[:, [0, -1]]
    count = int(unknown.sum())
    if not count:
        return fixed.astype(np.float32)
    index = np.full(h * w, -1, np.int32)
    index[unknown.ravel()] = np.arange(count, dtype=np.int32)
    around = cv2.dilate(unknown.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    around[[0, -1], :] = False
    around[:, [0, -1]] = False
    centers = np.flatnonzero(around)
    offsets = np.array([-w - 1, -w, -w + 1, -1, 0, 1, w - 1, w, w + 1])
    rgb = image[..., :3].reshape(-1, 3)
    fixed = fixed.ravel()
    rows, cols, values = [], [], []
    prior = 1e-5
    rhs = prior * raw[unknown].astype(np.float64)
    for start in range(0, len(centers), 4096):
        ids = centers[start:start + 4096, None] + offsets[None, :]
        colors = rgb[ids].astype(np.float64)
        colors -= colors.mean(axis=1, keepdims=True)
        cov = np.einsum('bni,bnj->bij', colors, colors) / 9
        cov += np.eye(3)[None] * (1e-7 / 9)
        inverse = np.linalg.inv(cov)
        corr = np.einsum('bni,bij,bmj->bnm', colors, inverse, colors, optimize=True)
        lap = np.eye(9)[None] - (1 + corr) / 9
        uid = index[ids]
        valid_rows = uid >= 0
        contribution = -np.einsum('bij,bj->bi', lap, fixed[ids])
        np.add.at(rhs, uid[valid_rows], contribution[valid_rows])
        valid = valid_rows[:, :, None] & valid_rows[:, None, :]
        rows.append(np.broadcast_to(uid[:, :, None], lap.shape)[valid])
        cols.append(np.broadcast_to(uid[:, None, :], lap.shape)[valid])
        values.append(lap[valid])
    matrix = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(count, count)).tocsr()
    del rows, cols, values
    matrix += sparse.eye(count, format='csr') * prior
    solved = spsolve(matrix, rhs)
    if not np.isfinite(solved).all():
        raise ValueError('Alpha matting solve returned non-finite values; inspect the trimap.')
    result = fixed.reshape(h, w).astype(np.float32)
    result[unknown] = np.clip(solved, 0, 1).astype(np.float32)
    result[core] = 1
    result[result < 0.001] = 0
    return result


def refine_matte(image, raw, radius, core_threshold, refinement="fast", detail_width=4, edge_softness=0.0):
    h, w = image.shape[:2]
    raw = cv2.resize(raw.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR).clip(0, 1)
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    core = cv2.erode((raw >= core_threshold).astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    if refinement == "detailed":
        # A refined semantic seed keeps old floor shadows out of the unknown region.
        seed, _ = refine_matte(image, raw, radius, core_threshold, "fast", detail_width, 0.0)
        alpha = closed_form_alpha(image, seed, core, detail_width)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * detail_width + 1, 2 * detail_width + 1))
        support = cv2.dilate((seed > 0.005).astype(np.uint8), k).astype(bool)
    else:
        support = cv2.dilate((raw > 0.01).astype(np.uint8), k).astype(bool)
        guide = cv2.cvtColor(image[..., :3].astype(np.float32), cv2.COLOR_RGB2GRAY)
        size = (2 * radius + 1, 2 * radius + 1)
        def mean(x):
            return cv2.boxFilter(x, -1, size, borderType=cv2.BORDER_REFLECT)
        mi, mp = mean(guide), mean(raw)
        var = np.maximum(mean(guide * guide) - mi * mi, 0)
        a = (mean(guide * raw) - mi * mp) / (var + 0.0001)
        b = mp - a * mi
        alpha = (mean(a) * guide + mean(b)).clip(0, 1)
    if edge_softness > 0:
        alpha = cv2.GaussianBlur(alpha, (0, 0), edge_softness)
    alpha[~support] = 0
    cutoff = 0.01 if refinement == "fast" and edge_softness == 0 else 0.001
    alpha[alpha < cutoff] = 0
    alpha[core] = 1
    return alpha.astype(np.float32), core


def composite(original, plate, alpha, core, edge_cleanup):
    h, w = original.shape[:2]
    if plate.shape[:2] != (h, w):
        plate = cv2.resize(plate, (w, h), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
    src = original[..., :3].astype(np.float32)
    bg = plate[..., :3].astype(np.float32)
    a = alpha[..., None].clip(0, 1)
    edge = (alpha > 0) & (alpha < 1) & ~core
    fg = src.copy()
    if edge_cleanup > 0 and edge.any() and (alpha == 0).any() and core.any():
        # Sample only known background and foreground; never average skin into the background estimate.
        indices = distance_transform_edt(alpha > 0, return_distances=False, return_indices=True)
        old_bg = src[indices[0][edge], indices[1][edge]]
        del indices
        indices = distance_transform_edt(~core, return_distances=False, return_indices=True)
        inner_fg = src[indices[0][edge], indices[1][edge]]
        del indices
        ae = a[edge]
        unmixed = ((src[edge] - (1 - ae) * old_bg) / np.maximum(ae, 0.1)).clip(0, 1)
        # Tiny alpha values amplify segmentation error; use the nearest known foreground there.
        weight = ((ae - 0.1) / 0.2).clip(0, 1)
        clean = weight * unmixed + (1 - weight) * inner_fg
        fg[edge] = src[edge] * (1 - edge_cleanup) + clean * edge_cleanup
    out = fg * a + bg * (1 - a)
    # Direct copy after every blend: no colour conversion, VAE, resize, or arithmetic on protected pixels.
    out[core | (alpha >= 1)] = src[core | (alpha >= 1)]
    return out.clip(0, 1).astype(np.float32), bg


def clean_plate(plate, alpha, margin, foot_margin):
    h, w = alpha.shape
    if plate.shape[:2] != (h, w):
        plate = cv2.resize(plate[..., :3], (w, h), interpolation=cv2.INTER_LANCZOS4).clip(0, 1)
    scale = min(1.0, 1536 / max(h, w))
    sh, sw = max(1, round(h * scale)), max(1, round(w * scale))
    small = cv2.resize(plate, (sw, sh), interpolation=cv2.INTER_AREA)
    mask = cv2.resize((alpha > 0.01).astype(np.uint8), (sw, sh), interpolation=cv2.INTER_NEAREST)
    rows = np.where(mask > 0)[0]
    if not len(rows):
        return plate
    ground = rows.max()
    ramp = max(8, 0.08 * sh)
    t = np.clip((np.arange(sh) - (ground - ramp)) / ramp, 0, 1)
    t = t * t * (3 - 2 * t)
    radius = scale * (margin * (1 - t) + foot_margin * t)
    distance = distance_transform_edt(mask == 0)
    expanded = (distance <= radius[:, None]).astype(np.uint8)
    # Reconstruct the hidden subject region and its exterior collar. A narrower
    # collar near the feet retains the generated floor shadows outside it.
    fixed = cv2.inpaint((small * 255).clip(0, 255).astype(np.uint8), expanded, 5, cv2.INPAINT_NS).astype(np.float32) / 255
    fixed = cv2.resize(fixed, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)
    blend = cv2.GaussianBlur(expanded.astype(np.float32), (0, 0), 1.5)
    blend = cv2.resize(blend, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    return (fixed * blend + plate * (1 - blend)).clip(0, 1).astype(np.float32)


class Preserve4KReference(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="Preserve4KReference", display_name="4K Original Reference", category="Studio / Preserve Subject",
            description="Resize once to at most 3840 pixels on the long edge. This becomes the exact source for the final subject.",
            inputs=[io.Image.Input("image"), io.Int.Input("long_edge", default=3840, min=512, max=8192, step=16)],
            outputs=[io.Image.Output("reference")])

    @classmethod
    def execute(cls, image, long_edge):
        h, w = image.shape[1:3]
        scale = min(1.0, long_edge / max(h, w))
        if scale == 1:
            return io.NodeOutput(image[..., :3])
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        out = comfy.utils.common_upscale(image[..., :3].movedim(-1, 1), nw, nh, "lanczos", "disabled")
        return io.NodeOutput(out.movedim(1, -1).clamp(0, 1))


class Preserve4KMatte(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="Preserve4KMatte", display_name="Refine Edge + Lock Subject Core", category="Studio / Preserve Subject",
            description="Refine the narrow boundary using the photograph. The white core is copied exactly in the final composite. Detailed mode solves fractional transparency from full-resolution RGB for fine hair. Inspect and correct the matte for each photo.",
            inputs=[io.Image.Input("reference"), io.Mask.Input("raw_mask"),
                    io.Int.Input("edge_radius", default=3, min=1, max=12, step=1,
                                 tooltip="Core/filter margin, not a blur control. Keep 3 normally; use Edge Softness to soften the final boundary."),
                    io.Float.Input("core_threshold", default=0.98, min=0.8, max=1.0, step=0.005),
                    io.Combo.Input("refinement", options=["fast", "detailed"], default="fast", optional=True,
                                   tooltip="Detailed matting retains fine strands and fractional edge transparency; it takes extra CPU time."),
                    io.Int.Input("detail_width", default=4, min=4, max=32, step=1, optional=True,
                                 tooltip="Uncertain border around the semantic cutout. Wider values can admit old floor shadows; 4 is the conservative default."),
                    io.Float.Input("edge_softness", default=0.5, min=0, max=2, step=0.05, optional=True,
                                   tooltip="Subpixel alpha antialiasing only. Protected original pixels remain exact.")],
            outputs=[io.Mask.Output("alpha"), io.Mask.Output("protected_core")])

    @classmethod
    def execute(cls, reference, raw_mask, edge_radius, core_threshold, refinement="fast", detail_width=4, edge_softness=0.0):
        photos = reference.detach().float().cpu().numpy()
        masks = raw_mask.detach().float().cpu().numpy()
        if masks.ndim == 2:
            masks = masks[None]
        alphas, cores = [], []
        for i, photo in enumerate(photos):
            alpha, core = refine_matte(photo, masks[min(i, len(masks) - 1)], edge_radius, core_threshold, refinement, detail_width, edge_softness)
            alphas.append(alpha); cores.append(core.astype(np.float32))
        return io.NodeOutput(torch.from_numpy(np.stack(alphas)), torch.from_numpy(np.stack(cores)))


class Preserve4KComposite(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="Preserve4KComposite", display_name="Paste Original — Exact Core Pixels", category="Studio / Preserve Subject",
            description="Resize only the generated plate to the reference canvas. Remove old-background colour only in translucent edges, then directly copy the protected original pixels. Save PNG; put no image processing after this node.",
            inputs=[io.Image.Input("reference"), io.Image.Input("plate"), io.Mask.Input("alpha"), io.Mask.Input("protected_core"),
                    io.Float.Input("edge_cleanup", default=1.0, min=0, max=1, step=0.05)],
            outputs=[io.Image.Output("composite"), io.Image.Output("aligned_plate")])

    @classmethod
    def execute(cls, reference, plate, alpha, protected_core, edge_cleanup):
        photos = reference.detach().float().cpu().numpy()
        plates = plate.detach().float().cpu().numpy()
        masks = alpha.detach().float().cpu().numpy()
        cores = protected_core.detach().float().cpu().numpy()
        if masks.ndim == 2: masks = masks[None]
        if cores.ndim == 2: cores = cores[None]
        outputs, aligned = [], []
        for i, photo in enumerate(photos):
            m, c = masks[min(i, len(masks) - 1)], cores[min(i, len(cores) - 1)] > 0.5
            if m.shape != photo.shape[:2] or c.shape != photo.shape[:2]:
                raise ValueError("Alpha and protected core must have the exact reference dimensions. Connect both outputs from Refine Edge + Lock Subject Core.")
            out, bg = composite(photo, plates[min(i, len(plates) - 1)], m, c, edge_cleanup)
            outputs.append(out); aligned.append(bg)
        return io.NodeOutput(torch.from_numpy(np.stack(outputs)), torch.from_numpy(np.stack(aligned)))


class Preserve4KCleanPlate(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="Preserve4KCleanPlate", display_name="Clean Plate Around Original Silhouette", category="Studio / Preserve Subject",
            description="For smooth studio backdrops: reconstruct the hidden subject area and an exterior collar so AI hair or fingers cannot protrude around the original cutout. A smaller foot margin retains nearby generated shadows. The final original subject covers the reconstructed interior.",
            inputs=[io.Image.Input("plate"), io.Mask.Input("alpha"),
                    io.Int.Input("margin", default=192, min=8, max=256, step=4),
                    io.Int.Input("foot_margin", default=20, min=4, max=128, step=2)],
            outputs=[io.Image.Output("clean_plate")])

    @classmethod
    def execute(cls, plate, alpha, margin, foot_margin):
        plates = plate.detach().float().cpu().numpy()
        masks = alpha.detach().float().cpu().numpy()
        if masks.ndim == 2:
            masks = masks[None]
        out = [clean_plate(p[..., :3], masks[min(i, len(masks) - 1)], margin, foot_margin) for i, p in enumerate(plates)]
        return io.NodeOutput(torch.from_numpy(np.stack(out)))


class Preserve4KExtension(ComfyExtension):
    async def get_node_list(self):
        return [Preserve4KReference, Preserve4KMatte, Preserve4KComposite, Preserve4KCleanPlate]


async def comfy_entrypoint():
    return Preserve4KExtension()
