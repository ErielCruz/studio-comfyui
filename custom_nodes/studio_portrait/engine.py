"""Local face analysis and conservative learned portrait corrections."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import FaceLandmarker, FaceLandmarkerOptions, ImageSegmenter, ImageSegmenterOptions
from mediapipe.tasks.python.vision.face_landmarker import FaceLandmarksConnections as Connections

from .vendor.unet_deploy import UNet
from .vendor.detection_model.detection_unet_in import DetectionUNet
from .vendor.inpainting_model.inpainting_unet import RetouchingNet


class RetouchModels(torch.nn.Module):
    def __init__(self, blend_path, heal_path):
        super().__init__()
        self.blend = UNet(3, 3, init_weights=False)
        self.detect = DetectionUNet(3, 1, init_weights=False)
        self.heal = RetouchingNet(in_channels=4, out_channels=3, init_weights=False)
        self.blend.load_state_dict(torch.load(blend_path, map_location='cpu', weights_only=True)['generator'])
        weights = torch.load(heal_path, map_location='cpu', weights_only=True)
        self.detect.load_state_dict(weights['detection_net'])
        self.heal.load_state_dict(weights['inpainting_net'])
        self.eval()


def _indices(connections):
    return sorted({i for c in connections for i in (c.start, c.end)})


def _overlap(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    return inter / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter)


def analyse(reference, landmarker_path, skin_path, quality):
    h, w = reference.shape[:2]
    rgb = np.rint(reference * 255).clip(0, 255).astype(np.uint8)
    faces = []
    options = FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(landmarker_path), delegate=BaseOptions.Delegate.CPU), num_faces=16,
                                    min_face_detection_confidence=0.4, min_face_presence_confidence=0.5)
    with FaceLandmarker.create_from_options(options) as detector:
        views = [(0, 0, w, h)]
        if quality:
            views += [(max(0, x*w//2-w//10), max(0, y*h//2-h//10), min(w, (x+1)*w//2+w//10), min(h, (y+1)*h//2+h//10)) for y in range(2) for x in range(2)]
        k = 0
        while k < len(views):
            x0, y0, x1, y1 = views[k]; k += 1
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb[y0:y1, x0:x1]))
            result = detector.detect(image)
            for landmarks in result.face_landmarks:
                points = np.array([(p.x*(x1-x0)+x0, p.y*(y1-y0)+y0) for p in landmarks], np.float32)
                oval = points[_indices(Connections.FACE_LANDMARKS_FACE_OVAL)]
                box = [float(oval[:, 0].min()), float(oval[:, 1].min()), float(oval[:, 0].max()), float(oval[:, 1].max())]
                if min(box[2]-box[0], box[3]-box[1]) < 64:
                    continue
                if not any(_overlap(box, other['face_box']) > 0.35 for other in faces):
                    faces.append({'points': points, 'face_box': box})
            if k == 1 and not quality and not faces:
                views += [(max(0, x*w//2-w//10), max(0, y*h//2-h//10), min(w, (x+1)*w//2+w//10), min(h, (y+1)*h//2+h//10)) for y in range(2) for x in range(2)]
    protected = np.zeros((h, w), np.uint8)
    options = ImageSegmenterOptions(base_options=BaseOptions(model_asset_path=str(skin_path), delegate=BaseOptions.Delegate.CPU), output_confidence_masks=True)
    with ImageSegmenter.create_from_options(options) as segmenter:
        for face in faces:
            x0, y0, x1, y1 = face['face_box']
            side = max(x1-x0, y1-y0) * 1.45
            cx, cy = (x0+x1)/2, (y0+y1)/2
            box = (max(0, int(cx-side/2)), max(0, int(cy-side/2)), min(w, int(cx+side/2)), min(h, int(cy+side/2)))
            left, top, right, bottom = box
            points = face['points'] - np.array([left, top])
            crop = np.ascontiguousarray(rgb[top:bottom, left:right])
            result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=crop))
            if len(result.confidence_masks) != 6:
                raise ValueError('Expected the pinned six-class skin segmentation model.')
            probability = result.confidence_masks[2].numpy_view().copy() + result.confidence_masks[3].numpy_view().copy()
            probability = cv2.resize(probability, (right-left, bottom-top), interpolation=cv2.INTER_LINEAR)
            oval = np.zeros(crop.shape[:2], np.uint8)
            cv2.fillConvexPoly(oval, cv2.convexHull(np.rint(points[_indices(Connections.FACE_LANDMARKS_FACE_OVAL)]).astype(np.int32)), 1)
            features = np.zeros_like(oval)
            for connections in [Connections.FACE_LANDMARKS_LEFT_EYE, Connections.FACE_LANDMARKS_RIGHT_EYE,
                                Connections.FACE_LANDMARKS_LEFT_EYEBROW, Connections.FACE_LANDMARKS_RIGHT_EYEBROW,
                                Connections.FACE_LANDMARKS_LIPS, Connections.FACE_LANDMARKS_NOSE]:
                poly = np.rint(points[_indices(connections)]).astype(np.int32)
                cv2.fillConvexPoly(features, cv2.convexHull(poly), 1)
            radius = max(2, round(side * 0.012))
            features = cv2.dilate(features, np.ones((2*radius+1, 2*radius+1), np.uint8))
            eligible = ((probability > 0.65) & (oval > 0) & (features == 0)).astype(np.uint8)
            eligible = cv2.erode(eligible, np.ones((3, 3), np.uint8))
            distance = cv2.distanceTransform(eligible, cv2.DIST_L2, 3)
            alpha = np.minimum(distance / max(2, side*0.012), 1).astype(np.float32)
            protected[top:bottom, left:right] |= features
            face.update(box=box, alpha=alpha)
    for face in faces:
        l, t, r, b = face['box']
        face['alpha'][protected[t:b, l:r] > 0] = 0
    return faces, protected.astype(bool)


def subject_balance(image, skin):
    """Estimate bounded exposure and color corrections from confident facial skin."""
    sample = image[::3, ::3][skin[::3, ::3] > .75]
    if len(sample) < 48:
        return 0., np.ones(3, np.float32)
    luminance = sample @ np.array([.2126, .7152, .0722], np.float32)
    usable = (luminance > .09) & (luminance < .94)
    if usable.sum() < 48:
        return 0., np.ones(3, np.float32)
    rgb = np.median(sample[usable], axis=0)
    level = float(np.median(luminance[usable]))
    # Leave a broad range of normal skin brightness and warm chroma intact.
    exposure = float(np.clip(np.log2(np.clip(level, .39, .68) / level)*1.45, -.38, .48))
    red, green, blue = rgb / max(float(rgb[1]), .08)
    gains = np.array([np.clip(red, 1.02, 1.28)/max(red, .1),
                      1., np.clip(blue, .69, 1.0)/max(blue, .1)], np.float32)
    gains = np.clip(gains**.7, .88, 1.13)
    return exposure, gains


def apply_subject_balance(rgb, exposure, gains):
    if exposure == 0 and np.all(gains == 1):
        return rgb
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    linear = np.clip(linear * (2.**exposure) * gains, 0, 1)
    return np.where(linear <= .0031308, linear*12.92, 1.055*linear**(1/2.4)-.055)


def finish_portrait(result, faces):
    """Balance facial skin and apply feathered under-eye lift and cheek color."""
    final = result['final']
    opacity = np.zeros(final.shape[:2], np.float32)
    layer = final.copy()
    corrections = []
    for face in faces:
        l, t, r, b = face['box']
        points = face['points'] - (l, t)
        skin = face['alpha']
        yy, xx = np.ogrid[:b-t, :r-l]
        down = points[152] - points[168]
        down /= max(np.linalg.norm(down), 1)
        across = np.array([down[1], -down[0]])

        def region(center, width, height):
            x, y = xx-center[0], yy-center[1]
            radius = ((x*across[0]+y*across[1])/width)**2 + ((x*down[0]+y*down[1])/height)**2
            return np.maximum(1-radius, 0)**2 * skin

        lift = np.zeros_like(skin)
        blush = np.zeros_like(skin)
        for corners, cheek in [((33, 133), 50), ((362, 263), 280)]:
            a, z = points[list(corners)]
            width = max(np.linalg.norm(a-z), 1)
            center = (a+z)/2
            lift = np.maximum(lift, region(center+down*width*.45, width*.72, width*.36))
            blush = np.maximum(blush, region(points[cheek], width*.8, width*.54))
        weight = np.maximum(lift, blush)
        base = final[t:b, l:r]
        exposure, gains = subject_balance(result['reference'][t:b, l:r], skin)
        balanced = apply_subject_balance(base, exposure, gains)
        if balanced is not base:
            weight = skin
        corrections.append(dict(exposure_ev=round(exposure, 3), rgb_gains=gains.tolist()))
        adjustment = (balanced-base) * skin[..., None]
        adjustment += lift[..., None]*.28*base*(1-base)
        adjustment += blush[..., None]*np.array([.11, -.033, .014], np.float32)*base*(1-base)
        candidate = np.clip(base + adjustment/np.maximum(weight[..., None], 1e-6), 0, 1)
        alpha_crop = opacity[t:b, l:r]
        replace = weight > alpha_crop
        layer[t:b, l:r][replace] = candidate[replace]
        alpha_crop[replace] = weight[replace]
    result['finish_layer'] = layer
    result['finish_mask'] = opacity
    edited = opacity > 0
    result['final'][edited] += (layer[edited]-final[edited])*opacity[edited, None]
    result['protected'] &= ~edited
    result['report']['portrait_finish_pixels'] = int(edited.sum())
    result['report']['subject_balance'] = corrections


def _starts(length, patch=512, overlap=64):
    if length <= patch:
        return [0]
    return sorted(set(list(range(0, length-patch+1, patch-overlap)) + [length-patch]))


def _heal_native(image, hole, model):
    h, w = image.shape[-2:]
    ph, pw = max(h, 512), max(w, 512)
    image = F.pad(image, (0, pw-w, 0, ph-h), mode='replicate')
    hole = F.pad(hole, (0, pw-w, 0, ph-h))
    acc = torch.zeros_like(image); weights = torch.zeros_like(hole)
    win = torch.hann_window(512, periodic=False, device=image.device).clamp(min=0.05)
    win = (win[:, None] * win[None, :])[None, None]
    for y in _starts(ph):
        for x in _starts(pw):
            src = image[..., y:y+512, x:x+512]
            mask = hole[..., y:y+512, x:x+512]
            if mask.any():
                keep = 1-mask
                pred = model(src*keep, keep)
                pred = pred*mask + src*keep
            else:
                pred = src
            acc[..., y:y+512, x:x+512] += pred*win
            weights[..., y:y+512, x:x+512] += win
    return (acc/weights.clamp(min=1e-6))[..., :h, :w]


def retouch(reference, models, faces, protected, quality, healing_strength, tone_strength, threshold):
    if not faces or (healing_strength == 0 and tone_strength == 0):
        empty = np.zeros(reference.shape[:2], np.float32)
        report = {'faces_detected': len(faces), 'candidate_regions_healed': 0, 'large_regions_skipped': 0,
                  'editable_pixels': 0, 'protected_pixels_changed': 0, 'whitening': False, 'reshaping': False,
                  'review_recommended': not faces,
                  'review_reasons': ['No sufficiently large face detected. Original retained.'] if not faces else [],
                  'scope': 'No edits: no face detected or both correction strengths set to zero.'}
        return {'reference': reference, 'healed_layer': reference.copy(), 'healed': reference.copy(),
                'tone_layer': reference.copy(), 'final': reference.copy(), 'blemish_mask': empty.copy(),
                'tone_mask': empty, 'protected': np.ones(reference.shape[:2], bool), 'report': report}
    device = next(models.parameters()).device
    h, w = reference.shape[:2]
    healed_layer = reference.copy(); healed = reference.copy(); tone_layer = reference.copy(); final = reference.copy()
    blemish_mask = np.zeros((h, w), np.float32); tone_mask = np.zeros((h, w), np.float32)
    skipped = 0; regions = 0
    for face in faces:
        left, top, right, bottom = face['box']
        alpha = face['alpha']; ch, cw = alpha.shape
        original = reference[top:bottom, left:right]
        image = torch.from_numpy(original.copy()).permute(2, 0, 1)[None].to(device)*2-1
        detection_size = 768 if quality else 512
        logits = models.detect(F.interpolate(image, (detection_size, detection_size), mode='bilinear', align_corners=False))
        probability = F.interpolate(logits.sigmoid(), (ch, cw), mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        candidate = ((probability >= threshold) & (alpha > 0.5)).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(candidate)
        hole = np.zeros_like(candidate)
        for k in range(1, n):
            area = stats[k, cv2.CC_STAT_AREA]
            if 2 <= area <= max(16, int(ch*cw*0.003)):
                hole[labels == k] = 1; regions += 1
            elif area > 1:
                skipped += 1
        hole = cv2.dilate(hole, np.ones((3, 3), np.uint8)) * (alpha > 0.25)
        opacity = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 0.8) * alpha * healing_strength
        opacity[alpha == 0] = 0
        if healing_strength > 0 and hole.any():
            mask = torch.from_numpy(hole.astype(np.float32))[None, None].to(device)
            if quality:
                prediction = _heal_native(image, mask, models.heal)
            else:
                small = F.interpolate(image, (512, 512), mode='bilinear', align_corners=False)
                small_mask = F.interpolate(mask, (512, 512), mode='nearest')
                prediction = models.heal(small*(1-small_mask), 1-small_mask)
                prediction = F.interpolate(prediction, (ch, cw), mode='bilinear', align_corners=False)
            raw_healed = ((prediction[0].permute(1, 2, 0)+1)/2).clamp(0, 1).cpu().numpy()
        else:
            raw_healed = original.copy()
        local = original*(1-opacity[..., None]) + raw_healed*opacity[..., None]
        local_input = torch.from_numpy(local.copy()).permute(2, 0, 1)[None].to(device)*2-1
        blend = models.blend(F.interpolate(local_input, (512, 512), mode='bilinear', align_corners=False))
        blend = F.interpolate(blend, (ch, cw), mode='bilinear', align_corners=False)[0].permute(1, 2, 0).cpu().numpy()
        delta = np.clip((2*blend-1)*local*(1-local)*tone_strength, -0.04, 0.04)
        raw_tone = np.clip(local+delta, 0, 1)
        result = raw_tone*alpha[..., None] + local*(1-alpha[..., None])
        # Sequential layers retain prior faces if two crops overlap.
        active = alpha > 0
        for canvas, crop in [(healed_layer, raw_healed), (healed, local), (tone_layer, raw_tone), (final, result)]:
            canvas[top:bottom, left:right][active] = crop[active]
        blemish_mask[top:bottom, left:right] = np.maximum(blemish_mask[top:bottom, left:right], opacity)
        tone_mask[top:bottom, left:right] = np.maximum(tone_mask[top:bottom, left:right], alpha)
    support = (blemish_mask > 0) | (tone_mask > 0)
    final[~support | protected] = reference[~support | protected]
    assert np.array_equal(final[~support | protected], reference[~support | protected])
    report = {'faces_detected': len(faces), 'candidate_regions_healed': regions, 'large_regions_skipped': skipped,
              'editable_pixels': int(support.sum()), 'protected_pixels_changed': 0, 'whitening': False, 'reshaping': False,
              'review_recommended': not support.any() or skipped > 0,
              'review_reasons': (['No confident editable facial skin found. Original retained.'] if not support.any() else []) + (['Some broad candidate regions were skipped conservatively.'] if skipped else []),
              'scope': 'Facial skin only. Eyes, brows, lips, nose, hair, clothing and background are protected. Candidate blemishes can include permanent marks; masks remain editable.'}
    return {'reference': reference, 'healed_layer': healed_layer, 'healed': healed, 'tone_layer': tone_layer, 'final': final,
            'blemish_mask': blemish_mask, 'tone_mask': tone_mask, 'protected': ~support | protected, 'report': report}
