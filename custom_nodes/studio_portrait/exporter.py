"""Atomic, colour-managed raster exports with structural round-trip checks."""
import json
import pathlib
import shutil
import time
import numpy as np
from PIL import Image, ImageCms
from psd_tools import PSDImage
from psd_tools.constants import Compression, Resource
from psd_tools.psd.image_resources import ImageResource
import tifffile


def srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def export_bundle(result, output_root, prefix, metadata):
    root = pathlib.Path(output_root).resolve()
    parent = (root / prefix).resolve()
    if not parent.is_relative_to(root):
        raise ValueError('Export prefix must stay inside the ComfyUI output folder.')
    parent.mkdir(parents=True, exist_ok=True)
    name = str(time.time_ns())
    stage = parent / ('.' + name + '.partial')
    destination = parent / name
    stage.mkdir()
    icc = srgb_profile()
    original, final = result['reference'], result['final']
    h, w = original.shape[:2]
    report = dict(result['report'])
    report.update(metadata=metadata, dimensions=[w, h], colour_profile='sRGB', tiff_bits=16, psd_bits=16,
                  psd_layers=['Original — untouched reference', 'Blemish healing — masked raster', 'Skin tone — masked raster'])
    if not np.array_equal(original[result['protected']], final[result['protected']]):
        raise ValueError('Protected portrait pixels changed before export.')
    try:
        def png(filename, array):
            a = np.rint(np.clip(array, 0, 1)*255).astype(np.uint8)
            Image.fromarray(a).save(stage/filename, icc_profile=icc if a.ndim == 3 else None)
        png('original.png', original); png('retouched.png', final)
        png('skin_mask.png', result['tone_mask']); png('blemish_mask.png', result['blemish_mask'])
        png('protected_mask.png', result['protected'].astype(np.float32))
        pixels16 = np.rint(np.clip(final, 0, 1)*65535).astype(np.uint16)
        tifffile.imwrite(stage/'retouched.tiff', pixels16, photometric='rgb', compression='deflate', metadata=None,
                         extratags=[(34675, 'B', len(icc), icc, False)])
        psd = PSDImage.new('RGB', (w, h), depth=16)
        psd.image_resources[Resource.ICC_PROFILE] = ImageResource(key=Resource.ICC_PROFILE, data=icc)
        layers = [
            (report['psd_layers'][0], original, np.ones((h, w), np.float32)),
            (report['psd_layers'][1], result['healed_layer'], result['blemish_mask']),
            (report['psd_layers'][2], result['tone_layer'], result['tone_mask'])]
        if 'finish_layer' in result:
            label = 'Subject balance, under-eye lift and blush — masked raster'
            report['psd_layers'].append(label)
            layers.append((label, result['finish_layer'], result['finish_mask']))
        for label, rgb, alpha in layers:
            rgba = np.concatenate([rgb, alpha[..., None]], axis=-1)
            psd.create_pixel_layer_from_array(rgba, name=label, compression=Compression.ZIP)
        psd.save(stage/'retouched.psd')
        del psd, rgba
        reopened = PSDImage.open(stage/'retouched.psd')
        if reopened.depth != 16 or len(reopened) != len(layers) or reopened.size != (w, h):
            raise ValueError('PSD structure did not round-trip.')
        composite = np.asarray(reopened.composite(force=True, apply_icc=False).convert('RGB')).astype(np.int16)
        expected = np.rint(final*255).clip(0, 255).astype(np.int16)
        error = int(np.abs(composite-expected).max())
        if error > 2:
            raise ValueError(f'PSD composite differs from final by {error} channel levels.')
        # The saved merged preview must agree with the independently rendered layers.
        preview = np.asarray(reopened.composite(apply_icc=False).convert('RGB')).astype(np.int16)
        preview_error = int(np.abs(preview-expected).max())
        if preview_error > 2:
            raise ValueError(f'PSD merged preview differs from final by {preview_error} channel levels.')
        with tifffile.TiffFile(stage/'retouched.tiff') as file:
            page = file.pages[0]
            if page.bitspersample != 16 or page.tags[34675].value != icc or not np.array_equal(page.asarray(), pixels16):
                raise ValueError('TIFF bit depth, profile, or pixel data failed to round-trip.')
        ref8 = np.asarray(Image.open(stage/'original.png').convert('RGB'))
        out8 = np.asarray(Image.open(stage/'retouched.png').convert('RGB'))
        changed = int(np.any(ref8[result['protected']] != out8[result['protected']], axis=-1).sum())
        if changed:
            raise ValueError('Protected pixels changed in saved PNG.')
        report.update(protected_pixels_changed=changed, psd_max_channel_error=error, psd_preview_max_channel_error=preview_error,
                      tiff_roundtrip=True, psd_structural_roundtrip=True, photoshop_application_test=False,
                      status='REVIEW' if report['review_recommended'] else 'PASS')
        (stage/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        stage.rename(destination)
    except Exception:
        shutil.rmtree(stage)
        raise
    return destination, report
