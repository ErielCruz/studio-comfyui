# Automatic natural portrait retouching in ComfyUI

Use **03 Portrait Fast 4K** or **04 Portrait Quality 4K**. Upload a photo, leave the natural defaults, and Run. The engine finds facial skin automatically; no prompt or manual mask is required. Photoshop is optional after export.

The face/skin analysis uses CPU MediaPipe; dedicated learned blemish healing and tonal correction networks run on the GPU. There is no whole-face diffusion, facial reshaping, or blanket whitening. Both modes use the same conservative strengths. Fast uses reduced-resolution healing; Quality detects finer candidates and heals overlapping patches at the reference resolution. On a clean face the change should be subtle. Body skin, neck, hair, nose, eyes, eyebrows, lips, clothing, and background are not retouched by this first portrait implementation.

## Controls

- Healing Strength: default 0.5. How much of each proposed local healing correction is applied.
- Tone Strength: default 0.3. Restrained, spatially varying learned tonal correction. It does not replace skin with blur.
- Blemish Threshold: default 0.7. Higher values make healing more conservative.
- Both strengths at zero retain the entire reference exactly. No detected face produces the original plus a REVIEW report.

Automated detection may select freckles, moles, or other permanent marks. The pipeline cannot guarantee semantic distinction between temporary and permanent marks. Its independent layers and masks make corrections reviewable. Large proposed regions are skipped conservatively and flagged for review.

## Automatic outputs

Each run creates a uniquely named folder under `ComfyUI/output/PORTRAIT/fast/` or `quality/` containing:

- `retouched.png`: finished preview.
- `original.png`: orientation/profile-normalized 4K reference.
- `retouched.psd`: 16-bit RGB with three transparent raster layers: original reference, blemish healing, and skin tone. Layer opacity can be adjusted in Photoshop. These are raster corrections, not native Photoshop adjustment layers or Camera Raw controls.
- `retouched.tiff`: lossless compressed 16-bit RGB master.
- `skin_mask.png`, `blemish_mask.png`, `protected_mask.png`: separate masks for inspection or Photoshop use.
- `report.json`: detections, correction settings, protected-pixel equality, colour assumptions, export checks and review flags.

Exports use sRGB. Embedded input profiles are converted to sRGB; missing profiles are explicitly assumed sRGB. Input is decoded as ordinary 8-bit RGB (JPEG/PNG/etc.), resized once to at most 3840 pixels on the long edge. A 16-bit export does not recover source precision lost before this step. RAW/high-bit-depth source development is outside this implementation.

The exporter independently reopens the 16-bit PSD and TIFF and checks their structure, profile and appearance. Files are published only after checks pass. PSD merged/rerendered previews must agree with the final image within 2 levels at 8-bit comparison precision. Pixels outside edit support must match the saved reference exactly. Photoshop itself was not used for the application-level import test.

## Installation

Use `bash scripts/install.sh --workflow=portrait-fast` or `--workflow=portrait-quality`, or repeat both flags. The two modes share their four model files. See the README for combining them with the background workflow and accessing ComfyUI. Run `python tests/test_portrait.py` in the prepared environment for regression checks.
