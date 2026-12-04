# White-backdrop cleanup: test and release plan

This document preserves the historical experiment and its acceptance gates. Statements about the old release snapshot, isolated-only model placement, and pending background replacement describe the time of the tests; the current installer and workflow are documented in the README and `docs/WORKFLOW.md`.

## Goal

Clean the photographed white backdrop, correct exposure and white balance, keep
the photographed subject and natural contact shadows, and fill uncovered areas
with a matching white field. Do not regenerate the subject or replace the
entire scene for this workflow.

## Scope and safety

- Run CUDA workflows only on the remote OpenRelay NVIDIA L4 pod.
- Use isolated ComfyUI port **8189** for experiments. Do not modify or restart
  production ComfyUI on port **8188** during validation.
- Do not overhaul the installer, publish, or deploy before visual acceptance.
- Preserve previous comparisons; put new review images in a new output folder.
- Before each substantial action, report what is about to happen. After every
  image test, show its comparison outputs as well as the test result.

The original acceptance photos are kept in the private archive, not in this repository. Start the local SSH bridge described in the README whenever accessing the isolated pod over Tailscale.

## Hard-photo acceptance set

| Photo | Issue exercised | Exposure for hard-photo run |
| --- | --- | ---: |
| `IMG_2147` | Dark hand and local floor contact shadow | +0.8 EV |
| `IMG_2074` | Crossed arms, fine earring wires, backdrop edges | +0.4 EV |
| `IMG_2220` | Full-body pose and floor/contact shadows | +0.5 EV |

Run the Fast workflow on each photo with the exposure above. Inspect full-frame
results and 100% crops of hands, jewelry, uncovered room areas, and floor
contact. Exact protected-pixel checks are necessary but do not replace visual
review.

## Fast versus Quality gate

The user prefers the Fast shadow result. Use Fast as the only background mode
for this workflow. The paired test did not show a user-preferred Quality result;
do not keep Quality just because its pixels differ.

## Uncovered-area white fill (current workflow)

The current flow uses BiRefNet AI to protect the person; backdrop cleanup and
white fill are deterministic. It still needs a reliable way to make the areas
where the physical backdrop is absent actually white, without damaging the
subject or real floor/contact shadows. Use AI segmentation to propose a backdrop
coverage mask; inspect overlays before filling, and retain a user-editable mask
fallback if the model confuses fabric shadows with uncovered room.

The user selected SAM3.1 prompt-guided segmentation and explicitly accepted
Meta's SAM License. The Comfy-Org checkpoint is 1,745,546,848 bytes; it has
been downloaded and hash-verified on the current isolated pod. Source:
<https://huggingface.co/Comfy-Org/sam3.1>, file
`checkpoints/sam3.1_multiplex_fp16.safetensors`, SHA-256
`9ba99c92703c2e8b4f47de2d34a539bb8e18923049e238b780d70dbe6368eb03`. Download
only into the isolated test pod at
`/workspace/background-candidate/studio/models/checkpoints/`, verify the hash,
and show mask overlays before applying any fill. Never copy weights into the
shared production model directory or repository.

## Steps

1. Confirm pod and isolated-test status; leave production untouched.
2. Keep the local-contact-shadow regression and run it on the L4 pod.
3. Run the Fast hard-photo workflows on port 8189.
4. Verify protected pixels and produce full-frame plus targeted comparison
   images. Show those images before making a visual acceptance claim.
5. Make only targeted corrections for demonstrated defects, then rerun the
   affected Fast tests and show the new outputs.
6. Confirm uncovered room/stand areas are white and the preferred contact
   shadows remain natural.
7. After visual acceptance, replace only the failed production
   background-replacement workflows with this Fast cleanup workflow. Preserve
   portrait workflows. The user authorized this replacement after testing.
8. Update release docs/installer only as required by the accepted workflow.

## Current status

- The global-floor-only shadow regression failed on a synthetic hand contact;
  local lower-contour shadow support was added, and that synthetic test passed
  on the L4 pod.
- The isolated test ComfyUI on port 8189 was restarted with the updated node.
- All six paired hard-photo jobs passed the protected-pixel check (zero changed
  protected pixels).
- The user judged the Fast hand-shadow result better; Quality is not retained
  for the current background workflow.
- The working release snapshot still contains the old Quality API/UI preset
  files. Remove that preset before replacing production workflows; it remains
  in this handoff branch only as part of the pending release work.
- Three Fast v1 (wrinkle cleanup .95, broad-shadow strength 0) and v2 (wrinkle
  cleanup 1.0, broad-shadow strength 0) trials passed with zero changed
  protected pixels. Review sheets and full-size results are in
  `outputs/uncovered_white_v1/` and `outputs/uncovered_white_v2/`.
- v2 makes the background whiter, but also removes broad shadows on the cloth;
  it is not the final choice. SAM3.1 coverage-mask overlays are the next current
  task to preserve cloth shadows while whitening only uncovered areas.
- The user accepted the SAM License. SAM3.1 was downloaded and tested on all
  three originals on the new isolated pod. Coverage overlays and experimental
  fill results are in `outputs/sam_coverage_v1/` and `outputs/sam_fill_v1/`
  on the shared drive. All three protected-pixel checks passed against their
  developed references (1,385,561; 1,414,477; 1,511,297 pixels respectively).
  Faint backdrop edges and folds remain; visual acceptance is pending. The
  experimental mask expands coverage and subject protection by 24 pixels, but
  requires further edge and editable-mask validation before release.
- The test-only code adds `wall_shadow_strength` so the broad wall-shadow
  contribution can be varied independently from local floor contact shadows.
- Production background-workflow replacement is authorized after acceptance;
  no production workflow has been changed yet.
- Review images and Fast/Quality difference sheets are in
  `outputs/fast_quality_contact_v2/`.
- White-fill v1/v2 full-size candidates and comparison sheets are in
  `outputs/uncovered_white_v1/` and `outputs/uncovered_white_v2/`. These contain
  personal photos and are deliberately not committed to Git.

## SAM coverage edge refinement

The user preferred soft white (0.985) over 1.0 and liked the refined borders
on IMG_2147. Experimental v2 insets the SAM fabric coverage by 12 pixels and
protects a 24-pixel subject margin before proposing fill. It keeps the same
shadow settings. All three soft-white test runs passed protected-pixel checks:
IMG_2147 1,385,561; IMG_2074 1,414,477; IMG_2220 1,511,297 unchanged pixels
relative to their developed references. Review outputs are in the shared drive's
`outputs/sam_edge_v2/`. The other two photos and fine details still need visual
acceptance; faint interior folds remain. Optional painted fill/protect mask inputs have passed a synthetic precedence test,
but need integration and visual validation. The production workflow, installer
integration, and clean-install validation remain outstanding.

## Fold-cleanup comparison

The maximum existing wrinkle-cleanup setting (1.0) was compared against 0.95
with the same soft white and shadow settings on all three photos. The saved
shadow maps were identical and no protected pixels changed, but final RGB
pixels within shadow regions changed slightly (maximum 3/255 for IMG_2147 and
2/255 for IMG_2074 and IMG_2220). The remaining folds were only modestly
reduced. Keep 0.95 as the conservative candidate pending visual review; do not
claim the final shadow pixels are identical. Comparison sheets and 100% details
are in the shared drive's `outputs/fold_test/`. The white-cleanup CUDA
regression suite passed on the L4 pod, including hand contact and sparse
shadow-sample tests. Workflow integration, editable-mask visual validation,
and clean-install validation are still required for release.

## Handoff files

- Node implementation: `custom_nodes/studio_white/`.
- CUDA regression: `tests/test_white_cleanup.py`.
- Manual isolated-pod runs/audits: `tests/manual/run_hard_tests.py`,
  `audit_hard.py`, `run_uncovered_white.py`, and `audit_uncovered_white.py`.
- The broad-shadow control is experimental. It is not yet a final default; the
  SAM3.1 coverage mask should target only uncovered room/stand regions.

## Future phase: full-frame AI reference edit

Build an experimental ComfyUI workflow that lets an image-editing model edit
the complete photograph, using the input as a visual reference for pose,
composition, clothing, and style. Unlike the white-cleanup workflow above, this
mode does not promise pixel-exact preservation; test for subject/identity,
anatomy, accessory, and skin-texture drift. This phase starts only after the
current Fast white-cleanup work is complete. It is a separate workflow, not the
current production replacement target.

Before implementation:

1. Inventory models, ComfyUI nodes, and GPU memory already available on the
   isolated L4 pod. Do not download weights until their source, terms, and
   storage cost are known.
2. Choose the smallest suitable reference-guided full-image edit pipeline that
   can condition on the original photograph and a text instruction. Use pose or
   structural guidance if available; do not assume a reference alone locks
   anatomy or identity.
3. Run it only on the isolated test instance and save the untouched source,
   generated result, settings, and comparison crops.

The isolated L4 already contains local FLUX.3 Klein INT8 weights,
Qwen3-VL INT8, and a compatible VAE. `work/workflow11.json` has a prior local
FLUX.3 edit branch, but it references a generated background plate and pastes
the original subject back into the final. For this request, make a separate
candidate from that branch, condition it on the original photo, and save the
raw full-frame AI output with no subject pasteback. Do not modify
`workflow11.json`.

Quality review for each generated result:

- Produce full-resolution review crops for face/skin, each hand and fingers,
  each foot/toes, and visible jewelry. Compare them with the reference.
- Check pose and major body-part consistency, missing/extra digits, accessory
  continuity, and local edge artifacts. Automated checks should flag suspicious
  regions for review, not claim that anatomy or jewelry is correct.
- Check for waxy/plastic skin and texture loss. Avoid face restoration,
  excessive denoising, or smoothing; use conservative generation settings and
  explicit natural-skin constraints where supported.
- If QC flags a hand, foot, or jewelry defect, allow a second pass restricted to
  a local edit mask around that region. Keep denoising conservative, compare the
  repair with the source crop, and do not regenerate or smooth the whole person.
- If a local repair remains uncertain, preserve the result and mark it `REVIEW`
  for human correction rather than claiming automatic success.
- Save a machine-readable QC report with PASS/REVIEW reasons and the review
  images. A human visual review remains required before delivery.

After the current cleanup workflow is accepted, prototype and review this
full-frame edit separately on the isolated pod. It needs its own visual and QC
acceptance before any production use. Preserve portrait workflows unless the
user requests otherwise.
