# Studio ComfyUI workflows

A ComfyUI workflow repository with four independently selectable model workflows. The native batch pipelines live in a separate repository.

| Workflow | Id | What it does | Input | Outputs |
|---|---|---|---|---|
| **White Backdrop** | `white-backdrop` | Cleans a photographed white backdrop and proposes uncovered-area fill using SAM3.1. Keeps the subject's ground contact shadow, removes wall shadows and cloth wrinkles, full fold cleanup at white 0.985. Meters skin inside the subject and only lifts exposure, up to +1.4 EV. | 1 photo | cleaned image |
| **Portrait Fast** | `portrait-fast` | Local portrait retouching on the fast model path. | 1 photo | retouched portrait |
| **Portrait Quality** | `portrait-quality` | The same portrait models on the quality path. | 1 photo | retouched portrait |
| **Photo Preset Looks** | `photo-preset-looks` | One photo, five colour grades in a single run: Warm Film, Cool Editorial, Soft Pastel, Deep Cinematic, Classic Monochrome. | 1 photo | 5 graded images |

The background workflow protects the subject interior relative to its developed reference; exposure and white balance may change the reference. Fine hair, jewelry, folds and shadow boundaries need visual review. Automatic segmentation can fail; inspect the saved proposed fill mask and use painted fill/protect masks when necessary. Model weights and credentials are excluded from Git. The private acceptance photos are not included in this repository.

## Install selected workflows on a GPU pod

Tested on an NVIDIA L4 (24 GB VRAM), Ubuntu 24.04 and Python 3.12. Use a CUDA-13-compatible driver and enough persistent disk for models, Python, CUDA, cache and outputs. Background requires the BiRefNet and SAM3.1 checkpoints (about 2.19 GB); the two portrait workflows and Photo Preset Looks share four files (about 0.30 GB). The default installs all four. The SAM3.1 model is subject to the [SAM License](https://huggingface.co/Comfy-Org/sam3.1); accept any upstream terms and supply `HF_TOKEN` on the pod if the host requires authentication.

```bash
# Replace with your licensed workflow-repository URL.
git clone <YOUR_WORKFLOW_REPO_URL> /workspace/comfy-image-workflows
cd /workspace/comfy-image-workflows
# Pick one, repeat the flag to combine, or omit flags to install all four:
bash scripts/install.sh --workflow=background
bash scripts/install.sh --workflow=portrait-fast --workflow=portrait-quality
bash scripts/install.sh --workflow=photo-preset-looks
```

Options are `background`, `portrait-fast`, `portrait-quality`, and `photo-preset-looks`. A later invocation adds selected workflows and their dependencies without deleting already installed presets or model files. Existing edited presets are preserved. To replace selected presets with the repository versions, add `--replace-workflows`; prior versions are archived in `$STUDIO_HOME/backups`. `--clean-workflows` archives files outside the four supported presets; it does not remove the other supported presets. Add `--no-start` to install without starting ComfyUI, or `--no-download` to defer weights. The default studio home is `/workspace/image-studio`.

On Windows, use `Install-New-Pod.cmd` to install all, or pass selections to PowerShell:

```powershell
.\Install-New-Pod.ps1 -Workflow background,portrait-fast,photo-preset-looks
```

The helper uploads the repository to the pod. Use your SSH key path via `-KeyPath` if needed.

## Browser access

ComfyUI listens on the pod's localhost port 8188 by default. Start a bridge **on the local machine** whenever using a pod; keep it running while browsing. `Open-Studio.cmd` opens a localhost tunnel on Windows. To expose it to your tailnet through a local Tailscale-connected server:

```bash
TAILSCALE_IP=$(tailscale ip -4)
ssh -N -i ~/.ssh/id_ed25519_openrelay -o IdentitiesOnly=yes -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 -o ServerAliveCountMax=3 -L "$TAILSCALE_IP:8188:127.0.0.1:8188" USER@ssh.run.openrelay.inc
```

Visit `http://TAILSCALE_IP:8188/`, substituting the actual Tailscale IP. Restart the bridge after an SSH disconnect, pod change or local restart. The isolated test instance uses 8189 at both ends. Anyone authorized to reach this port on the tailnet can use ComfyUI.

## Using and verifying

In ComfyUI open a selected saved workflow and upload a photo. White Backdrop meters the median luminance of skin pixels inside the subject and applies a lift-only correction to the whole photo, capped at +1.4 EV. If no skin is visible it falls back to filtered subject midtones. Automatic white balance is enabled; `exposure_ev` adds a manual offset, and `auto_exposure` can be turned off. It cannot recover highlights already clipped in the JPG. In White Backdrop, inspect the proposed fill mask and output, and connect painted `force_fill` or `protect` masks to the coverage node when needed. Masks must match the reference dimensions; subject protection takes precedence. Review shadows and delicate edges on every photo.

Run a background job from the command line with `python scripts/run_workflow.py --mode fast --image /path/photo.jpg --output results`; portrait modes are `portrait-fast` and `portrait-quality`. Use `--exposure 0.3` to add a manual EV offset or `--no-auto-exposure --exposure 0.3` for manual-only exposure. The background command checks the saved protected pixels against the developed reference. `python scripts/smoke_test.py --workflow background` checks the selected workflow and installed model files; repeat flags for combinations or omit to check all. See [workflow details](docs/WORKFLOW.md) and [backup and restore](docs/BACKUP-RESTORE.md).


## License

This repository is licensed under GPL-3.0; see [LICENSE](LICENSE). This is the
natural license for ComfyUI custom nodes, which are derivative works of ComfyUI.
Third-party models and libraries keep their own terms; see
[THIRD_PARTY.md](THIRD_PARTY.md). The separate manager and picker are independent
programs and may use a different license.
