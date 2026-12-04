# Backup and restore

Keep `/workspace` on a persistent volume. Before deleting a pod, create a config backup outside the studio and repository directories:

```bash
bash scripts/backup.sh /workspace/backups/studio-config.tar
```

The backup includes this setup and the saved workflows; the setup includes the three private test photos stored in the repository even without `--photos`. Add `--models` to include only model files currently present from the selected workflows, `--photos` to include inputs and outputs, or `--runtime` to include the prepared Python/ComfyUI runtime. Wait for an empty queue first. Copy the archive off the pod if its disk will be deleted. Photo backups contain private images; keep them private.

Restore into an empty studio directory:

```bash
python scripts/restore.py /path/to/snapshot.tar --home /workspace/image-studio
```

Config-only restores require running the restored repository's installer. Prepared virtual environments require the original filesystem prefix; use `--skip-runtime` when moving to a different path. Follow the commands printed by the restore script.

Installing with `--clean-workflows` archives unsupported saved workflows into the studio's `backups` directory. It leaves photos, outputs, and existing model weights intact. Reinstallation preserves edits to the three supported workflows unless `scripts/install.sh --replace-workflows` is explicitly used.
