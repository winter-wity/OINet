# Discrete Optimization

This folder tracks the current discrete-organelle tuning pass.

Scope for this round:
- `lysosome`
- `peroxisome`
- `lipid_droplet`

Rules:
- Keep `baseline` unchanged.
- Put all experimental threshold and Cellpose tweaks in the `draft` profile.
- Do not change ER, Golgi, or mitochondria here unless explicitly starting a
  structural-channel tuning pass.

Current draft focus:
- make `lysosome` and `peroxisome` slightly more sensitive to faint blobs
- stop `lipid_droplet` from falling back too aggressively when true object
  count is small
- split touching blobs with seeded watershed refinement
- filter out very dim detections after instance cleanup

Suggested run command from `G:\OINet`:

```powershell
$ts = Get-Date -Format "yyyyMMdd_HHmmss"
G:\conda_envs\DL_gpu\python.exe .\run_unmixing_segmentation.py --device cuda --model_slot baseline --segmentation_profile draft --timepoint 0 --output_dir "draft_segment_$ts"
```
