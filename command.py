"""
""""""
ts = Get-Date -Format "yyyyMMdd_HHmmss"
G:\conda_envs\DL_gpu\python.exe .\run_unmixing_segmentation.py --device cuda --model_slot baseline --timepoint 0 --output_dir "baseline_segment_$ts"

"""