# OINet Project Guide

这个目录整理后的目标是只保留当前仍然有用的主流程代码、数据和模型文件。

## 目录说明

- `Dateset/`
  当前使用的数据集。
- `ExampleImages/`
  示例图片与线性解混示例。
- `Unmixing/`
  解混模型代码与 checkpoint。
- `Segmentation/`
  分割管线代码。
- `AnnotatedCodeInteractomeCombined.nb`
  基线 notebook。
- `bridge_config.py`
  解混-分割桥接配置。
- `run_unmixing_only.py`
  仅运行解混评估。
- `run_unmixing_segmentation.py`
  运行解混 + 分割端到端流程。
- `prepare_baseline_notebook_inputs.py`
  将当前数据集导出为基线 notebook 所需的 TIFF 输入格式。

## 常用命令

### 1. 训练解混模型

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\Unmixing\train.py --device cuda --project_root G:\OINet --model_variant baseline
```

草稿模型训练：

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\Unmixing\train.py --device cuda --project_root G:\OINet --model_variant draft
```

### 2. 检查当前数据集

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\Unmixing\analyze_dataset.py
```

如果你想额外验证完整 `DataLoader` 和最小训练步，可以再加：

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\Unmixing\analyze_dataset.py --full_loader_check
```

### 3. 仅检查解混输出

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\run_unmixing_only.py --device cuda --timepoint 0 --model_slots baseline draft
```

### 4. 运行端到端解混 + 分割

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\run_unmixing_segmentation.py --device cuda --model_slot baseline --timepoint 0 --output_dir baseline_tp0_e2e
```

### 5. 导出 baseline notebook 输入

```powershell
G:\conda_envs\DL_gpu\python.exe G:\OINet\prepare_baseline_notebook_inputs.py --project_root G:\OINet
```

## 解混通道语义

当前项目默认的 7 通道 latent 语义是：

1. `c0` -> `lysosome`
2. `c1` -> `peroxisome`
3. `c2` -> `lipid_droplet`
4. `c3` -> `endoplasmic_reticulum`
5. `c4` -> `golgi_clustered`
6. `c5` -> `mitochondria`
7. `c6` -> `noise`

## 整理原则

- 保留主代码入口和模型文件
- 删除运行生成物、缓存、临时文件
- 删除重复的阶段性计划、日志和旧说明
- 不删除 `Unmixing/checkpoints/*.pth`
