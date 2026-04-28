# 0415 Lyso/ER 2D 解混、伪标签与 U-Net 训练流程

这份文档用于记录 `0415_lyso_er_2D` 这批数据从原始双通道 TIFF 到解混、伪标签、U-Net 训练、全图预测的完整流程。目标是让后续操作尽量固定、整洁、可复现。

## 1. 数据说明

原始数据目录：

```text
G:\OINet\数据复现\0415_lyso_er_2D
```

当前检查到的数据是 5 张双通道 2D TIFF：

```text
lyso_er_1_001.tif
lyso_er_1_002.tif
lyso_er_1_003.tif
lyso_er_2_001.tif
lyso_er_2_002.tif
```

每张图的形状是：

```text
C, Y, X = 2, 3072, 3072
```

当前通道解释：

```text
channel 0 = ER
channel 1 = Lyso
```

判断依据：

- `channel 0` 呈明显网状、管状、核周放射结构，更符合内质网 ER。
- `channel 1` 呈点状、囊泡状、环状小结构，更符合溶酶体 Lyso。
- 原始 TIFF 没有可靠的 OME 通道名称，所以通道含义是根据形态和文件夹命名判断出来的。

## 2. 总体策略

这批数据不是 28 通道光谱数据，而是 2 通道混合图像。因此不再使用项目里原来的 28 通道 OINet 解混模型。

当前采用轻量流程：

```text
原始双通道图
  -> linear / NMF 解混
  -> 从解混图生成 ER 与 Lyso 伪标签
  -> 用原始双通道图训练小型 U-Net
  -> 全图预测 ER / Lyso
  -> 后处理与互作分析
```

为什么不直接端到端训练：

- 只有 5 张原图，直接训练深度模型很容易过拟合。
- 没有人工像素级标注，必须先构建伪标签。
- NMF/linear 可以作为初始解混工具，给 U-Net 提供可学习的目标。

## 3. 第一步：linear 与 NMF 解混

运行命令：

```powershell
G:\conda_envs\DL_gpu\python.exe .\run_linear_nmf_unmixing_2d.py --input_dir .\数据复现\0415_lyso_er_2D --output_dir .\数据复现\0415_lyso_er_2D_unmix_compare --channel_names er lyso --save_inputs
```

输出目录：

```text
G:\OINet\数据复现\0415_lyso_er_2D_unmix_compare
```

主要输出：

```text
input_normalized\*_er_input.tif
input_normalized\*_lyso_input.tif
linear\*_er_linear.tif
linear\*_lyso_linear.tif
nmf\*_er_nmf.tif
nmf\*_lyso_nmf.tif
reports\unmixing_summary.csv
```

### linear 解混是什么

linear 解混假设两个观测通道是两个真实信号的线性混合：

```text
observed = mixing_matrix × true_signal
```

脚本会自动从图像统计中估计一个 2x2 串扰矩阵，例如：

```text
linear matrix = [[1, 0.1340], [0.0475, 1]]
```

这个矩阵不是手动给定的，是代码根据图像中通道之间的低强度泄漏关系自动估计的。

含义大致是：

- `0.1340` 表示 Lyso 对 ER 通道的估计串扰比例。
- `0.0475` 表示 ER 对 Lyso 通道的估计串扰比例。
- 对角线为 `1`，表示每个通道主要保留自己的信号。

### NMF 解混是什么

NMF 是非负矩阵分解：

```text
X ≈ W × H
```

它约束解混结果不能为负，更符合荧光信号“强度非负”的物理含义。

在这批数据中，linear 与 NMF 结果非常相似，说明两个通道本身分离度较高，混合不算特别严重。即使如此，后续伪标签默认使用 NMF，因为它更稳定地满足非负约束。

## 4. 第二步：生成 ER / Lyso 伪标签

运行命令：

```powershell
G:\conda_envs\DL_gpu\python.exe .\prepare_lyso_er_pseudolabels.py --unmix_dir .\数据复现\0415_lyso_er_2D_unmix_compare --output_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf --method nmf --save_soft --save_preview
```

输出目录：

```text
G:\OINet\数据复现\0415_lyso_er_2D_pseudolabels_nmf
```

主要输出：

```text
masks\*_er_mask.tif
masks\*_lyso_mask.tif
soft\*_er_soft.tif
soft\*_lyso_soft.tif
preview\*_pseudolabel_preview.png
```

### ER 伪标签怎么做

ER 是网状结构，不能只用简单全局阈值。当前脚本采用：

```text
NMF ER 图
  -> 背景归一化
  -> Frangi / tubeness 风格增强
  -> 百分位阈值
  -> 小连通域过滤
  -> 轻微闭运算连接断裂
  -> ER mask
```

ER mask 的目标不是把每条 ER 线完美实例化，而是得到一张能够表达 ER 网络区域的二值图。

### Lyso 伪标签怎么做

Lyso 是点状、囊泡状结构，当前脚本采用：

```text
NMF Lyso 图
  -> 白顶帽 / rolling-ball-like 背景扣除
  -> 百分位阈值
  -> 连通域面积过滤
  -> Lyso mask
```

Lyso mask 的目标是保留亮的颗粒和囊泡结构，同时尽量去掉弥散背景。

### 如何查看伪标签是否可用

优先查看：

```text
G:\OINet\数据复现\0415_lyso_er_2D_pseudolabels_nmf\preview
```

判断标准：

- ER：网络是否连续，是否把大面积背景误判为 ER。
- ER：核周区域偏厚可以接受，但不能整片细胞都变白。
- Lyso：亮点和环状结构是否保留。
- Lyso：是否大量误把 ER 线状结构当成 Lyso。

## 5. 伪标签调参建议

### ER 过粗或核周区域太白

提高 ER 阈值，并减少闭运算：

```powershell
G:\conda_envs\DL_gpu\python.exe .\prepare_lyso_er_pseudolabels.py --unmix_dir .\数据复现\0415_lyso_er_2D_unmix_compare --output_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf_er88 --method nmf --er_percentile 88 --er_close_iter 0 --save_soft --save_preview
```

可尝试：

```text
--er_percentile 86
--er_percentile 88
--er_percentile 90
```

数值越高，ER mask 越细、越保守。

### ER 断裂太多

降低 ER 阈值或增加连接：

```text
--er_percentile 80
--er_percentile 82
--er_close_iter 1
```

不要过度闭运算，否则核周区域容易变成大白块。

### Lyso 漏检

降低 Lyso 阈值：

```text
--lyso_percentile 92
```

### Lyso 噪声太多

提高 Lyso 阈值或增大最小面积：

```text
--lyso_percentile 95
--lyso_min_area 8
```

## 6. 第三步：训练小型 U-Net

训练输入：

```text
input = 原始双通道 TIFF
target = ER mask + Lyso mask
```

也就是说，U-Net 学的是：

```text
[原始 ER-like 通道, 原始 Lyso-like 通道] -> [ER mask, Lyso mask]
```

它不是继续做光谱解混，而是做基于原始双通道图的语义分割。

### 推荐训练命令

6GB 显存建议先用 256 patch：

```powershell
G:\conda_envs\DL_gpu\python.exe .\train_lyso_er_unet.py --input_dir .\数据复现\0415_lyso_er_2D --mask_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf\masks --output_dir .\数据复现\0415_lyso_er_2D_unet训练结果_nmf --device cuda --epochs 80 --patch_size 256 --batch_size 1 --base 24
```

如果显存稳定，可以尝试 512 patch：

```powershell
G:\conda_envs\DL_gpu\python.exe .\train_lyso_er_unet.py --input_dir .\数据复现\0415_lyso_er_2D --mask_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf\masks --output_dir .\数据复现\0415_lyso_er_2D_unet训练结果_nmf --device cuda --epochs 80 --patch_size 512 --batch_size 1 --base 24
```

### 为什么用 patch 训练

原图是 `3072x3072`，直接整图训练会占用大量显存，而且只有 5 张图，样本太少。

patch 训练会从原图随机裁剪小块，例如 `256x256` 或 `512x512`：

```text
5 张大图 -> 很多随机 patch -> 训练样本变多
```

脚本会优先抽取含有前景的 patch，避免模型只学习黑背景。

### 当前 U-Net 结构

当前训练脚本使用的是小型 SE-U-Net：

```text
输入通道: 2
输出通道: 2
base filters: 默认 24
下采样次数: 约 3 次
skip connection: 有
SE attention: 有
```

输出含义：

```text
output channel 0 = ER probability
output channel 1 = Lyso probability
```

### 损失函数

训练使用：

```text
BCEWithLogitsLoss + Dice Loss
```

原因：

- BCE 负责像素级前景/背景判断。
- Dice 负责处理前景很少、背景很多的类别不平衡问题。
- ER 和 Lyso 都属于前景占比较小的任务，不能只用普通 BCE。

### 训练输出

训练结果目录：

```text
G:\OINet\数据复现\0415_lyso_er_2D_unet训练结果_nmf
```

主要文件：

```text
best_lyso_er_unet.pth
loss_history.csv
*_pred_er.tif
*_pred_lyso.tif
```

其中：

- `best_lyso_er_unet.pth` 是验证集 loss 最低的模型。
- `loss_history.csv` 记录每轮训练和验证 loss。
- `*_pred_er.tif` / `*_pred_lyso.tif` 是验证样本的预测预览。

## 7. 第四步：全图预测

训练完成后运行：

```powershell
G:\conda_envs\DL_gpu\python.exe .\predict_lyso_er_unet.py --input_dir .\数据复现\0415_lyso_er_2D --checkpoint .\数据复现\0415_lyso_er_2D_unet训练结果_nmf\best_lyso_er_unet.pth --output_dir .\数据复现\0415_lyso_er_2D_unet预测结果_nmf --device cuda
```

输出目录：

```text
G:\OINet\数据复现\0415_lyso_er_2D_unet预测结果_nmf
```

输出文件：

```text
*_er_unet.tif
*_lyso_unet.tif
```

这些是模型预测的概率图，不是最终实例标签。

## 8. 第五步：后处理

U-Net 输出是概率图，后续通常还需要轻量后处理。

ER 后处理建议：

```text
probability map
  -> threshold
  -> remove tiny components
  -> optional skeletonize
  -> ER network mask / skeleton
```

Lyso 后处理建议：

```text
probability map
  -> threshold
  -> connected components
  -> remove tiny components
  -> optional watershed
  -> Lyso object mask
```

注意：

- ER 更适合做网络 mask 或骨架，不适合强行切成很多小实例。
- Lyso 更适合做颗粒/囊泡实例分割。

## 9. 如何判断训练结果好坏

### ER 好结果

- 网状结构连续。
- 细线没有大面积断裂。
- 核周 ER 可以更亮更密，但不应整片糊成白块。
- 背景区域基本黑。

### ER 差结果

- 只剩核周大白块，外围 ER 网丢失。
- 全细胞背景都发灰。
- 细线断成很多碎片。

### Lyso 好结果

- 点状、环状、囊泡状结构清楚。
- 背景干净。
- 不把 ER 线状结构误判成 Lyso。

### Lyso 差结果

- 大量背景噪点变亮。
- 真实弱亮 Lyso 大量丢失。
- 输出只有空心边缘，主体结构缺失严重。

## 10. 常见问题

### Q1：为什么 linear 和 NMF 解混很像？

因为这批数据两个通道本身分离度较高，串扰不严重。此时 linear 和 NMF 都会得到接近的结果。

这不是坏事，说明原始数据质量不错。后续重点会从“解混”转向“稳定分割”。

### Q2：通道会不会反？

当前不认为通道反了。

判断方式：

- ER 通道应该是网状、管状、核周连续结构。
- Lyso 通道应该是点状、囊泡状、颗粒结构。

如果后续某一批数据出现相反形态，需要重新指定 `--channel_names` 或调整读取顺序。

### Q3：为什么不直接用解混图做最终结果？

可以用解混图作为初始结果，但它仍然会有：

- 背景不均匀。
- 局部串扰。
- ER 断裂。
- Lyso 噪声点。

U-Net 的作用是学习一套更稳定的形态先验，让输出更接近可用于互作分析的 mask。

### Q4：只有 5 张图够训练吗？

够做第一版实验，但不够做非常泛化的模型。

当前依靠 patch 训练增加样本数量，但本质上仍然是小数据训练。因此：

- 不要用太大的模型。
- 不要训练太久。
- 必须看验证图，而不是只看 loss。
- 后面最好逐步加入更多图或少量人工修正 mask。

### Q5：训练结果比伪标签还差怎么办？

优先检查伪标签。

如果伪标签本身有大白块、漏检或噪声，U-Net 会把这些错误学进去。此时应该先重新生成伪标签，而不是盲目加深网络。

## 11. 推荐执行顺序

第一次完整运行建议按这个顺序：

1. 运行解混。
2. 生成 NMF 伪标签。
3. 查看 `preview` 目录。
4. 如果伪标签能接受，训练 U-Net。
5. 全图预测。
6. 查看预测结果。
7. 再决定是否调 ER/Lyso 阈值重新生成伪标签。

## 12. 当前推荐命令汇总

### 解混

```powershell
G:\conda_envs\DL_gpu\python.exe .\run_linear_nmf_unmixing_2d.py --input_dir .\数据复现\0415_lyso_er_2D --output_dir .\数据复现\0415_lyso_er_2D_unmix_compare --channel_names er lyso --save_inputs
```

### 伪标签

```powershell
G:\conda_envs\DL_gpu\python.exe .\prepare_lyso_er_pseudolabels.py --unmix_dir .\数据复现\0415_lyso_er_2D_unmix_compare --output_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf --method nmf --save_soft --save_preview
```

### 训练

```powershell
G:\conda_envs\DL_gpu\python.exe .\train_lyso_er_unet.py --input_dir .\数据复现\0415_lyso_er_2D --mask_dir .\数据复现\0415_lyso_er_2D_pseudolabels_nmf\masks --output_dir .\数据复现\0415_lyso_er_2D_unet训练结果_nmf --device cuda --epochs 80 --patch_size 256 --batch_size 1 --base 24
```

### 预测

```powershell
G:\conda_envs\DL_gpu\python.exe .\predict_lyso_er_unet.py --input_dir .\数据复现\0415_lyso_er_2D --checkpoint .\数据复现\0415_lyso_er_2D_unet训练结果_nmf\best_lyso_er_unet.pth --output_dir .\数据复现\0415_lyso_er_2D_unet预测结果_nmf --device cuda
```

