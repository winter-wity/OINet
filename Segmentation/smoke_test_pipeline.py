"""
分割管道最小联通测试。

用于验证解混后的latent张量可以直接流入Segmentation管道。
"""

from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Segmentation.configs.segmentation_config import SegmentationConfig
from Segmentation.pipeline.segmentation_pipeline import OrganelleSegmentationPipeline


def build_synthetic_latent(height: int = 256, width: int = 256) -> np.ndarray:
    """构造一个简单的7通道latent示例。"""
    latent = np.zeros((7, height, width), dtype=np.float32)
    yy, xx = np.ogrid[:height, :width]

    for idx, centers in enumerate([
        [(64, 64), (96, 128), (180, 180)],
        [(50, 200), (140, 60)],
        [(180, 80), (200, 110)],
    ]):
        for cy, cx in centers:
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= 10 ** 2
            latent[idx][mask] = 1.0

    latent[3, 120:136, 30:220] = 0.8
    latent[3, 40:210, 120:136] = 0.8
    latent[4, 80:150, 150:220] = 0.9
    latent[5, 170:176, 40:200] = 0.7
    latent[5, 130:210, 90:96] = 0.7
    latent[6] = np.random.default_rng(42).random((height, width)) * 0.05

    return latent


def main():
    pipeline = OrganelleSegmentationPipeline(SegmentationConfig())
    results = pipeline.process_latent_tensor(build_synthetic_latent())

    print("Smoke test completed.")
    for channel_name, result in results.items():
        mask = result.get("masks")
        count = int(mask.max()) if mask is not None else 0
        print(f"{channel_name}: objects={count}, strategy={result.get('segmentation_strategy')}")


if __name__ == "__main__":
    main()
