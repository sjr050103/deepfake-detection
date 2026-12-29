"""
ASMA — Adversarial Semantic Mask Attack
语义区域定向对抗攻击。

此模块重新导出 `__init__.py` 中的 ASMA 函数，
保留了独立的命名空间以便直接调用:
  from src.attacks.asma import asma_attack
"""

from . import (
    asma_attack,
    run_asma_regions_ablation,
    run_asma_topk_ablation,
)

from .face_parser import FaceParser

__all__ = [
    "asma_attack",
    "run_asma_regions_ablation",
    "run_asma_topk_ablation",
    "FaceParser",
]
