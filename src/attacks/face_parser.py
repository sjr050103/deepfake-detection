"""
Face Semantic Parser — SegFace (AAAI 2025) + OpenCV fallback

之前使用 BiSeNet，现在替换为 SegFace (Swin-Transformer backbone)，
语义分割质量和连续性显著提升，解决 BiSeNet 掩码碎片化的问题。

参考文献:
  - "SegFace: Face Segmentation of Long-Tail Classes" (AAAI 2025)
  - face-parsing.PyTorch: https://github.com/zllrunning/face-parsing.PyTorch

输出:
  label_map: (H, W) int32, 每个像素对应 CelebAMask-HQ 类别 ID (SegFace 索引)
  支持的语义区域: left_eye, right_eye, nose, mouth, left_brow, right_brow, skin
"""

import logging
import os
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# CelebAMask-HQ 类别定义 (SegFace / 19 类)
# ──────────────────────────────────────────────
# SegFace 训练使用的 CelebAMask-HQ 标签索引
CELEBA_CLASSES = {
    0:  "background",
    1:  "neck",
    2:  "skin",         # face
    3:  "cloth",
    4:  "left_ear",
    5:  "right_ear",
    6:  "left_brow",
    7:  "right_brow",
    8:  "left_eye",
    9:  "right_eye",
    10: "nose",
    11: "inner_mouth",
    12: "lower_lip",
    13: "upper_lip",
    14: "hair",
    15: "eye_glass",
    16: "hat",
    17: "ear_ring",
    18: "necklace",
}

# ASMA 论文使用的语义区域（映射到 SegFace 的 CelebAMask-HQ 标签）
ASMA_REGIONS = {
    "left_eye":   [8],                    # left eye
    "right_eye":  [9],                    # right eye
    "nose":       [10],                   # nose
    "mouth":      [11, 12, 13],           # inner_mouth + lower_lip + upper_lip
    "left_brow":  [6],                    # left brow
    "right_brow": [7],                    # right brow
    "skin":       [2],                    # facial skin
}

ASMA_REGION_NAMES = list(ASMA_REGIONS.keys())
"""所有可攻击的语义区域名称"""


# ──────────────────────────────────────────────
# SemanticParseResult (接口不变)
# ──────────────────────────────────────────────

class SemanticParseResult:
    """语义解析结果容器"""

    def __init__(self, label_map: np.ndarray, width: int, height: int):
        self.label_map = label_map   # (H, W) int32, value = CelebA class ID
        self.width     = width
        self.height    = height

    def get_mask(self, class_id: int) -> np.ndarray:
        """获取单类别的二值掩码 (H, W) float32"""
        return (self.label_map == class_id).astype(np.float32)

    def get_combined_mask(self, class_ids: list[int]) -> np.ndarray:
        """获取多个类别的合并掩码"""
        m = np.zeros_like(self.label_map, dtype=np.float32)
        for c in class_ids:
            m[self.label_map == c] = 1.0
        return m

    def get_region_mask(self, region_name: str) -> np.ndarray:
        """获取 ASMA 语义区域的二值掩码"""
        if region_name not in ASMA_REGIONS:
            raise ValueError(f"Unknown region: {region_name}. Available: {ASMA_REGION_NAMES}")
        return self.get_combined_mask(ASMA_REGIONS[region_name])

    def get_all_region_masks(self) -> dict[str, np.ndarray]:
        """获取所有 ASMA 语义区域的掩码字典"""
        return {name: self.get_region_mask(name) for name in ASMA_REGION_NAMES}


# ──────────────────────────────────────────────
# FaceParser (SegFace)
# ──────────────────────────────────────────────

class SegFaceInferenceModel:
    """
    轻量封装：加载 SegFace 预训练权重，提供纯推理接口。
    只依赖 torch + torchvision，不需要原始的 SegFace 项目结构。
    """

    def __init__(self, model_path: str, device: torch.device,
                 model_name: str = "swin_base", resolution: int = 512):
        from .segface_models import SegFaceCeleb

        self.resolution = resolution
        self.device = device

        logger.info("Loading SegFace model: %s (resolution=%d) ...", model_name, resolution)
        self.model = SegFaceCeleb(input_resolution=resolution, model_name=model_name)
        state = torch.load(model_path, map_location="cpu")
        self.model.load_state_dict(state["state_dict_backbone"])
        self.model.to(device).eval()
        logger.info("SegFace model loaded successfully.")

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> np.ndarray:
        """
        输入 PIL image → 输出 label_map (H, W) int32, 19 类 CelebAMask-HQ 标签。
        保持原始图像尺寸。
        """
        w, h = pil_image.size
        # 预处理: resize + ImageNet 归一化
        img = pil_image.resize((self.resolution, self.resolution), Image.BILINEAR)
        arr = np.array(img.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
        tensor = torch.from_numpy((arr - mean) / std).unsqueeze(0).to(self.device)

        # SegFace forward 需要 dummy labels 和 dataset token
        dummy_labels = {
            "segmentation": torch.zeros(1, self.resolution, self.resolution,
                                        dtype=torch.long, device=self.device),
            "lnm_seg": torch.zeros(1, 5, 2, device=self.device),
        }
        dataset = torch.zeros(1, device=self.device, dtype=torch.long)

        seg_output = self.model(tensor, dummy_labels, dataset)
        seg_output = F.interpolate(
            seg_output, size=(self.resolution, self.resolution),
            mode="bilinear", align_corners=False)
        label = seg_output.argmax(dim=1).squeeze(0).cpu().numpy().astype(np.int32)

        # 缩放到原始尺寸
        label_img = Image.fromarray(label.astype(np.uint8))
        label_img = label_img.resize((w, h), Image.NEAREST)
        return np.array(label_img, dtype=np.int32)


class OpenCVFallbackParser:
    """
    OpenCV Haar Cascade 回退解析器 (当 SegFace 不可用时)。
    使用椭圆近似语义区域，精度较低但不需要模型加载。
    """

    def parse(self, pil_image: Image.Image) -> SemanticParseResult:
        import cv2
        img = cv2.cvtColor(np.array(pil_image.convert("RGB")), cv2.COLOR_RGB2BGR)
        h, w = img.shape[:2]
        label = np.zeros((h, w), dtype=np.int32)  # 0 = background

        cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, 1.1, 4)

        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda r: r[2] * r[3])
            label[y:y+fh, x:x+fw] = 2  # skin (SegFace index)

            # eyes
            ey, eh = y + int(fh * 0.25), int(fh * 0.1)
            ew = int(fw * 0.15)
            cv2.ellipse(label, (x + int(fw * 0.20), ey), (ew, eh),
                        0, 0, 360, 8, -1)  # left eye
            cv2.ellipse(label, (x + int(fw * 0.70), ey), (ew, eh),
                        0, 0, 360, 9, -1)  # right eye

            # brows
            by = y + int(fh * 0.18)
            cv2.ellipse(label, (x + int(fw * 0.20), by), (ew + 2, int(eh * 0.5)),
                        0, 0, 360, 6, -1)  # left brow
            cv2.ellipse(label, (x + int(fw * 0.70), by), (ew + 2, int(eh * 0.5)),
                        0, 0, 360, 7, -1)  # right brow

            # nose
            cv2.ellipse(label, (x + fw // 2, y + int(fh * 0.45)),
                        (int(fw * 0.12), int(fh * 0.12)), 0, 0, 360, 10, -1)

            # mouth
            cv2.ellipse(label, (x + fw // 2, y + int(fh * 0.65)),
                        (int(fw * 0.20), int(fh * 0.08)), 0, 0, 360, 11, -1)

        return SemanticParseResult(label, w, h)


class FaceParser:
    """人脸语义解析主类 — 基于 SegFace (AAAI 2025)

    Usage:
        parser = FaceParser(device="cpu")
        result = parser.parse(pil_image)
        mouth_mask = result.get_region_mask("mouth")
        left_eye   = result.get_mask(8)   # 直接用 class ID
    """

    def __init__(self, device: str = "cpu",
                 model_path: Optional[str] = None,
                 model_name: str = "swin_base",
                 resolution: int = 512):
        self.device = torch.device(device)
        self._model: Optional[SegFaceInferenceModel] = None
        self._loaded = False
        self._model_name = model_name
        self._resolution = resolution
        self._load_model(model_path)

    def _load_model(self, model_path: Optional[str] = None):
        if model_path is None:
            model_dir = os.path.join(os.path.dirname(__file__), "..", "..", "weights")
            # 根据 backbone 自动选择文件名
            fname = f"segface_{self._model_name}_celeba_{self._resolution}.pth"
            model_path = os.path.join(model_dir, fname)

        if not os.path.exists(model_path):
            logger.warning(
                "SegFace weights not found at %s — using OpenCV fallback. "
                "Download from: https://huggingface.co/kartiknarayan/SegFace",
                model_path)
            self._loaded = False
            return

        try:
            self._model = SegFaceInferenceModel(
                model_path=model_path,
                device=self.device,
                model_name=self._model_name,
                resolution=self._resolution,
            )
            self._loaded = True
        except Exception as e:
            logger.error("Failed to load SegFace: %s — using OpenCV fallback", e)
            self._model = None
            self._loaded = False

    @property
    def is_loaded(self) -> bool:
        """SegFace 是否成功加载"""
        return self._loaded

    def to(self, device: str):
        self.device = torch.device(device)
        if self._model is not None:
            self._model.model.to(device)
        return self

    def parse(self, pil_image: Image.Image) -> SemanticParseResult:
        """解析人脸 → 语义分割结果"""
        if self._loaded and self._model is not None:
            return self._parse_segface(pil_image)
        return self._parse_fallback(pil_image)

    def _parse_segface(self, pil_image: Image.Image) -> SemanticParseResult:
        """SegFace 推理"""
        w, h = pil_image.size
        label_map = self._model.predict(pil_image)
        return SemanticParseResult(label_map, w, h)

    def _parse_fallback(self, pil_image: Image.Image) -> SemanticParseResult:
        """OpenCV 回退"""
        return OpenCVFallbackParser().parse(pil_image)
