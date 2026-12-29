"""
CLIP Text Guidance for Adversarial Attack

利用 CLIP 文本编码器生成 text embedding，作为对抗攻击的目标信号。

核心思路：
  检测模型的 visual encoder 来自 CLIP，其输出空间与 text embedding 是对齐的。
  用 "a photo of a real face" 的 text embedding 作为锚点，攻击时让
  图像 embedding 远离这个方向，比单纯修改 logits 更符合 CLIP 的语义空间。
"""

import logging
from typing import Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# CLIP 文本模板
POSITIVE_TEXTS = [
    "a photo of a real face",
    "a real person's face",
    "an authentic human face",
    "a genuine photograph of a face",
]

NEGATIVE_TEXTS = [
    "a photo of a fake face",
    "a generated artificial face",
    "a deepfake manipulated image",
    "a synthetic AI-generated face",
]


class CLIPTextGuidance:
    """CLIP 文本引导

    加载 CLIP 文本编码器，将文本 prompt 编码为 text embedding，
    用于指导对抗攻击的方向。

    Usage:
        guidance = CLIPTextGuidance(device="cpu")
        text_emb = guidance.encode("a photo of a real face")
        sim = guidance.cosine_similarity(image_features, text_emb)
    """

    def __init__(self, device: str = "cpu", model_name: str = "openai/clip-vit-large-patch14"):
        self.device = torch.device(device)
        self._model_name = model_name
        self._text_model = None
        self._tokenizer = None
        self._loaded = False
        self._load_model()

    def _load_model(self):
        from transformers import CLIPModel, CLIPTextModelWithProjection, CLIPTokenizer

        try:
            self._tokenizer = CLIPTokenizer.from_pretrained(
                self._model_name, local_files_only=True
            )
            self._text_model = CLIPTextModelWithProjection.from_pretrained(
                self._model_name, local_files_only=True
            )
        except Exception as e:
            raise FileNotFoundError(
                f"Local CLIP text model not found: {self._model_name}. "
                "Place it under weights/clip-vit-large-patch14 or in the local model cache."
            ) from e

        self._text_model.to(self.device)
        self._text_model.eval()
        for p in self._text_model.parameters():
            p.requires_grad_(False)

        # 加载 visual_projection 用于将 ViT 1024-dim 特征投影到 text embedding 空间
        try:
            clip = CLIPModel.from_pretrained(self._model_name, local_files_only=True)
        except Exception as e:
            raise FileNotFoundError(
                f"Local CLIP model not found: {self._model_name}. "
                "Place it under weights/clip-vit-large-patch14 or in the local model cache."
            ) from e
        # visual_projection: nn.Linear(vision_dim -> proj_dim), 保持 module 形式
        self._visual_projection = clip.visual_projection.to(self.device)
        self._visual_projection.eval()
        for p in self._visual_projection.parameters():
            p.requires_grad_(False)
        # Free text model to save memory
        del clip

        self._loaded = True
        logger.info(f"CLIPTextGuidance: loaded {self._model_name} "
                     f"(text_dim={self._text_model.config.projection_dim}, "
                     f"vis_proj_in={self._visual_projection.in_features}, "
                     f"vis_proj_out={self._visual_projection.out_features})")

        # 预计算正负 text embeddings
        self._pos_emb = self._encode_texts(POSITIVE_TEXTS)
        self._neg_emb = self._encode_texts(NEGATIVE_TEXTS)

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def embedding_dim(self) -> int:
        if self._text_model is not None:
            return self._text_model.config.projection_dim
        return 768

    @property
    def pos_embedding(self) -> torch.Tensor:
        """多个 positive 文本的 mean pooling embedding [1, proj_dim]"""
        return self._pos_emb

    @property
    def neg_embedding(self) -> torch.Tensor:
        """多个 negative 文本的 mean pooling embedding [1, proj_dim]"""
        return self._neg_emb

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        """编码多段文本，返回 mean pooled embedding [1, proj_dim]"""
        if not self._loaded or self._text_model is None:
            return torch.zeros(1, 768).to(self.device)
        tokens = self._tokenizer(
            texts, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            outputs = self._text_model(**tokens)
            # text_embeds: [B, proj_dim]
            emb = outputs.text_embeds
        # Mean pool across texts
        emb = emb.mean(dim=0, keepdim=True)  # [1, proj_dim]
        emb = F.normalize(emb, p=2, dim=1)
        return emb

    def encode(self, text: str) -> torch.Tensor:
        """编码单段文本，返回 [1, proj_dim] L2-normalized embedding"""
        if not self._loaded or self._text_model is None:
            return torch.zeros(1, 768).to(self.device)
        tokens = self._tokenizer(
            text, padding=True, truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            emb = self._text_model(**tokens).text_embeds
        return F.normalize(emb, p=2, dim=1)

    def project_visual_features(self, visual_features: torch.Tensor) -> torch.Tensor:
        """将 ViT pooler_output 投影到 text embedding 空间并 L2 normalize

        Args:
            visual_features: [1, vision_dim] pooler_output (1024 for ViT-L/14)
        Returns:
            [1, proj_dim] L2-normalized 特征 (768 for ViT-L/14)
        """
        # visual_projection 是 nn.Linear: vision_dim -> proj_dim
        proj = self._visual_projection(visual_features)
        return F.normalize(proj, p=2, dim=1)

    @staticmethod
    def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """两个 L2-normalized 向量的余弦相似度 (dot product)"""
        return (a * b).sum(dim=1, keepdim=True)

    def compute_loss(self, image_features: torch.Tensor,
                     p_fake: Optional[torch.Tensor] = None,
                     lambda_text: float = 0.5) -> torch.Tensor:
        """
        计算 text-guided 损失

        Args:
            image_features: L2-normalized 图像特征 [1, proj_dim]
            p_fake: P(fake) 标量，None 则只使用 text loss
            lambda_text: text loss 权重 (0 = 只用 log(P(fake)), 1 = 只用 text loss)

        Returns:
            loss: 标量 tensor（调用 backward 即可）
        """
        # 图像特征与 "real face" text 的距离
        sim_real = self.cosine_similarity(image_features, self._pos_emb)  # [1, 1]

        # Text loss: 最小化与 real face 的相似度 = 最大化距离
        text_loss = sim_real.squeeze()

        if p_fake is not None:
            logit_loss = torch.log(p_fake + 1e-8)
            loss = (1 - lambda_text) * logit_loss - lambda_text * text_loss
        else:
            loss = -text_loss

        return loss
