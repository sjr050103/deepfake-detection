"""
SegFace model definition (AAAI 2025) — adapted for standalone inference.
Source: https://github.com/Kartik-3004/SegFace

Contains:
  - TwoWayTransformer  (from SAM)
  - FaceDecoder, SegFaceCeleb
  - Swin-B backbone with CelebAMask-HQ head (19 classes)
"""

import math
from typing import Optional, Tuple, Type

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as M


# ═══════════════════════════════════════════════
#  Transformer blocks  (from SAM / SegFace)
# ═══════════════════════════════════════════════

class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x


class MLPBlock(nn.Module):
    def __init__(self, embedding_dim: int, mlp_dim: int, act: Type[nn.Module] = nn.GELU) -> None:
        super().__init__()
        self.lin1 = nn.Linear(embedding_dim, mlp_dim)
        self.lin2 = nn.Linear(mlp_dim, embedding_dim)
        self.act = act()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(self.act(self.lin1(x)))


class Attention(nn.Module):
    def __init__(self, embedding_dim: int, num_heads: int, downsample_rate: int = 1) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.internal_dim = embedding_dim // downsample_rate
        self.num_heads = num_heads
        assert self.internal_dim % num_heads == 0, "num_heads must divide embedding_dim."

        self.q_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.k_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.v_proj = nn.Linear(embedding_dim, self.internal_dim)
        self.out_proj = nn.Linear(self.internal_dim, embedding_dim)

    def _separate_heads(self, x: torch.Tensor, num_heads: int) -> torch.Tensor:
        b, n, c = x.shape
        x = x.reshape(b, n, num_heads, c // num_heads)
        return x.transpose(1, 2)

    def _recombine_heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n_heads, n_tokens, c_per_head = x.shape
        x = x.transpose(1, 2)
        return x.reshape(b, n_tokens, n_heads * c_per_head)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(q)
        k = self.k_proj(k)
        v = self.v_proj(v)

        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)

        _, _, _, c_per_head = q.shape
        attn = q @ k.permute(0, 1, 3, 2)
        attn = attn / math.sqrt(c_per_head)
        attn = torch.softmax(attn, dim=-1)

        out = attn @ v
        out = self._recombine_heads(out)
        out = self.out_proj(out)
        return out


class TwoWayAttentionBlock(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        num_heads: int,
        mlp_dim: int = 2048,
        activation: Type[nn.Module] = nn.ReLU,
        attention_downsample_rate: int = 2,
        skip_first_layer_pe: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = Attention(embedding_dim, num_heads)
        self.norm1 = nn.LayerNorm(embedding_dim)
        self.cross_attn_token_to_image = Attention(embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm2 = nn.LayerNorm(embedding_dim)
        self.mlp = MLPBlock(embedding_dim, mlp_dim, activation)
        self.norm3 = nn.LayerNorm(embedding_dim)
        self.norm4 = nn.LayerNorm(embedding_dim)
        self.cross_attn_image_to_token = Attention(embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.skip_first_layer_pe = skip_first_layer_pe

    def forward(self, queries: torch.Tensor, keys: torch.Tensor,
                query_pe: torch.Tensor, key_pe: torch.Tensor):
        # Self attention
        if self.skip_first_layer_pe:
            queries = self.self_attn(q=queries, k=queries, v=queries)
        else:
            q = queries + query_pe
            attn_out = self.self_attn(q=q, k=q, v=queries)
            queries = queries + attn_out
        queries = self.norm1(queries)

        # Cross attention: tokens -> image
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm2(queries)

        # MLP
        mlp_out = self.mlp(queries)
        queries = queries + mlp_out
        queries = self.norm3(queries)

        # Cross attention: image -> tokens
        q = queries + query_pe
        k = keys + key_pe
        attn_out = self.cross_attn_image_to_token(q=k, k=q, v=queries)
        keys = keys + attn_out
        keys = self.norm4(keys)

        return queries, keys


class TwoWayTransformer(nn.Module):
    def __init__(self, depth: int, embedding_dim: int, num_heads: int, mlp_dim: int,
                 activation: Type[nn.Module] = nn.ReLU,
                 attention_downsample_rate: int = 2) -> None:
        super().__init__()
        self.depth = depth
        self.embedding_dim = embedding_dim
        self.num_heads = num_heads
        self.mlp_dim = mlp_dim
        self.layers = nn.ModuleList()
        for i in range(depth):
            self.layers.append(TwoWayAttentionBlock(
                embedding_dim, num_heads, mlp_dim, activation,
                attention_downsample_rate, skip_first_layer_pe=(i == 0)))
        self.final_attn_token_to_image = Attention(
            embedding_dim, num_heads, downsample_rate=attention_downsample_rate)
        self.norm_final_attn = nn.LayerNorm(embedding_dim)

    def forward(self, image_embedding: torch.Tensor, image_pe: torch.Tensor,
                point_embedding: torch.Tensor):
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)

        queries = point_embedding
        keys = image_embedding

        for layer in self.layers:
            queries, keys = layer(queries=queries, keys=keys,
                                  query_pe=point_embedding, key_pe=image_pe)

        q = queries + point_embedding
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = queries + attn_out
        queries = self.norm_final_attn(queries)
        return queries, keys


# ═══════════════════════════════════════════════
#  SegFace components
# ═══════════════════════════════════════════════

class PositionEmbeddingRandom(nn.Module):
    def __init__(self, num_pos_feats: int = 64, scale: Optional[float] = None) -> None:
        super().__init__()
        if scale is None or scale <= 0.0:
            scale = 1.0
        self.register_buffer(
            "positional_encoding_gaussian_matrix",
            scale * torch.randn((2, num_pos_feats)))

    def _pe_encoding(self, coords: torch.Tensor) -> torch.Tensor:
        coords = 2 * coords - 1
        coords = coords @ self.positional_encoding_gaussian_matrix
        coords = 2 * np.pi * coords
        return torch.cat([torch.sin(coords), torch.cos(coords)], dim=-1)

    def forward(self, size: Tuple[int, int]) -> torch.Tensor:
        h, w = size
        device = self.positional_encoding_gaussian_matrix.device
        grid = torch.ones((h, w), device=device, dtype=torch.float32)
        y_embed = grid.cumsum(dim=0) - 0.5
        x_embed = grid.cumsum(dim=1) - 0.5
        y_embed = y_embed / h
        x_embed = x_embed / w
        pe = self._pe_encoding(torch.stack([x_embed, y_embed], dim=-1))
        return pe.permute(2, 0, 1)


class SegfaceMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.proj = nn.Linear(input_dim, 256)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states.flatten(2).transpose(1, 2)
        hidden_states = self.proj(hidden_states)
        return hidden_states


class MLPBlock_(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int,
                 num_layers: int, sigmoid_output: bool = False):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))
        self.sigmoid_output = sigmoid_output

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        if self.sigmoid_output:
            x = F.sigmoid(x)
        return x


class FaceDecoder(nn.Module):
    def __init__(self, *, transformer_dim: int = 256,
                 transformer: nn.Module,
                 activation: Type[nn.Module] = nn.GELU):
        super().__init__()
        self.transformer_dim = transformer_dim
        self.transformer = transformer

        # 19 class-specific tokens (CelebAMask-HQ)
        names = [
            "background", "neck", "face", "cloth",
            "rightear", "leftear", "rightbro", "leftbro",
            "righteye", "lefteye", "nose", "innermouth",
            "lowerlip", "upperlip", "hair", "glass",
            "hat", "earring", "necklace",
        ]
        for n in names:
            setattr(self, f"{n}_token", nn.Embedding(1, transformer_dim))

        self.output_upscaling = nn.Sequential(
            nn.ConvTranspose2d(transformer_dim, transformer_dim // 4,
                               kernel_size=2, stride=2),
            LayerNorm2d(transformer_dim // 4),
            activation(),
            nn.ConvTranspose2d(transformer_dim // 4, transformer_dim // 8,
                               kernel_size=2, stride=2),
            activation(),
        )
        self.output_hypernetwork_mlps = MLPBlock_(
            transformer_dim, transformer_dim, transformer_dim // 8, 3)

    def forward(self, image_embeddings: torch.Tensor, image_pe: torch.Tensor):
        tokens_list = [
            getattr(self, f"{n}_token").weight
            for n in [
                "background", "neck", "face", "cloth",
                "rightear", "leftear", "rightbro", "leftbro",
                "righteye", "lefteye", "nose", "innermouth",
                "lowerlip", "upperlip", "hair", "glass",
                "hat", "earring", "necklace",
            ]
        ]
        output_tokens = torch.cat(tokens_list, dim=0)
        tokens = output_tokens.unsqueeze(0).expand(image_embeddings.size(0), -1, -1)
        src = image_embeddings
        pos_src = image_pe.expand(image_embeddings.size(0), -1, -1, -1)
        b, c, h, w = src.shape

        hs, src = self.transformer(src, pos_src, tokens)
        src = src.transpose(1, 2).view(b, c, h, w)
        upscaled = self.output_upscaling(src)
        hyper_in = self.output_hypernetwork_mlps(hs[:, :, :])
        b2, c2, h2, w2 = upscaled.shape
        seg_output = (hyper_in @ upscaled.view(b2, c2, h2 * w2)).view(b2, -1, h2, w2)
        return seg_output


# ═══════════════════════════════════════════════
#  SegFaceCeleb — full model
# ═══════════════════════════════════════════════

HIDDEN_SIZES = {
    "swin_base":       [128, 256, 512, 1024],
    "swinv2_base":     [128, 256, 512, 1024],
    "swinv2_small":    [96, 192, 384, 768],
    "swinv2_tiny":     [96, 192, 384, 768],
    "convnext_base":   [128, 256, 512, 1024],
    "convnext_small":  [96, 192, 384, 768],
    "convnext_tiny":   [96, 192, 384, 768],
    "resnet101":       [256, 512, 1024, 2048],
    "mobilenet":       [24, 40, 112, 960],
    "efficientnet":    [48, 80, 176, 1280],
}


class SegFaceCeleb(nn.Module):
    """SegFace for CelebAMask-HQ (19-class face parsing)."""

    def __init__(self, input_resolution: int = 512, model_name: str = "swin_base"):
        super().__init__()
        self.input_resolution = input_resolution
        self.model_name = model_name
        self.multi_scale_features = []

        num_blocks = 4
        backbone = self._build_backbone(model_name)
        self.backbone = backbone

        hook_layers = self._hook_layer_names(model_name)
        for name, module in self.backbone.named_modules():
            if name in hook_layers:
                module.register_forward_hook(self._make_hook())

        self.pe_layer = PositionEmbeddingRandom(128)
        self.face_decoder = FaceDecoder(
            transformer_dim=256,
            transformer=TwoWayTransformer(
                depth=2, embedding_dim=256, mlp_dim=2048, num_heads=8,
            ),
        )

        hidden_sizes = HIDDEN_SIZES.get(model_name, [128, 256, 512, 1024])
        self.linear_c = nn.ModuleList([SegfaceMLP(d) for d in hidden_sizes])
        self.linear_fuse = nn.Conv2d(256 * num_blocks, 256, kernel_size=1, bias=False)

    def _build_backbone(self, model_name: str):
        builders = {
            "swin_base":       lambda: M.swin_b(weights='IMAGENET1K_V1'),
            "swinv2_base":     lambda: M.swin_v2_b(weights='IMAGENET1K_V1'),
            "swinv2_small":    lambda: M.swin_v2_s(weights='IMAGENET1K_V1'),
            "swinv2_tiny":     lambda: M.swin_v2_t(weights='IMAGENET1K_V1'),
            "convnext_base":   lambda: M.convnext_base(weights='IMAGENET1K_V1'),
            "convnext_small":  lambda: M.convnext_small(weights='IMAGENET1K_V1'),
            "convnext_tiny":   lambda: M.convnext_tiny(weights='IMAGENET1K_V1'),
            "resnet101":       lambda: M.resnet101(weights='IMAGENET1K_V1'),
            "mobilenet":       lambda: M.mobilenet_v3_large(weights='IMAGENET1K_V1').features,
            "efficientnet":    lambda: M.efficientnet_v2_m(weights='IMAGENET1K_V1').features,
        }
        if model_name not in builders:
            raise ValueError(f"Unknown model: {model_name}. Choose from: {list(builders.keys())}")

        backbone = builders[model_name]()
        if model_name in ("swin_base", "swinv2_base", "swinv2_small", "swinv2_tiny",
                          "convnext_base", "convnext_small", "convnext_tiny", "resnet101"):
            backbone = nn.Sequential(*(list(backbone.children())[:-1]))
        return backbone

    def _hook_layer_names(self, model_name: str):
        if model_name.startswith("swin") or model_name.startswith("convnext"):
            return ['0.1', '0.3', '0.5', '0.7']
        elif model_name == "resnet101":
            return ['4', '5', '6', '7']
        elif model_name == "mobilenet":
            return ['3', '6', '12', '16']
        elif model_name == "efficientnet":
            return ['2', '3', '5', '8']
        return ['0.1', '0.3', '0.5', '0.7']

    def _make_hook(self):
        def hook(module, input, output):
            if self.model_name.startswith("swin"):
                self.multi_scale_features.append(output.permute(0, 3, 1, 2).contiguous())
            else:
                self.multi_scale_features.append(output)
        return hook

    def forward(self, x, labels=None, dataset=None):
        self.multi_scale_features.clear()
        _ = self.backbone(x)

        batch = self.multi_scale_features[-1].shape[0]
        all_h = ()
        for feat, mlp in zip(self.multi_scale_features, self.linear_c):
            h_ = mlp(feat)
            h_ = h_.permute(0, 2, 1)
            h_ = h_.reshape(batch, -1, feat.shape[2], feat.shape[3])
            h_ = F.interpolate(h_, size=self.multi_scale_features[0].shape[2:],
                               mode="bilinear", align_corners=False)
            all_h += (h_,)

        fused = self.linear_fuse(torch.cat(all_h[::-1], dim=1))
        image_pe = self.pe_layer((fused.shape[2], fused.shape[3])).unsqueeze(0)
        return self.face_decoder(image_embeddings=fused, image_pe=image_pe)
