#!/usr/bin/env python3
"""
迁移攻击 — MI-FGSM (Momentum Iterative Fast Gradient Sign Method)

论文: "Boosting Adversarial Attacks with Momentum" (Dong et al., CVPR 2018)
      https://arxiv.org/abs/1710.06081

核心思路:
  - 标准 I-FGSM 容易过拟合到源模型，迁移性差
  - 引入动量项来稳定梯度更新方向，生成的对抗样本更容易迁移到其他模型
  - g_{t+1} = μ·g_t + ∇J(x*_t, y) / ||∇J(x*_t, y)||₁
  - x*_{t+1} = Clip(x*_t + α·sign(g_{t+1}))

迁移攻击的价值:
  - 不需要访问目标模型（完全黑盒）
  - 在源模型上生成，直接迁移到任意其他检测器
  - 符合真实世界攻击场景
"""

import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


def differentiable_preprocess(x, mean, std, size=224):
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    mean_t = torch.tensor(mean, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean_t) / std_t


def pil_to_tensor(pil_image):
    arr = np.array(pil_image.convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def tensor_to_pil(t):
    arr = t.detach().permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    arr = (arr * 255).astype(np.uint8)
    return Image.fromarray(arr)


def tensor_to_b64(t):
    buf = io.BytesIO()
    tensor_to_pil(t).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def mi_fgsm_attack(
    model,
    preprocess_fn,
    pil_image,
    device,
    epsilon=8,
    alpha=2,
    steps=10,
    momentum=1.0,
    target="reduce_fake",
    early_stop=True,
):
    """
    MI-FGSM 迁移攻击 (Dong et al., CVPR 2018)

    参数:
        model: DeepfakeDetectionModel 实例
        preprocess_fn: 预处理函数
        pil_image: PIL Image
        device: torch device
        epsilon: L∞ 扰动预算 (默认 8/255)
        alpha: 步长 (默认 2/255)
        steps: 迭代步数 (默认 10)
        momentum: 动量衰减因子 μ (默认 1.0)
        target: "reduce_fake" 或 "increase_fake"
        early_stop: 是否开启早停 (默认 True)

    返回:
        dict: 包含攻击结果
    """
    eps_norm = epsilon / 255.0
    alpha_norm = alpha / 255.0
    direction = -1.0 if target == "reduce_fake" else 1.0

    x_orig = pil_to_tensor(pil_image).to(device)
    # 使用 preprocess_fn 计算 before 值，与 /predict Score 界面保持一致
    with torch.no_grad():
        t = preprocess_fn(pil_image).unsqueeze(0).to(device)
        p_fake_before = model(t).logits_labels.softmax(dim=1)[0, 1].item()

    x_adv = x_orig.clone().detach()
    g = torch.zeros_like(x_adv)
    actual_steps = steps

    for step in range(steps):
        x_adv.requires_grad_(True)
        if x_adv.grad is not None:
            x_adv.grad.zero_()

        x_batch = differentiable_preprocess(
            x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224
        ).contiguous(memory_format=torch.channels_last)

        output = model(x_batch)
        p_fake = output.logits_labels.softmax(dim=1)[0, 1]
        loss = torch.log(p_fake + 1e-8)
        loss.backward()

        grad = x_adv.grad.data
        if grad is None:
            actual_steps = step
            break

        ndim = grad.dim()
        sum_dims = tuple(range(1, ndim))
        grad_norm = grad / (grad.abs().sum(dim=sum_dims, keepdim=True) + 1e-12)
        g = momentum * g + grad_norm

        x_adv = x_adv.detach() + direction * alpha_norm * g.sign()
        x_adv = torch.min(torch.max(x_adv, x_orig - eps_norm), x_orig + eps_norm)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)

        if early_stop and step % 3 == 0 and step > 0:
            with torch.no_grad():
                x_check = differentiable_preprocess(
                    x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224
                ).contiguous(memory_format=torch.channels_last)
                p_check = model(x_check).logits_labels.softmax(dim=1)[0, 1].item()
                if (target == "reduce_fake" and p_check < 0.5) or (
                    target == "increase_fake" and p_check >= 0.5
                ):
                    actual_steps = step + 1
                    break

    with torch.no_grad():
        p_fake_after = model(
            differentiable_preprocess(
                x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224
            ).contiguous(memory_format=torch.channels_last)
        ).logits_labels.softmax(dim=1)[0, 1].item()

    diff_b64 = tensor_to_b64(
        torch.clamp((x_adv.detach() - x_orig).abs() * 5.0, 0, 1)
    )
    adv_b64 = tensor_to_b64(x_adv.detach())

    return {
        "image_b64": adv_b64,
        "p_fake_before": round(p_fake_before, 4),
        "p_fake_after": round(p_fake_after, 4),
        "steps": actual_steps,
        "diff_b64": diff_b64,
        "verdict_before": "fake" if p_fake_before >= 0.10 else "real",
        "verdict_after": "fake" if p_fake_after >= 0.10 else "real",
        "attack_type": "mi_fgsm",
        "momentum": momentum,
    }
