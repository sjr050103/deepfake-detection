#!/usr/bin/env python3
"""
攻击模块 — 统一入口

支持的攻击方案:
  1. heatmap_pgd_attack — 热力图定向 PGD 攻击
  2. asma_attack        — ASMA: 语义区域定向 PGD 攻击
  3. mi_fgsm_attack     — MI-FGSM 迁移攻击 (Dong et al., CVPR 2018)
"""

import io, base64, numpy as np, torch, torch.nn.functional as F
from PIL import Image
from .face_parser import FaceParser, ASMA_REGION_NAMES
from .clip_text import CLIPTextGuidance

CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]

from .transfer import mi_fgsm_attack

def _get_vision_encoder_last_layer(feature_extractor):
    fm = feature_extractor
    if hasattr(fm, "base_model"): fm = fm.base_model
    return fm.vision_model.encoder.layers[-1]

def _get_vision_vision_model(feature_extractor):
    fm = feature_extractor
    if hasattr(fm, "base_model"): fm = fm.base_model
    return fm.vision_model

def _get_clip_base_model(model):
    """Unwrap PEFT wrapper to get the original CLIPEncoder, if applicable."""
    fe = None
    if hasattr(model, 'feature_extractor'):
        fe = model.feature_extractor
    elif hasattr(model, 'base_model'):
        # model IS the feature_extractor (PEFT-wrapped)
        fe = model
    if fe is not None and hasattr(fe, 'base_model') and hasattr(fe.base_model, 'model'):
        return fe.base_model.model
    return None


def compute_gradcam_map(model, preprocess_fn, pil_image, device):
    """Grad-CAM using hidden × cw (single layer).

    Uses the model's own vision_model when possible (avoids HF dependency).
    Falls back to fresh CLIPEncoder for non-PEFT models.
    Applies L2 normalization matching LinearProbe and uses centering (not relu)
    for LN-tuned models where patch activations may be all-negative.
    """
    # ── classifier weight ──
    try:
        cw = model.model.linear.weight[1].to(device)
        normalize = getattr(model.model, 'normalize_inputs', False)
    except AttributeError:
        cw = model[1].linear.weight[1].to(device)
        normalize = getattr(model[1], 'normalize_inputs', False)

    # ── vision_model + preprocess: try model's own first ──
    clip_enc = _get_clip_base_model(model)
    if clip_enc is not None:
        vm = clip_enc.vision_model
        t = clip_enc.preprocess(pil_image).unsqueeze(0).contiguous().to(device)
    else:
        from src.encoders.clip_encoder import CLIPEncoder
        e = CLIPEncoder("openai/clip-vit-large-patch14")
        e.requires_grad_(False)
        e.eval().to(device)
        vm = e.vision_model
        t = e.preprocess(pil_image).unsqueeze(0).contiguous().to(device)

    # ── forward ──
    with torch.no_grad():
        out = vm(t, output_hidden_states=False)
    last_hidden = out.last_hidden_state[0]
    a = last_hidden[1:]

    # ── L2 normalize to match LinearProbe forward ──
    if normalize:
        a = torch.nn.functional.normalize(a, p=2, dim=1)

    n = a.shape[0]
    sz = int(n ** 0.5)
    if sz * sz != n:
        for i in range(int(n ** 0.5), 0, -1):
            if n % i == 0:
                sz = i
                break
    w_ = n // sz

    # ── centering (not relu) for LN-tuned compatibility ──
    heat = (a * cw.unsqueeze(0)).sum(dim=1).reshape(sz, w_)
    heat = heat - heat.min()
    cmax = heat.max()
    if cmax > 0:
        heat = heat / cmax

    w_orig, h_orig = pil_image.size
    heat_t = heat.unsqueeze(0).unsqueeze(0)
    heat_up = F.interpolate(heat_t, size=(h_orig, w_orig), mode="bilinear", align_corners=False)
    cam_np = heat_up.squeeze(0).squeeze(0).cpu().numpy()

    return cam_np, h_orig, w_orig, w_orig, h_orig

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

def heatmap_to_mask(heatmap, heatmap_h, heatmap_w, img_w, img_h, threshold=0.3, smooth_sigma=2.0):
    import scipy.ndimage as ndi
    mask_small = (heatmap >= threshold).astype(np.float32)
    if smooth_sigma > 0: mask_small = ndi.gaussian_filter(mask_small, sigma=smooth_sigma)
    mask_t = torch.from_numpy(mask_small).float().unsqueeze(0).unsqueeze(0)
    mask_full = F.interpolate(mask_t, size=(img_h, img_w), mode="bilinear", align_corners=False)
    return mask_full.squeeze(0)

def heatmap_pgd_attack(model, preprocess_fn, pil_image, device, epsilon=8, alpha=2, steps=7, threshold=0.3, smooth_sigma=2.0, target="reduce_fake"):
    eps_norm, alpha_norm = epsilon / 255.0, alpha / 255.0
    heatmap, hm_h, hm_w, img_w, img_h = compute_gradcam_map(model, preprocess_fn, pil_image, device)
    with torch.no_grad():
        t = preprocess_fn(pil_image).unsqueeze(0).to(device)
        p_fake_before = model(t).logits_labels.softmax(dim=1)[0, 1].item()
    mask = heatmap_to_mask(heatmap, hm_h, hm_w, img_w, img_h, threshold, smooth_sigma).to(device)
    x_orig = pil_to_tensor(pil_image).to(device)
    x_adv = x_orig.clone().detach()
    direction = -1.0 if target == "reduce_fake" else 1.0
    actual_steps = steps
    for step in range(steps):
        x_adv.requires_grad_(True)
        if x_adv.grad is not None: x_adv.grad.zero_()
        x_batch = x_adv.unsqueeze(0)
        x_norm = differentiable_preprocess(x_batch, CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)
        output = model(x_norm)
        p_fake = output.logits_labels.softmax(dim=1)[0, 1]
        loss = torch.log(p_fake + 1e-8)
        loss.backward()
        grad = x_adv.grad.data
        if grad is None: actual_steps = step; break
        x_adv = x_adv.detach() + direction * alpha_norm * grad.sign() * mask
        x_adv = torch.min(torch.max(x_adv, x_orig - eps_norm), x_orig + eps_norm)
        x_adv = torch.clamp(x_adv, 0.0, 1.0)
        if step % 3 == 0 and step > 0:
            with torch.no_grad():
                x_check = differentiable_preprocess(x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)
                p_check = model(x_check).logits_labels.softmax(dim=1)[0, 1].item()
                if (target == "reduce_fake" and p_check < 0.5) or (target == "increase_fake" and p_check >= 0.5):
                    actual_steps = step + 1; break
    with torch.no_grad():
        p_fake_after = model(differentiable_preprocess(x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)).logits_labels.softmax(dim=1)[0, 1].item()
    mask_img = (mask.squeeze(0).cpu().numpy() * 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_img, mode="L").convert("RGB")
    buf = io.BytesIO(); mask_pil.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode()
    diff_b64 = tensor_to_b64(torch.clamp((x_adv.detach() - x_orig).abs() * 5.0, 0, 1))
    adv_b64 = tensor_to_b64(x_adv.detach())
    return {"image_b64": adv_b64, "p_fake_before": round(p_fake_before, 4), "p_fake_after": round(p_fake_after, 4), "steps": actual_steps, "mask_b64": mask_b64, "diff_b64": diff_b64, "verdict_before": "fake" if p_fake_before >= 0.10 else "real", "verdict_after": "fake" if p_fake_after >= 0.10 else "real", "attack_type": "heatmap_pgd"}

def asma_attack(model, preprocess_fn, pil_image, face_parser, device, epsilon=8, alpha=2, steps=7, top_k=3, attack_regions=None, target="reduce_fake", exclude_regions=None, use_de=False, de_pop=10, de_gen=20, use_text=False, text_guidance=None, lambda_text=0.5):
    if exclude_regions is None: exclude_regions = []
    eps_norm, alpha_norm = epsilon / 255.0, alpha / 255.0
    heatmap, hm_h, hm_w, img_w, img_h = compute_gradcam_map(model, preprocess_fn, pil_image, device)
    with torch.no_grad():
        t = preprocess_fn(pil_image).unsqueeze(0).to(device)
        p_fake_before = model(t).logits_labels.softmax(dim=1)[0, 1].item()
    parse_result = face_parser.parse(pil_image)
    region_scores = _compute_region_importance(heatmap, hm_h, hm_w, parse_result, img_w, img_h)
    if attack_regions is not None:
        selected_regions = [r for r in attack_regions if r in ASMA_REGION_NAMES]
        if not selected_regions: selected_regions = _select_top_k_regions(region_scores, top_k, exclude_regions)
    else: selected_regions = _select_top_k_regions(region_scores, top_k, exclude_regions)
    combined_mask_np = np.zeros((img_h, img_w), dtype=np.float32)
    for region in selected_regions:
        combined_mask_np = np.maximum(combined_mask_np, parse_result.get_region_mask(region))
    mask = torch.from_numpy(combined_mask_np).float().to(device)
    if mask.sum() < 10: mask = torch.ones_like(mask)
    x_orig = pil_to_tensor(pil_image).to(device)
    x_adv = x_orig.clone().detach()
    direction = -1.0 if target == "reduce_fake" else 1.0
    if use_text and text_guidance is not None and text_guidance.is_loaded:
        _inner_vm = _get_vision_vision_model(model.feature_extractor)
    def _compute_loss(x_inner, vm_inner):
        x_batch = x_inner.unsqueeze(0)
        x_norm = differentiable_preprocess(x_batch, CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)
        o = model(x_norm)
        p_fake = o.logits_labels.softmax(dim=1)[0, 1]
        if use_text and text_guidance is not None and text_guidance.is_loaded:
            _img_emb = text_guidance.project_visual_features(vm_inner(x_norm).pooler_output)
            return text_guidance.compute_loss(_img_emb, p_fake, lambda_text)
        return torch.log(p_fake + 1e-8)
    if use_de:
        de_steps = min(steps, 5)
        vm = _inner_vm if (use_text and text_guidance is not None and text_guidance.is_loaded) else None
        for step in range(de_steps):
            x_adv.requires_grad_(True)
            if x_adv.grad is not None: x_adv.grad.zero_()
            loss = _compute_loss(x_adv, vm)
            loss.backward()
            grad = x_adv.grad.data
            if grad is None: break
            x_adv = x_adv.detach() + direction * alpha_norm * grad.sign() * mask
            x_adv = torch.min(torch.max(x_adv, x_orig - eps_norm), x_orig + eps_norm)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
        x_adv = _de_refine(model, x_orig, x_adv.detach(), mask, device, eps_norm, alpha_norm, direction, de_pop, de_gen)
        actual_steps = f"PGD{de_steps}+DE{de_gen}"
    else:
        vm = _inner_vm if (use_text and text_guidance is not None and text_guidance.is_loaded) else None
        actual_steps = steps
        for step in range(steps):
            x_adv.requires_grad_(True)
            if x_adv.grad is not None: x_adv.grad.zero_()
            loss = _compute_loss(x_adv, vm)
            loss.backward()
            grad = x_adv.grad.data
            if grad is None: actual_steps = step; break
            x_adv = x_adv.detach() + direction * alpha_norm * grad.sign() * mask
            x_adv = torch.min(torch.max(x_adv, x_orig - eps_norm), x_orig + eps_norm)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)
            if step % 3 == 0 and step > 0:
                with torch.no_grad():
                    x_check = differentiable_preprocess(x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)
                    p_check = model(x_check).logits_labels.softmax(dim=1)[0, 1].item()
                    if (target == "reduce_fake" and p_check < 0.5) or (target == "increase_fake" and p_check >= 0.5):
                        actual_steps = step + 1; break
    with torch.no_grad():
        p_fake_after = model(differentiable_preprocess(x_adv.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)).logits_labels.softmax(dim=1)[0, 1].item()

    # ── 语义着色掩码 ──
    # 每个器官用不同颜色标识，只在攻击掩码区域内上色
    REGION_COLORS = {
        "left_eye":   (0, 0, 255),     # 蓝色
        "right_eye":  (0, 255, 255),   # 青色
        "nose":       (255, 0, 0),     # 红色
        "mouth":      (255, 255, 0),   # 黄色
        "left_brow":  (255, 0, 255),   # 品红
        "right_brow": (0, 255, 0),     # 绿色
        "skin":       (255, 165, 0),   # 橙色
    }
    color_mask_np = np.zeros((img_h, img_w, 3), dtype=np.uint8)
    for region in selected_regions:
        region_mask = parse_result.get_region_mask(region)
        if region_mask.sum() < 10:
            continue
        color = REGION_COLORS.get(region, (128, 128, 128))
        for c in range(3):
            color_mask_np[:, :, c] = np.where(region_mask > 0.5, color[c], color_mask_np[:, :, c])
    overlay = np.array(pil_image.resize((img_w, img_h)).convert("RGB"), dtype=np.float32)
    overlay = overlay * 0.6 + color_mask_np * 0.4
    overlay = np.clip(overlay, 0, 255).astype(np.uint8)
    mask_pil = Image.fromarray(overlay, mode="RGB")
    buf = io.BytesIO(); mask_pil.save(buf, format="PNG")
    mask_b64 = base64.b64encode(buf.getvalue()).decode()
    diff_b64 = tensor_to_b64(torch.clamp((x_adv.detach() - x_orig).abs() * 5.0, 0, 1))
    adv_b64 = tensor_to_b64(x_adv.detach())
    return {"image_b64": adv_b64, "p_fake_before": round(p_fake_before, 4), "p_fake_after": round(p_fake_after, 4), "steps": actual_steps, "selected_regions": selected_regions, "region_scores": {r: round(float(region_scores[r]), 4) for r in selected_regions}, "mask_b64": mask_b64, "diff_b64": diff_b64, "verdict_before": "fake" if p_fake_before >= 0.10 else "real", "verdict_after": "fake" if p_fake_after >= 0.10 else "real", "attack_type": "asma", "de_enabled": use_de, "text_guidance": use_text}

def run_asma_regions_ablation(model, preprocess_fn, pil_image, face_parser, device, epsilon=8, alpha=2, steps=7, target="reduce_fake"):
    from .face_parser import ASMA_REGION_NAMES as _RNAMES
    results = {}
    for region in _RNAMES:
        try:
            res = asma_attack(model=model, preprocess_fn=preprocess_fn, pil_image=pil_image, face_parser=face_parser, device=device, epsilon=epsilon, alpha=alpha, steps=steps, top_k=1, attack_regions=[region], target=target)
            results[region] = {"p_fake_after": res["p_fake_after"], "success": (target == "reduce_fake" and res["p_fake_after"] < 0.5) or (target == "increase_fake" and res["p_fake_after"] >= 0.5), "steps": res["steps"]}
        except: results[region] = {"p_fake_after": -1, "success": False, "steps": 0}
    return results

def run_asma_topk_ablation(model, preprocess_fn, pil_image, face_parser, device, epsilon=8, alpha=2, steps=7, target="reduce_fake", max_k=7):
    from .face_parser import ASMA_REGION_NAMES as _RNAMES
    results = {}
    for k in range(1, min(max_k, len(_RNAMES)) + 1):
        res = asma_attack(model=model, preprocess_fn=preprocess_fn, pil_image=pil_image, face_parser=face_parser, device=device, epsilon=epsilon, alpha=alpha, steps=steps, top_k=k, target=target)
        results[k] = {"p_fake_after": res["p_fake_after"], "selected_regions": res["selected_regions"], "success": (target == "reduce_fake" and res["p_fake_after"] < 0.5) or (target == "increase_fake" and res["p_fake_after"] >= 0.5), "steps": res["steps"]}
    return results

def _compute_region_importance(heatmap, hm_h, hm_w, parse_result, img_w, img_h):
    hm_t = torch.from_numpy(heatmap).float().unsqueeze(0).unsqueeze(0)
    hm_full = F.interpolate(hm_t, size=(img_h, img_w), mode="bilinear", align_corners=False).squeeze(0).squeeze(0).numpy()
    scores = {}
    for region_name in ASMA_REGION_NAMES:
        mask = parse_result.get_region_mask(region_name)
        if mask.sum() < 10: scores[region_name] = 0.0; continue
        scores[region_name] = float((hm_full * mask).sum() / mask.sum())
    return scores

def _select_top_k_regions(importance_scores, top_k=3, exclude_regions=None):
    if exclude_regions is None: exclude_regions = []
    filtered = {k: v for k, v in importance_scores.items() if k not in exclude_regions}
    return sorted(filtered, key=lambda r: filtered[r], reverse=True)[:top_k]

def _de_refine(model, x_orig, x_seed, mask, device, eps_norm, alpha_norm, direction, pop_size=10, generations=20):
    import random
    mask_indices = torch.nonzero(mask > 0.5)
    n_pixels = mask_indices.shape[0]
    if n_pixels < 10: return x_seed
    population = [torch.randperm(n_pixels)[:max(1, int(n_pixels * random.uniform(0.05, 0.5)))] for _ in range(pop_size)]
    def _fitness(x):
        with torch.no_grad():
            x_norm = differentiable_preprocess(x.unsqueeze(0), CLIP_MEAN, CLIP_STD, 224).contiguous(memory_format=torch.channels_last)
            return model(x_norm).logits_labels.softmax(dim=1)[0, 1].item()
    best_x, best_p = x_seed.clone(), _fitness(x_seed)
    F, CR, decay = 0.8, 0.9, 0.97
    for gen in range(generations):
        new_pop = []
        cF = F * (decay ** gen)
        for i in range(pop_size):
            a, b, c = random.sample([j for j in range(pop_size) if j != i], 3)
            sa, sb, sc = [set(population[x].tolist()) for x in (a, b, c)]
            mutant = sa.copy()
            for idx in sb.symmetric_difference(sc):
                if random.random() < cF: mutant.discard(idx) if idx in mutant else mutant.add(idx)
            trial = set()
            for idx in sa | mutant:
                if random.random() < CR or idx in sa: trial.add(idx)
            if len(trial) > int(n_pixels * 0.8): trial = set(random.sample(list(trial), int(n_pixels * 0.8)))
            trial_idx = torch.tensor(list(trial), dtype=torch.long)
            x_trial = x_seed.clone()
            if len(trial_idx) > 0:
                coords = mask_indices[trial_idx]
                noise = direction * eps_norm * torch.randn(len(trial_idx), 3, device=device)
                for j, (y, x) in enumerate(coords): x_trial[:, y, x] = x_orig[:, y, x] + noise[j]
                x_trial = torch.clamp(x_trial, 0.0, 1.0)
            tp, cp = _fitness(x_trial), _fitness(x_seed)
            if (direction < 0 and tp < cp) or (direction > 0 and tp > cp):
                new_pop.append(trial_idx)
                if (direction < 0 and tp < best_p) or (direction > 0 and tp > best_p): best_x, best_p = x_trial.clone(), tp
            else: new_pop.append(population[i])
            if ((direction < 0 and best_p < 0.5) or (direction > 0 and best_p >= 0.5)) and len(trial_idx) > 5:
                new_pop[-1] = trial_idx[torch.randperm(len(trial_idx))[:max(1, len(trial_idx)//2)]]
        population = new_pop
        if (direction < 0 and best_p < 0.5) or (direction > 0 and best_p >= 0.5): break
    return best_x
