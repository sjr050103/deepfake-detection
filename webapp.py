#!/usr/bin/env python3
"""DeepFake Detection Web App - python run_webapp.py -> http://localhost:8765"""

import os, io, gc, base64, time, logging, threading
from contextlib import asynccontextmanager
import torch, uvicorn
from PIL import Image, ImageFile
from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware

ImageFile.LOAD_TRUNCATED_IMAGES = True
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(message)s")
logger = logging.getLogger(__name__)

try:
    import ctypes
    from ctypes import wintypes
    k = ctypes.windll.kernel32
    k.SetPriorityClass(k.GetCurrentProcess(), 0x00000080)
    h = k.OpenProcess(0x0200 | 0x1000, False, ctypes.wintypes.DWORD(k.GetCurrentProcessId()))
    if h:
        class P(ctypes.Structure):
            _fields_ = [("Version", wintypes.DWORD), ("ControlMask", wintypes.DWORD), ("StateMask", wintypes.DWORD)]
        k.SetProcessInformation(h, 0x0000000D, ctypes.byref(P(1, 3, 0)), ctypes.sizeof(P(1, 3, 0)))
        k.CloseHandle(h)
    k.SetThreadPriority(k.GetCurrentThread(), 2)
    logger.info("Power throttle disabled")
except:
    pass

MODEL_CKPT = os.environ.get("MODEL_PATH", "weights/facebook_lntuning_v2.ckpt")
V4_F_CKPT = os.environ.get("V4_F_MODEL_PATH", "weights/model_adv_v4_f.ckpt")
V4_R_CKPT = os.environ.get("V4_R_MODEL_PATH", "weights/model_adv_v4_r.ckpt")
PORT = int(os.environ.get("PORT", 8765))
DEVICE = torch.device("cpu")
PRELOAD = os.environ.get("PRELOAD_MODEL", "true").lower() == "true"
torch.set_num_threads(os.cpu_count() or 8)
torch.backends.mkldnn.enabled = True
model = preprocessing_fn = None
v4_f_model = v4_f_preprocessing_fn = None
v4_r_model = v4_r_preprocessing_fn = None
model_loaded = False
model_lock = threading.Lock()

def load_model():
    global model, preprocessing_fn, model_loaded
    from src.config import Config
    from src.model.dfdet import DeepfakeDetectionModel
    with model_lock:
        if model is not None: return
        ckpt_path = MODEL_CKPT
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Model checkpoint not found: {ckpt_path}. "
                "Place the trained checkpoint under weights/ or set MODEL_PATH."
            )
        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location="cpu")
        m = DeepfakeDetectionModel(Config(**ckpt["hyper_parameters"]))
        sd = ckpt["state_dict"]
        # 兼容新格式 _vm.*
        sample_key = next(iter(sd.keys()))
        if sample_key.startswith("_vm."):
            new_sd = {}
            for k, v in sd.items():
                if k.startswith("_vm."):
                    new_sd["feature_extractor.base_model.model.vision_model." + k[5:]] = v
                else:
                    new_sd[k] = v
            for old_k, new_k in {"linear.weight": "model.linear.weight", "linear.bias": "model.linear.bias"}.items():
                if old_k in sd and new_k not in new_sd:
                    new_sd[new_k] = sd[old_k]
            sd = new_sd
        m.load_state_dict(sd, strict=False)
        m.eval().to(DEVICE)
        pfn = m.get_preprocessing()
        if hasattr(m, "feature_extractor"):
            try: m.feature_extractor = m.feature_extractor.to(memory_format=torch.channels_last)
            except: pass
        for p in m.parameters(): p.requires_grad_(False)
        model, preprocessing_fn, model_loaded = m, pfn, True

def load_v4_models():
    global v4_f_model, v4_f_preprocessing_fn, v4_r_model, v4_r_preprocessing_fn
    from src.config import Config
    from src.model.dfdet import DeepfakeDetectionModel
    for ckpt_path, attr_prefix in [(V4_F_CKPT, "f"), (V4_R_CKPT, "r")]:
        if not os.path.exists(ckpt_path):
            logger.warning("V4 %s model not found: %s", attr_prefix, ckpt_path)
            continue
        t0 = time.time()
        ckpt = torch.load(ckpt_path, map_location="cpu")
        m = DeepfakeDetectionModel(Config(**ckpt["hyper_parameters"]))
        m.load_state_dict(ckpt["state_dict"])
        m.eval().to(DEVICE)
        pfn = m.get_preprocessing()
        if hasattr(m, "feature_extractor"):
            try: m.feature_extractor = m.feature_extractor.to(memory_format=torch.channels_last)
            except: pass
        for p in m.parameters(): p.requires_grad_(False)
        if attr_prefix == "f":
            v4_f_model, v4_f_preprocessing_fn = m, pfn
        else:
            v4_r_model, v4_r_preprocessing_fn = m, pfn
        logger.info("V4 %s model loaded in %.1fs", attr_prefix, time.time() - t0)

def run_inference(img):
    global model, preprocessing_fn
    if model is None:
        load_model()
    t = preprocessing_fn(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        pf = model(t).logits_labels.softmax(1)[0, 1].item()
    return pf

def _detect_attack(pf_f, pf_r):
    """从 v4 双模型指纹判断攻击类型和原始状态"""
    hint = "unknown"
    if pf_f > 0.85 and pf_r < 0.1:
        hint = "mi_fgsm"
    elif pf_f > 0.85 and 0.15 <= pf_r <= 0.85:
        hint = "heatmap"
    elif pf_f > 0.85 and pf_r > 0.9:
        hint = "clean_or_asma"
    elif pf_f < 0.15 and pf_r < 0.1:
        hint = "clean_real"
    elif 0.15 <= pf_f < 0.85 and pf_r < 0.1:
        hint = "attacked_real"
    attacked = hint in ("mi_fgsm", "heatmap", "attacked_real")
    if hint in ("mi_fgsm", "heatmap", "clean_or_asma"):
        likely_original = "fake"
    elif hint in ("clean_real", "attacked_real"):
        likely_original = "real"
    else:
        likely_original = "unknown"
    return hint, attacked, likely_original

def face_ellipse_mask(h, w):
    """Natural face ellipse mask. Suppresses background, no manual region biasing."""
    import numpy as np, cv2
    ys, xs = np.ogrid[:h, :w]
    cx, cy = w // 2, int(h * 0.45)
    dx = (xs - cx) / (w * 0.50)
    dy = (ys - cy) / (h * 0.50)
    dist2 = dx * dx + dy * dy
    mask = np.where(dist2 > 1,
                    np.clip(1 - (np.sqrt(dist2) - 1) * 3, 0, 1),
                    np.ones((h, w), dtype=np.float32))
    mask = cv2.GaussianBlur(mask, (7, 7), sigmaX=2.0)
    return mask

def _get_clip_encoder(m):
    fe = m.feature_extractor
    if hasattr(fe, 'base_model') and hasattr(fe.base_model, 'model'):
        return fe.base_model.model
    return fe

def compute_gradcam(pil_image):
    """Single-layer hidden x cw + full-resolution mapping."""
    global model, preprocessing_fn
    import cv2, numpy as np

    if model is None:
        load_model()
    m = model

    try:
        cw = m.model.linear.weight[1].to(DEVICE)

        clip_enc = _get_clip_encoder(m)
        vm = clip_enc.vision_model
        t = clip_enc.preprocess(pil_image).unsqueeze(0).contiguous().to(DEVICE)
        with torch.no_grad():
            out = vm(t, output_hidden_states=False)
        last_hidden = out.last_hidden_state[0]
        a = last_hidden[1:]
        if m.model.normalize_inputs:
            a = torch.nn.functional.normalize(a, p=2, dim=1)
        n = a.shape[0]; sz = int(n ** 0.5)
        if sz * sz != n:
            for i in range(int(n ** 0.5), 0, -1):
                if n % i == 0: sz = i; break
        w_ = n // sz
        heat = (a * cw.unsqueeze(0)).sum(dim=1).reshape(sz, w_)
        # Center activations: relu would zero all-negative patches (which happens
        # with LN-tuned features). Centering preserves relative importance.
        heat = heat - heat.min()  # shift bottom to 0
        cmax = heat.max()
        if cmax > 0:
            heat = heat / cmax
        w_orig, h_orig = pil_image.size
        cam_np = cv2.resize(heat.detach().cpu().numpy().astype(np.float32), (w_orig, h_orig), interpolation=cv2.INTER_LINEAR)
        cam_np = cv2.GaussianBlur(cam_np, (5, 5), sigmaX=1.0)
        mask = face_ellipse_mask(h_orig, w_orig)
        cam_np = cam_np * mask
        c2, cx2 = cam_np.min(), cam_np.max()
        if cx2 > c2: cam_np = (cam_np - c2) / (cx2 - c2)
        pos = cam_np[cam_np > 0.05]
        if len(pos) > 0:
            th = np.percentile(pos, 80); cam_np[cam_np < th] = 0
        cam_np = cv2.GaussianBlur(cam_np, (3, 3), sigmaX=1.0)
        c3, cx3 = cam_np.min(), cam_np.max()
        if cx3 > c3: cam_np = (cam_np - c3) / (cx3 - c3)
        else: cam_np = np.zeros_like(cam_np)
        return cam_np, h_orig, w_orig
    except Exception as e:
        logger.error("GradCAM failed: %s", e)
        return None

def overlay_heatmap(pil_image, heatmap, h, w, colormap='coolwarm'):
    """Overlay heatmap with color bar + tick marks."""
    import numpy as np, cv2
    import matplotlib.cm as mpl_cm
    from PIL import ImageDraw

    img = np.array(pil_image.convert("RGB")).astype(np.float32)
    cmap = mpl_cm.coolwarm if colormap == 'coolwarm' else mpl_cm.hot
    hc = np.uint8(255 * cmap(heatmap))[:, :, :3].astype(np.float32)
    ov = np.uint8(np.clip(img * 0.55 + hc * 0.45, 0, 255))
    ov = Image.fromarray(ov)

    # Color bar
    cb_h, cb_w = h, 12
    cb_x, cb_y = w + 5, 0
    bar = np.tile(np.linspace(1, 0, cb_h, dtype=np.float32), (cb_w, 1)).T
    bar_rgb = np.uint8(255 * cmap(bar))[:, :, :3]
    bar_img = Image.fromarray(bar_rgb)

    cw_pad = 45
    combined = Image.new("RGB", (w + cw_pad, h))
    combined.paste(ov, (0, 0))
    combined.paste(bar_img, (cb_x, 0))

    draw = ImageDraw.Draw(combined)
    for v, lb in zip([0.0, 0.25, 0.5, 0.75, 1.0],
                     ["0", "0.25", "0.5", "0.75", "1"]):
        y = int((1 - v) * h)
        draw.line([(cb_x + cb_w, y), (cb_x + cb_w + 4, y)],
                  fill="white", width=1)
        draw.text((cb_x + cb_w + 6, y - 5), lb, fill="white")
    draw.text((cb_x - 2, 2), "High", fill="white")
    draw.text((cb_x - 2, h - 12), "Low", fill="white")

    b = io.BytesIO()
    combined.save(b, format="PNG")
    return base64.b64encode(b.getvalue()).decode()

def compute_ela(pil_image):
    from PIL import ImageChops
    b = io.BytesIO()
    rgb = pil_image.convert("RGB")
    rgb.save(b, format="JPEG", quality=85); b.seek(0)
    diff = ImageChops.difference(rgb, Image.open(b).convert("RGB"))
    md = max(p[1] for p in diff.getextrema())
    s = 255.0 / md if md > 0 else 1.0
    ela = Image.eval(diff, lambda x: min(255, int(x * s)))
    b2 = io.BytesIO(); ela.save(b2, format="PNG")
    return base64.b64encode(b2.getvalue()).decode()

def report_html(pred, grad_b64, img_b64):
    pct = pred["probability"] * 100
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    v = pred["verdict"]
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Detection Report</title><style>
body{{font-family:-apple-system,sans-serif;background:#f8fafc;color:#1e293b;padding:2rem;margin:0}}
.container{{max-width:900px;margin:0 auto}}.v{{font-size:3rem;font-weight:800}}
.v.fake{{color:#ef4444}}.v.real{{color:#22c55e}}
.grid{{display:grid;grid-template-columns:1fr 1fr;gap:1rem;margin:1rem 0}}
.card{{background:white;border-radius:12px;padding:1.5rem;box-shadow:0 1px 3px rgba(0,0,0,0.1);margin-bottom:1rem}}
.card h3{{margin:0 0 .75rem;border-bottom:1px solid #e2e8f0;padding-bottom:.75rem}}
img{{max-width:100%;border-radius:8px}} table{{width:100%;border-collapse:collapse}}
@media print{{body{{padding:0}}.card{{break-inside:avoid}}}}
</style></head><body><div class="container">
<h1>DeepFake Detection Report</h1><p style="color:#64748b">Yermandy CLIP &mdash; {ts}</p>
<div class="v {v}">{v.upper()}</div>
<p style="font-size:1.2rem">P(Fake)={pct:.1f}% &nbsp; {pred.get("inference_time",0):.2f}s</p>
<div class="grid"><div class="card"><h3>Image</h3><img src="data:image/png;base64,{img_b64}" style="width:100%"></div>
<div class="card"><h3>Grad-CAM</h3><img src="data:image/png;base64,{grad_b64}" style="width:100%"><p style="font-size:.8rem;color:#94a3b8">Red = model focus</p></div></div>
</div></body></html>"""

@asynccontextmanager
async def lifespan(app):
    logger.info("Starting...")
    try: load_model()
    except Exception as e: logger.error("Preload: %s", e)
    try: load_v4_models()
    except Exception as e: logger.error("Preload v4: %s", e)
    yield

app = FastAPI(title="DeepFake Detection", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

HERE = os.path.dirname(os.path.abspath(__file__))
HTML_PATH = os.path.join(HERE, "frontend.html")
if os.path.exists(HTML_PATH):
    with open(HTML_PATH, "r", encoding="utf-8") as f: HTML_INDEX = f.read()
else:
    HTML_INDEX = "<html><body><h1>frontend.html not found</h1></body></html>"

@app.get("/", response_class=HTMLResponse)
async def index(): return HTML_INDEX

@app.get("/health")
async def health():
    return {"status": "healthy" if model_loaded else "loading",
            "loaded": model_loaded,
            "v4_f_loaded": v4_f_model is not None,
            "v4_r_loaded": v4_r_model is not None}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    global model, preprocessing_fn, v4_f_model, v4_f_preprocessing_fn, v4_r_model, v4_r_preprocessing_fn
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    try:
        c = await file.read(); img = Image.open(io.BytesIO(c)).convert("RGB")
    except Exception as e: raise HTTPException(400, f"Image: {e}")
    t0 = time.time()
    try:
        pf = run_inference(img)
        v = "fake" if pf >= 0.10 else "real"
        el = time.time() - t0
        logger.info("P(Fake)=%.4f %s %.2fs", pf, v, el)
        # v4 双模型指纹：检测是否被攻击
        atk_hint, atk_detected, atk_original = "unknown", False, "unknown"
        v4_f_p, v4_r_p = None, None
        try:
            if v4_f_model is None or v4_r_model is None:
                load_v4_models()
            if v4_f_model is not None and v4_r_model is not None:
                t_f = v4_f_preprocessing_fn(img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    v4_f_p = v4_f_model(t_f).logits_labels.softmax(dim=1)[0, 1].item()
                t_r = v4_r_preprocessing_fn(img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
                with torch.inference_mode():
                    v4_r_p = v4_r_model(t_r).logits_labels.softmax(dim=1)[0, 1].item()
                atk_hint, atk_detected, atk_original = _detect_attack(v4_f_p, v4_r_p)
        except Exception as e:
            logger.warning("V4 fingerprint skipped: %s", e)
        b = io.BytesIO(); img.save(b, format="PNG")
        return {"model":"FB LN v2","probability":round(pf,4),"verdict":v,
                "inference_time":round(el,3),"filename":file.filename,"image_b64":base64.b64encode(b.getvalue()).decode(),
                "v4_f_p": round(v4_f_p, 4) if v4_f_p is not None else None,
                "v4_r_p": round(v4_r_p, 4) if v4_r_p is not None else None,
                "attack_detected": atk_detected,
                "attack_type": atk_hint,
                "likely_original": atk_original}
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, f"Error: {e}")

# ─── v4 双模型推理 & 指纹识别 ─────────────────────────────

@app.post("/predict/v4")
async def predict_v4(file: UploadFile = File(...)):
    """使用 v4 model_r（最佳防御模型）做推理"""
    global v4_r_model, v4_r_preprocessing_fn
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    if v4_r_model is None:
        try: load_v4_models()
        except Exception as e: raise HTTPException(503, f"V4 model: {e}")
    try:
        c = await file.read(); img = Image.open(io.BytesIO(c)).convert("RGB")
    except Exception as e: raise HTTPException(400, f"Image: {e}")
    t0 = time.time()
    try:
        t = v4_r_preprocessing_fn(img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
        with torch.inference_mode(): o = v4_r_model(t)
        pf = o.logits_labels.softmax(dim=1)[0, 1].item()
        el = time.time() - t0; v = "fake" if pf >= 0.5 else "real"
        logger.info("[v4_r] P(Fake)=%.4f %s %.2fs", pf, v, el)
        b = io.BytesIO(); img.save(b, format="PNG")
        return {"model":"V4 model_r","probability":round(pf,4),"verdict":v,
                "inference_time":round(el,3),"filename":file.filename,"image_b64":base64.b64encode(b.getvalue()).decode()}
    except HTTPException: raise
    except Exception as e: raise HTTPException(500, f"Error: {e}")

@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    global model, preprocessing_fn, v4_f_model, v4_f_preprocessing_fn, v4_r_model, v4_r_preprocessing_fn
    if not file.content_type or not file.content_type.startswith("image/"): raise HTTPException(400, "Only images")
    c = await file.read(); img = Image.open(io.BytesIO(c)).convert("RGB")
    t0 = time.time()
    pf = run_inference(img)
    v = "fake" if pf >= 0.10 else "real"
    el = time.time() - t0
    pred = {"model":"FB LN v2","probability":round(pf,4),"verdict":v,"inference_time":round(el,3)}
    # v4 双模型指纹：检测是否被攻击
    atk_hint, atk_detected, atk_original = "unknown", False, "unknown"
    v4_f_p, v4_r_p = None, None
    try:
        if v4_f_model is None or v4_r_model is None:
            load_v4_models()
        if v4_f_model is not None and v4_r_model is not None:
            t_f = v4_f_preprocessing_fn(img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
            with torch.inference_mode():
                v4_f_p = v4_f_model(t_f).logits_labels.softmax(dim=1)[0, 1].item()
            t_r = v4_r_preprocessing_fn(img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
            with torch.inference_mode():
                v4_r_p = v4_r_model(t_r).logits_labels.softmax(dim=1)[0, 1].item()
            atk_hint, atk_detected, atk_original = _detect_attack(v4_f_p, v4_r_p)
    except Exception as e:
        logger.warning("V4 fingerprint skipped in analyze: %s", e)
    try:
        cam = compute_gradcam(img)
        gb = overlay_heatmap(img, cam[0], cam[1], cam[2]) if cam else None
        hb = None
        if cam:
            import numpy as np, matplotlib.cm as mpl_cm
            raw_hm = np.uint8(255 * mpl_cm.coolwarm(cam[0]))[:,:,:3]
            raw_pil = Image.fromarray(raw_hm)
            b1 = io.BytesIO(); raw_pil.save(b1, format="PNG"); hb = base64.b64encode(b1.getvalue()).decode()
    except Exception:
        gb = None
    try: eb = compute_ela(img)
    except Exception: eb = None
    buf = io.BytesIO(); img.save(buf, format="PNG")
    ib = base64.b64encode(buf.getvalue()).decode()
    return {"prediction":pred,"gradcam_b64":gb,"heatmap_b64":hb,"ela_b64":eb,"image_b64":ib,"filename":file.filename,
            "v4_f_p": round(v4_f_p, 4) if v4_f_p is not None else None,
            "v4_r_p": round(v4_r_p, 4) if v4_r_p is not None else None,
            "attack_detected": atk_detected,
            "attack_type": atk_hint,
            "likely_original": atk_original}

@app.post("/defense_compare")
async def defense_compare(
    file: UploadFile = File(...),
    attack_type: str = "mi_fgsm",
    epsilon: float = 8.0,
    alpha: float = 2.0,
    steps: int = 10,
    momentum: float = 1.0,
    threshold: float = 0.3,
    top_k: int = 3,
):
    global model, preprocessing_fn, v4_f_model, v4_f_preprocessing_fn, v4_r_model, v4_r_preprocessing_fn
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    if model is None:
        try: load_model()
        except Exception as e: raise HTTPException(503, f"Model: {e}")
    if v4_f_model is None or v4_r_model is None:
        try: load_v4_models()
        except Exception as e: raise HTTPException(503, f"V4 models: {e}")

    c = await file.read()
    pil_img = Image.open(io.BytesIO(c)).convert("RGB")

    from src.attacks import pil_to_tensor, tensor_to_b64, differentiable_preprocess
    CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
    CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]

    try:
        models_to_test = {
            "original": (model, preprocessing_fn),
            "v4_model_f": (v4_f_model, v4_f_preprocessing_fn),
            "v4_model_r": (v4_r_model, v4_r_preprocessing_fn),
        }

        clean_results = {}
        for name, (m, pfn) in models_to_test.items():
            t = pfn(pil_img).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                o = m(t)
            pf = o.logits_labels.softmax(dim=1)[0, 1].item()
            clean_results[name] = {"p_fake": round(pf, 4), "verdict": "fake" if pf >= 0.10 else "real"}

        v_before = clean_results["original"]["verdict"]
        attack_target = "reduce_fake" if v_before == "fake" else "increase_fake"
        direction = -1.0 if attack_target == "reduce_fake" else 1.0

        x_orig = pil_to_tensor(pil_img).to(DEVICE)
        eps_norm = epsilon / 255.0
        alpha_norm = alpha / 255.0

        if attack_type == "mi_fgsm":
            from src.attacks import mi_fgsm_attack
            for p in model.parameters(): p.requires_grad_(False)
            mi_res = mi_fgsm_attack(
                model=model, preprocess_fn=preprocessing_fn, pil_image=pil_img, device=DEVICE,
                epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
                momentum=float(momentum), target=str(attack_target),
            )
            adv_bytes = base64.b64decode(mi_res["image_b64"])
            adv_pil = Image.open(io.BytesIO(adv_bytes)).convert("RGB")
            mi_res.pop("image_b64", None)
            mi_res.pop("diff_b64", None)
        elif attack_type == "heatmap":
            from src.attacks import heatmap_pgd_attack
            for p in model.parameters(): p.requires_grad_(False)
            hm_res = heatmap_pgd_attack(
                model=model, preprocess_fn=preprocessing_fn, pil_image=pil_img, device=DEVICE,
                epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
                threshold=float(threshold), target=str(attack_target),
            )
            adv_bytes = base64.b64decode(hm_res["image_b64"])
            adv_pil = Image.open(io.BytesIO(adv_bytes)).convert("RGB")
            hm_res.pop("image_b64", None)
            hm_res.pop("diff_b64", None)
            hm_res.pop("mask_b64", None)
        elif attack_type == "asma":
            face_parser_local = None
            if face_parser_local is None:
                from src.attacks.face_parser import FaceParser as _FP
                face_parser_local = _FP(device=str(DEVICE))
                logger.info("FaceParser initialized for defense_compare")
            from src.attacks import asma_attack
            for p in model.parameters(): p.requires_grad_(False)
            asma_res = asma_attack(
                model=model, preprocess_fn=preprocessing_fn, pil_image=pil_img,
                face_parser=face_parser_local, device=DEVICE,
                epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
                top_k=int(top_k), target=str(attack_target),
            )
            adv_bytes = base64.b64decode(asma_res["image_b64"])
            adv_pil = Image.open(io.BytesIO(adv_bytes)).convert("RGB")
            asma_res.pop("image_b64", None)
            asma_res.pop("diff_b64", None)
            asma_res.pop("mask_b64", None)
        else:
            raise HTTPException(400, f"Unknown attack_type: {attack_type}")

        adv_results = {}
        for name, (m, pfn) in models_to_test.items():
            t = pfn(adv_pil).unsqueeze(0).to(DEVICE)
            with torch.inference_mode():
                o = m(t)
            pf = o.logits_labels.softmax(dim=1)[0, 1].item()
            adv_results[name] = {"p_fake": round(pf, 4), "verdict": "fake" if pf >= 0.10 else "real"}

        orig_attacked = clean_results["original"]["verdict"] != adv_results["original"]["verdict"]
        comparison = {}
        for name in models_to_test:
            before_v = clean_results[name]["verdict"]
            after_v = adv_results[name]["verdict"]
            attacked = before_v != after_v
            defended = (name != "original") and orig_attacked and not attacked
            comparison[name] = {
                "before": clean_results[name]["p_fake"],
                "after": adv_results[name]["p_fake"],
                "verdict_before": before_v,
                "verdict_after": after_v,
                "attacked": attacked,
                "defended": defended,
            }

        diff_b64 = tensor_to_b64(torch.clamp(
            (pil_to_tensor(adv_pil).to(DEVICE) - x_orig).abs() * 5.0, 0, 1
        ))
        adv_b64 = tensor_to_b64(pil_to_tensor(adv_pil).to(DEVICE))

        return {
            "comparison": comparison,
            "attack": {
                "type": attack_type,
                "epsilon": epsilon,
                "alpha": alpha,
                "steps": steps,
                "target": attack_target,
                "image_b64": adv_b64,
                "diff_b64": diff_b64,
                "details": hm_res if attack_type == "heatmap" else (asma_res if attack_type == "asma" else {}),
            },
            "original_verdict": v_before,
        }
    except Exception as e:
        logger.exception("Defense comparison failed")
        raise HTTPException(500, str(e))

@app.post("/report")
async def generate_report(file: UploadFile = File(...)):
    d = await analyze_image(file)
    h = report_html(d["prediction"], d.get("gradcam_b64",""), d.get("image_b64",""))
    return HTMLResponse(content=h, media_type="text/html")

# ─── 攻击端点：在对抗样本上同时输出 v4 结果 ─────────────────

def _run_v4_on_img(pil_img):
    """在单张 PIL 图上跑 v4_f 和 v4_r 推理，返回 (pf_f, pf_r) 或 (None, None)"""
    global v4_f_model, v4_f_preprocessing_fn, v4_r_model, v4_r_preprocessing_fn
    if v4_f_model is None or v4_r_model is None:
        try: load_v4_models()
        except: return None, None
    if v4_f_model is None or v4_r_model is None:
        return None, None
    t_f = v4_f_preprocessing_fn(pil_img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        pf_f = v4_f_model(t_f).logits_labels.softmax(dim=1)[0, 1].item()
    t_r = v4_r_preprocessing_fn(pil_img).unsqueeze(0).to(DEVICE).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode():
        pf_r = v4_r_model(t_r).logits_labels.softmax(dim=1)[0, 1].item()
    return pf_f, pf_r

@app.post("/attack")
async def heatmap_attack(
    file: UploadFile = File(...),
    epsilon: float = 8.0,
    alpha: float = 2.0,
    steps: int = 7,
    threshold: float = 0.3,
    target: str = "reduce_fake",
    model_name: str = Query(""),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    c = await file.read()
    img = Image.open(io.BytesIO(c)).convert("RGB")
    try:
        # 使用当前 tier 的 FB 模型
        if model is None:
            load_model()
        atk_model, atk_pfn = model, preprocessing_fn

        from src.attacks import heatmap_pgd_attack
        for p in atk_model.parameters(): p.requires_grad_(False)
        result = heatmap_pgd_attack(
            model=atk_model, preprocess_fn=atk_pfn, pil_image=img, device=DEVICE,
            epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
            threshold=float(threshold), target=str(target),
        )
        # 对抗样本上跑 v4 双模型
        adv_pil = Image.open(io.BytesIO(base64.b64decode(result["image_b64"]))).convert("RGB")
        pf_f, pf_r = _run_v4_on_img(adv_pil)
        result["v4_f_p"] = round(pf_f, 4) if pf_f is not None else None
        result["v4_r_p"] = round(pf_r, 4) if pf_r is not None else None
        result["filename"] = file.filename
        return result
    except Exception as e:
        logger.exception("Attack failed")
        raise HTTPException(500, str(e))

@app.post("/attack/transfer")
async def transfer_attack(
    file: UploadFile = File(...),
    epsilon: float = 8.0,
    alpha: float = 2.0,
    steps: int = 7,
    momentum: float = 1.0,
    target: str = "reduce_fake",
    model_name: str = Query(""),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    c = await file.read()
    img = Image.open(io.BytesIO(c)).convert("RGB")
    try:
        if model is None:
            load_model()
        atk_model, atk_pfn = model, preprocessing_fn
        from src.attacks import mi_fgsm_attack
        for p in atk_model.parameters(): p.requires_grad_(False)
        result = mi_fgsm_attack(
            model=atk_model, preprocess_fn=atk_pfn, pil_image=img, device=DEVICE,
            epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
            momentum=float(momentum), target=str(target),
        )
        # 对抗样本上跑 v4 双模型
        adv_pil = Image.open(io.BytesIO(base64.b64decode(result["image_b64"]))).convert("RGB")
        pf_f, pf_r = _run_v4_on_img(adv_pil)
        result["v4_f_p"] = round(pf_f, 4) if pf_f is not None else None
        result["v4_r_p"] = round(pf_r, 4) if pf_r is not None else None
        result["filename"] = file.filename
        return result
    except Exception as e:
        logger.exception("MI-FGSM attack failed")
        raise HTTPException(500, str(e))

@app.post("/attack/asma")
async def asma_attack_endpoint(
    file: UploadFile = File(...),
    epsilon: float = 8.0,
    alpha: float = 2.0,
    steps: int = 7,
    top_k: int = 3,
    attack_regions: str = "",
    target: str = "reduce_fake",
    use_de: bool = False,
    de_pop: int = 10,
    de_gen: int = 20,
    use_text: bool = False,
    lambda_text: float = 0.5,
    model_name: str = Query(""),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "Only images")
    c = await file.read()
    img = Image.open(io.BytesIO(c)).convert("RGB")
    try:
        if model is None:
            load_model()
        atk_model, atk_pfn = model, preprocessing_fn
        from src.attacks.face_parser import FaceParser as _FP
        fp_local = _FP(device=str(DEVICE))
        logger.info("FaceParser initialized")
        from src.attacks import asma_attack
        for p in atk_model.parameters(): p.requires_grad_(False)
        region_list = [r.strip() for r in attack_regions.split(",") if r.strip()] if attack_regions else None
        text_guidance_instance = None
        if use_text:
            from src.attacks.clip_text import CLIPTextGuidance
            text_guidance_instance = CLIPTextGuidance(device=str(DEVICE))
        result = asma_attack(
            model=atk_model, preprocess_fn=atk_pfn, pil_image=img,
            face_parser=fp_local, device=DEVICE,
            epsilon=float(epsilon), alpha=float(alpha), steps=int(steps),
            top_k=int(top_k), attack_regions=region_list, target=str(target),
            use_de=use_de, de_pop=de_pop, de_gen=de_gen,
            use_text=use_text, text_guidance=text_guidance_instance, lambda_text=lambda_text,
        )
        # 对抗样本上跑 v4 双模型
        adv_pil = Image.open(io.BytesIO(base64.b64decode(result["image_b64"]))).convert("RGB")
        pf_f, pf_r = _run_v4_on_img(adv_pil)
        result["v4_f_p"] = round(pf_f, 4) if pf_f is not None else None
        result["v4_r_p"] = round(pf_r, 4) if pf_r is not None else None
        result["filename"] = file.filename
        return result
    except Exception as e:
        logger.exception("ASMA attack failed")
        raise HTTPException(500, str(e))

if __name__ == "__main__":
    print(f"http://0.0.0.0:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT)