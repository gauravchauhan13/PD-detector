import base64, json
import numpy as np, cv2
from utils.common import DRAW_MODEL, DRAW_META
_m = None
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def status():
    return {"trained": DRAW_MODEL.exists(), "metrics": json.loads(DRAW_META.read_text()) if DRAW_META.exists() else None}

def score_from_prob(p):  # project-defined mapping, not a clinical scale
    return int(min(4, p // 0.2))

def load_image(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None: raise ValueError("Unreadable image")
    return img

def preprocess(img, size=224):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.GaussianBlur(g, (5, 5), 0)
    bg = cv2.medianBlur(g, 51)                       # illumination correction
    g = cv2.normalize(cv2.divide(g, bg, scale=255), None, 0, 255, cv2.NORM_MINMAX)
    ys, xs = np.where(g < 128)                       # crop to drawing
    if len(xs) > 50:
        m = 10; g = g[max(ys.min() - m, 0):ys.max() + m, max(xs.min() - m, 0):xs.max() + m]
    h, w = g.shape; s = max(h, w); pad = np.full((s, s), 255, np.uint8)
    pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = g
    return cv2.resize(pad, (size, size), interpolation=cv2.INTER_AREA)

def predict(data: bytes):
    if not DRAW_MODEL.exists(): return None
    import torch, torchvision
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    global _m
    if _m is None:
        m = torchvision.models.efficientnet_b0()
        m.classifier[1] = torch.nn.Linear(m.classifier[1].in_features, 1)
        m.load_state_dict(torch.load(DRAW_MODEL, map_location="cpu")); _m = m.eval()
    g = preprocess(load_image(data))
    rgb = np.stack([g] * 3, -1).astype(np.float32) / 255
    x = torch.tensor(((rgb - MEAN) / STD).transpose(2, 0, 1)[None], dtype=torch.float32)
    with torch.no_grad(): p = float(torch.sigmoid(_m(x))[0, 0])
    cam = GradCAM(model=_m, target_layers=[_m.features[-1]])
    heat = cam(input_tensor=x, targets=None)[0]
    over = show_cam_on_image(rgb, heat, use_rgb=True)
    enc = lambda a: base64.b64encode(cv2.imencode(".png", cv2.cvtColor(a, cv2.COLOR_RGB2BGR))[1]).decode()
    return {"probability": p, "score": score_from_prob(p), "processed": enc((rgb * 255).astype(np.uint8)), "gradcam": enc(over)}
