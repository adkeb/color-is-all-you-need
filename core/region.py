"""
显著性检测模块
==============
接口:
  from region import detect_saliency
  mask_b = detect_saliency(img_bgr)       # H×W bool, True=前景
"""
import cv2, numpy as np, os

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
ONNX_PATH = os.path.join(MODEL_DIR, "IS-Net-Anime", "onnx", "model.onnx")

from core.config import SALIENCY_THRESHOLD

# ── ONNX 会话缓存 ──
_onnx_session = None

def _get_onnx_session():
    global _onnx_session
    if _onnx_session is not None: return _onnx_session
    import onnxruntime as ort
    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(f"显著性模型未找到: {ONNX_PATH}")
    providers = []
    if 'CUDAExecutionProvider' in ort.get_available_providers():
        providers.append('CUDAExecutionProvider')
    providers.append('CPUExecutionProvider')
    _onnx_session = ort.InferenceSession(ONNX_PATH, providers=providers)
    return _onnx_session

def _preprocess(image, size=1024):
    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = int(h*scale), int(w*scale)
    r = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return cv2.copyMakeBorder(r, 0, size-nh, 0, size-nw, cv2.BORDER_CONSTANT, value=0), (h,w), (nh,nw)

def _postprocess(mask, orig_shape, content_shape):
    h,w = orig_shape; nh,nw = content_shape
    return cv2.resize(mask[:nh,:nw], (w,h), interpolation=cv2.INTER_LINEAR)

def detect_saliency(img_bgr):
    """返回 H×W bool, True=前景主体"""
    sess = _get_onnx_session()
    # BGR→RGB (cv2读入BGR, 模型期望RGB)
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    proc, orig, cont = _preprocess(img_rgb, 1024)
    inp = proc.astype(np.float32).transpose(2,0,1)[np.newaxis,...] / 255.0
    mean = np.array([0.485,0.456,0.406], dtype=np.float32).reshape(1,3,1,1)
    std = np.array([0.229,0.224,0.225], dtype=np.float32).reshape(1,3,1,1)
    mask = sess.run(None, {"img": (inp-mean)/std})[0][0,0]
    mask = _postprocess(mask, orig, cont)
    _, binary = cv2.threshold((mask*255).astype(np.uint8), SALIENCY_THRESHOLD, 255, cv2.THRESH_BINARY)
    contours,_ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled > 0
