# run_faceqnet_directml.py — YuNet + FaceQnet (ONNX/DirectML) com crops e benchmark
import os, csv, json, time, argparse
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort

# ====== CAMINHOS ABSOLUTOS ======
ROOT        = Path(__file__).resolve().parent
MODEL_PATH  = ROOT / "faceqnet_v1.onnx"      # FaceQnet (qualidade) — já convertido para ONNX
IMG_DIR     = ROOT / "imagem_analisar"       # pasta de entrada
CROPS_DIR   = ROOT / "imagem_analisar_crops" # pasta base p/ crops
RUN_TAG     = time.strftime("%Y%m%d-%H%M%S") # subpasta por execução

# ====== CONFIG GERAL ======
EXTS         = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SAVE_CROPS   = True
RESIZE_TO    = (224, 224)       # entrada do FaceQnet
FACE_MARGIN  = 0.25             # margem no recorte
SQUARE_CROP  = True             # manter recorte quadrado
TOPK_FACES   = 1                # quantas faces por imagem avaliar

# ====== YuNet (detector facial) ======
# Baixe o arquivo do OpenCV Zoo e coloque aqui:
YUNET_PATH   = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_SCORE_TH = 0.60
YUNET_NMS_TH   = 0.30
YUNET_TOPK     = 500            # máx. candidatos por imagem

# ===== utils =====
def ensure_dir(p: Path): p.mkdir(parents=True, exist_ok=True)

def safe_bbox(x1, y1, x2, y2, W, H):
    x1 = max(0, min(int(x1), W-1)); y1 = max(0, min(int(y1), H-1))
    x2 = max(0, min(int(x2), W-1)); y2 = max(0, min(int(y2), H-1))
    if x2 <= x1: x2 = min(W-1, x1+1)
    if y2 <= y1: y2 = min(H-1, y1+1)
    return x1, y1, x2, y2

def expand_bbox(x, y, w, h, W, H, margin=0.20):
    cx, cy = x + w/2, y + h/2
    w2, h2 = w * (1 + 2*margin), h * (1 + 2*margin)
    x1, y1 = cx - w2/2, cy - h2/2
    x2, y2 = cx + w2/2, cy + h2/2
    return safe_bbox(x1, y1, x2, y2, W, H)

def crop_square_around(x1, y1, x2, y2, W, H, margin=0.25):
    cx = (x1 + x2)//2; cy = (y1 + y2)//2
    side = int(round(max(x2-x1, y2-y1) * (1 + 2*margin)))
    x1s = max(0, cx - side//2); y1s = max(0, cy - side//2)
    x2s = min(W, x1s + side);     y2s = min(H, y1s + side)
    x1s = max(0, x2s - side);     y1s = max(0, y2s - side)
    if x2s <= x1s+1 or y2s <= y1s+1:
        x1s, y1s, x2s, y2s = 0, 0, W, H
    return x1s, y1s, x2s, y2s

def clahe_bgr(bgr):
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l,a,b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(l)
    return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)

def rank_boxes(boxes, W, H):
    # boxes: (x,y,w,h,score)
    scored = []
    icx, icy = W/2, H/2
    diag = (W**2 + H**2) ** 0.5
    for (x,y,w,h,c) in boxes:
        area = (w*h) / float(W*H)
        cx, cy = x+w/2, y+h/2
        center = 1.0 - ( ((cx-icx)**2 + (cy-icy)**2) ** 0.5 )/diag
        aspect = w / float(h+1e-6)
        aspect_pen = 1.0 - min(abs(aspect-1.1)/1.1, 1.0)  # favorece ~1.1
        score = area * max(center,0) * max(aspect_pen,0) * max(float(c),0.01)
        scored.append((score, (x,y,w,h,c)))
    scored.sort(reverse=True, key=lambda t: t[0])
    return [b for _,b in scored]

def crop_is_bad(bgr_crop):
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    m, s = float(np.mean(gray)), float(np.std(gray))
    lap = cv2.Laplacian(gray, cv2.CV_64F).var()
    if m < 18 or m > 240: return True
    if s < 12: return True
    if lap < 25: return True
    return False

# ===== YuNet detector =====
_YUNET = None
def get_yunet():
    global _YUNET
    if _YUNET is None:
        if not YUNET_PATH.exists():
            raise SystemExit(f"Modelo YuNet não encontrado: {YUNET_PATH}")
        # backend/target: CPU (estável). Se tiver OpenCL, pode testar DNN_TARGET_OPENCL.
        _YUNET = cv2.FaceDetectorYN_create(
            model=str(YUNET_PATH),
            config="",
            input_size=(320, 320),  # placeholder; vai ser atualizado por imagem
            score_threshold=YUNET_SCORE_TH,
            nms_threshold=YUNET_NMS_TH,
            top_k=YUNET_TOPK
        )
    return _YUNET

def detect_faces_yunet(bgr):
    yunet = get_yunet()
    H, W = bgr.shape[:2]
    # opcional: melhorar contraste ajuda em backlight
    bgr_in = clahe_bgr(bgr)
    yunet.setInputSize((W, H))
    ok, faces = yunet.detect(bgr_in)
    boxes = []
    if ok and faces is not None:
        # faces: Nx15 -> x, y, w, h, 5*2 lmk, score
        for f in faces:
            x, y, w, h, score = f[0], f[1], f[2], f[3], f[14]
            if score < YUNET_SCORE_TH: 
                continue
            if w <= 0 or h <= 0:
                continue
            if (w*h) < 0.03 * (W*H):  # área mínima relativa
                continue
            boxes.append((int(x), int(y), int(w), int(h), float(score)))
    return rank_boxes(boxes, W, H)

# ===== pré-processamento/inferência =====
def load_bgr(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {path}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def preprocess_for_faceqnet(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    face = cv2.resize(rgb, RESIZE_TO, interpolation=cv2.INTER_AREA)
    x = face.astype(np.float32) / 255.0
    return x[None, ...]  # [1,224,224,3]

def make_session(device: str, no_fallback: bool):
    if device == "cpu":
        providers = ["CPUExecutionProvider"]
    elif device == "gpu":
        providers = [("DmlExecutionProvider", {"device_id": 0})] if no_fallback \
                    else [("DmlExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
    else:
        raise ValueError("device deve ser 'gpu' ou 'cpu'")
    return ort.InferenceSession(str(MODEL_PATH), providers=providers)

def run_mode(device_label: str, no_fallback: bool, save_outputs: bool, crops_out: Path, topk: int):
    files = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in EXTS]
    files.sort(key=lambda p: p.name)

    sess = make_session(device_label, no_fallback=no_fallback)
    print(f"\n=== MODO: {device_label.upper()} {'(no-fallback)' if (device_label=='gpu' and no_fallback) else ''} ===")
    print("Providers usados:", sess.get_providers())
    print("Detector: YuNet")
    print("Crops em:", crops_out if (SAVE_CROPS and save_outputs) else "(não salvar)")

    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    suffix = f"_{device_label}_{RUN_TAG}"
    out_csv = ROOT / f"imagem_analisar_results{suffix}.csv"
    out_json = ROOT / f"imagem_analisar_results{suffix}.json"

    rows = []
    faces_count = 0
    t_inf_total = 0.0
    t_pipe_total = 0.0
    saved_crops = 0

    # warmup
    if files:
        bgr0 = load_bgr(files[0])
        arr0 = preprocess_for_faceqnet(bgr0)
        try: _ = sess.run([out_name], {inp_name: arr0})
        except Exception: pass

    if SAVE_CROPS and save_outputs: ensure_dir(crops_out)

    for img_path in files:
        t_pipe0 = time.perf_counter()
        bgr = load_bgr(img_path)
        H, W = bgr.shape[:2]

        boxes = detect_faces_yunet(bgr)
        if not boxes:
            boxes = [(0,0,W,H,1.0)]  # fallback: imagem inteira

        used = 0
        for (x,y,w,h,c) in boxes:
            if SQUARE_CROP:
                x1,y1,x2,y2 = crop_square_around(x,y,x+w,y+h,W,H,margin=FACE_MARGIN)
            else:
                x1,y1,x2,y2 = expand_bbox(x,y,w,h,W,H,margin=FACE_MARGIN)

            crop = bgr[y1:y2, x1:x2].copy()
            if crop_is_bad(crop):
                continue

            used += 1
            if SAVE_CROPS and save_outputs:
                out_name_img = f"{img_path.stem}_face{used}{suffix}.jpg"
                cv2.imwrite(str(crops_out / out_name_img), crop)
                saved_crops += 1

            arr = preprocess_for_faceqnet(crop)
            t0 = time.perf_counter()
            ypred = sess.run([out_name], {inp_name: arr})[0]
            t_inf = time.perf_counter() - t0
            score = float(np.squeeze(ypred))

            t_inf_total += t_inf
            faces_count += 1

            rows.append({
                "filename": img_path.name,
                "face_index": used,
                "x": x, "y": y, "w": w, "h": h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "conf": round(float(c),4),
                "score": score,
                "status": "ok",
                "device": device_label,
                "detector": "yunet"
            })

            if used >= max(1, topk):
                break

        # se nenhum candidato passou, avalie a imagem inteira e salve
        if used == 0:
            if SAVE_CROPS and save_outputs:
                out_name_img = f"{img_path.stem}_fallback_full{suffix}.jpg"
                cv2.imwrite(str(crops_out / out_name_img), bgr)
                saved_crops += 1
            arr = preprocess_for_faceqnet(bgr)
            t0 = time.perf_counter()
            ypred = sess.run([out_name], {inp_name: arr})[0]
            t_inf = time.perf_counter() - t0
            score = float(np.squeeze(ypred))
            t_inf_total += t_inf
            faces_count += 1
            rows.append({
                "filename": img_path.name, "face_index": 1,
                "x": 0, "y": 0, "w": W, "h": H,
                "x1": 0, "y1": 0, "x2": W, "y2": H,
                "conf": 0.0, "score": score, "status": "fallback_full",
                "device": device_label, "detector": "none"
            })

        t_pipe_total += (time.perf_counter() - t_pipe0)

    # salvar resultados
    if save_outputs:
        with out_csv.open("w", newline="", encoding="utf-8") as f:
            cols = ["filename","face_index","x","y","w","h","x1","y1","x2","y2",
                    "conf","score","status","device","detector"]
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        print(f"Salvo: {out_csv}")
        print(f"Salvo: {out_json}")

    imgs_count = len(files)
    ms = lambda s: 1000.0 * s
    inf_ms_mean = ms(t_inf_total / max(faces_count, 1))
    pipe_ms_mean = ms(t_pipe_total / max(imgs_count, 1))
    fps = faces_count / t_inf_total if t_inf_total > 0 else 0.0

    print(f"Imagens: {imgs_count} | Faces: {faces_count} | Crops salvos: {saved_crops}")
    print(f"Tempo médio INFERÊNCIA/face: {inf_ms_mean:.2f} ms  (~{fps:.2f} faces/s)")
    print(f"Tempo médio PIPELINE/imagem: {pipe_ms_mean:.2f} ms")
    if SAVE_CROPS and save_outputs:
        print(f"Crops desta execução: {crops_out}")

    return {"device": device_label, "imgs": imgs_count, "faces": faces_count,
            "inf_ms_mean": inf_ms_mean, "pipe_ms_mean": pipe_ms_mean, "faces_per_sec": fps}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", choices=["gpu","cpu","both"], default="both",
                    help="gpu/cpu/both (default: both)")
    ap.add_argument("--no-fallback", action="store_true",
                    help="No modo GPU, não usar CPU como fallback (pode falhar).")
    ap.add_argument("--no-save", action="store_true",
                    help="Não salvar CSV/JSON/crops (apenas benchmark).")
    ap.add_argument("--topk", type=int, default=TOPK_FACES,
                    help="Quantas faces por imagem avaliar (default: 1).")
    args = ap.parse_args()

    if not MODEL_PATH.exists():
        raise SystemExit(f"Modelo ONNX não encontrado: {MODEL_PATH}")
    if not IMG_DIR.exists():
        raise SystemExit(f"Pasta de imagens não existe: {IMG_DIR}")
    if not YUNET_PATH.exists():
        raise SystemExit(f"YuNet não encontrado: {YUNET_PATH}")

    crops_out = CROPS_DIR / RUN_TAG if (SAVE_CROPS and not args.no_save) else CROPS_DIR

    if args.device in ("gpu","both"):
        run_mode("gpu", no_fallback=args.no_fallback, save_outputs=not args.no_save,
                 crops_out=crops_out, topk=args.topk)
    if args.device in ("cpu","both"):
        run_mode("cpu", no_fallback=False, save_outputs=not args.no_save,
                 crops_out=crops_out, topk=args.topk)

if __name__ == "__main__":
    main()
