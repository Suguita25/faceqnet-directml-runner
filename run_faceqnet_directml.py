# run_faceqnet_directml.py
import os, csv, json
from pathlib import Path
import numpy as np
import cv2
import onnxruntime as ort

# ====== CONFIG ======
MODEL_PATH   = Path("faceqnet_v1.onnx")         # modelo ONNX gerado
IMG_DIR      = Path("imagem_analisar")          # pasta de entrada (todas as imagens)
EXTS         = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
OUT_CSV      = Path("imagem_analisar_results.csv")
OUT_JSON     = Path("imagem_analisar_results.json")
SAVE_CROPS   = True                              # salvar recortes?
CROPS_DIR    = Path("imagem_analisar_crops")     # onde salvar recortes (se SAVE_CROPS=True)
RESIZE_TO    = (224, 224)                        # entrada do FaceQnet
FACE_MARGIN  = 0.15                              # margem extra ao redor do rosto (15%)

# ====== utils ======
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def safe_bbox(x1, y1, x2, y2, W, H):
    x1 = max(0, min(x1, W-1)); y1 = max(0, min(y1, H-1))
    x2 = max(0, min(x2, W-1)); y2 = max(0, min(y2, H-1))
    if x2 <= x1: x2 = min(W-1, x1+1)
    if y2 <= y1: y2 = min(H-1, y1+1)
    return x1, y1, x2, y2

def expand_bbox(x, y, w, h, W, H, margin=0.15):
    cx, cy = x + w/2, y + h/2
    w2, h2 = w * (1 + 2*margin), h * (1 + 2*margin)
    x1, y1 = int(round(cx - w2/2)), int(round(cy - h2/2))
    x2, y2 = int(round(cx + w2/2)), int(round(cy + h2/2))
    return safe_bbox(x1, y1, x2, y2, W, H)

def load_bgr(path: Path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Não consegui abrir a imagem: {path}")
    # normalizar para 3 canais BGR
    if img.ndim == 2:  # grayscale -> BGR
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:  # BGRA -> BGR
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def preprocess_for_faceqnet(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    face = cv2.resize(rgb, RESIZE_TO, interpolation=cv2.INTER_AREA)
    x = face.astype(np.float32) / 255.0
    return x[None, ...]  # [1,224,224,3]

def detect_faces_haar(bgr, scaleFactor=1.1, minNeighbors=5, minSize=(64,64)):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)
    if face_cascade.empty():
        raise RuntimeError("Falha ao carregar Haar Cascade. Verifique instalação do OpenCV.")
    faces = face_cascade.detectMultiScale(gray, scaleFactor=scaleFactor,
                                          minNeighbors=minNeighbors, minSize=minSize)
    # retorna lista de (x,y,w,h)
    return [(int(x), int(y), int(w), int(h)) for (x,y,w,h) in faces]

# ====== main ======
def main():
    if not MODEL_PATH.exists():
        raise SystemExit(f"Modelo ONNX não encontrado: {MODEL_PATH.resolve()}")
    if not IMG_DIR.exists():
        raise SystemExit(f"Pasta de imagens não existe: {IMG_DIR.resolve()}")

    files = [p for p in IMG_DIR.iterdir() if p.suffix.lower() in EXTS]
    if not files:
        raise SystemExit(f"Nenhuma imagem encontrada em {IMG_DIR.resolve()} (extensões: {sorted(EXTS)})")

    if SAVE_CROPS:
        ensure_dir(CROPS_DIR)

    print(f"Imagens encontradas: {len(files)}")
    sess = ort.InferenceSession(
        str(MODEL_PATH),
        providers=["DmlExecutionProvider", "CPUExecutionProvider"]
    )
    print("Providers:", sess.get_providers())
    inp_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    rows = []
    for img_path in sorted(files):
        bgr = load_bgr(img_path)
        H, W = bgr.shape[:2]
        faces = detect_faces_haar(bgr)

        # fallback: se não detectar, avalia a imagem inteira como 1 "face"
        if not faces:
            faces = [(0, 0, W, H)]

        for idx, (x, y, w, h) in enumerate(faces, start=1):
            x1, y1, x2, y2 = expand_bbox(x, y, w, h, W, H, margin=FACE_MARGIN)
            crop = bgr[y1:y2, x1:x2].copy()

            if SAVE_CROPS:
                base = img_path.stem
                out_name_img = f"{base}_face{idx}.jpg"
                cv2.imwrite(str(CROPS_DIR / out_name_img), crop)

            arr = preprocess_for_faceqnet(crop)
            ypred = sess.run([out_name], {inp_name: arr})[0]
            score = float(np.squeeze(ypred))

            rows.append({
                "filename": img_path.name,
                "face_index": idx,
                "x": x, "y": y, "w": w, "h": h,
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "score": score,
                "status": "ok"
            })
            print(f"{img_path.name};face{idx};score={score:.6f}")

    # salvar CSV
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        cols = ["filename","face_index","x","y","w","h","x1","y1","x2","y2","score","status"]
        wobj = csv.DictWriter(f, fieldnames=cols)
        wobj.writeheader()
        wobj.writerows(rows)

    # salvar JSON
    with OUT_JSON.open("w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    print(f"\nSalvo: {OUT_CSV.resolve()}")
    print(f"Salvo: {OUT_JSON.resolve()}")
    if SAVE_CROPS:
        print(f"Crops salvos em: {CROPS_DIR.resolve()}")

if __name__ == "__main__":
    main()
