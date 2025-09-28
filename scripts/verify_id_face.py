import os, re, csv, pickle, argparse
import cv2
from PIL import Image
import pytesseract
import face_recognition
import numpy as np

# Explicit path to Tesseract (Windows) – adjust if installed elsewhere
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

ENC_PATH = "models/face_encodings.pkl"
DB_PATH = "database/students.csv"
ID_CARDS_DIR = "id_cards"
FACE_DISTANCE_THRESHOLD = 0.45  # tune between 0.35-0.55


# ------------------------------
# Helpers
# ------------------------------
def load_encodings():
    """Load pre-computed face encodings and labels."""
    if not os.path.exists(ENC_PATH):
        raise FileNotFoundError(f"Encodings file not found: {ENC_PATH}. Run build_encodings.py")
    with open(ENC_PATH, "rb") as f:
        data = pickle.load(f)
    return data["encodings"], data["labels"]


def load_db():
    """Load student details (label -> {sr_no, name}) from CSV."""
    db = {}
    if os.path.exists(DB_PATH):
        with open(DB_PATH, newline='', encoding='utf-8') as csvfile:
            reader = csv.DictReader(csvfile)
            for r in reader:
                label = r['label'].strip()
                db[label] = {"sr_no": r['sr_no'].strip(), "name": r['name'].strip()}
    else:
        print(f"[WARN] DB not found at {DB_PATH}. Create it with label,sr_no,name")
    return db


def ocr_id(image_path):
    """Run OCR on an ID card to extract SR number and name."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(image_path)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if w < 1000:
        gray = cv2.resize(gray, (int(w * 1.5), int(h * 1.5)))
    gray = cv2.medianBlur(gray, 3)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(Image.fromarray(th), lang='eng')

    # parse SR number
    sr = None
    name = None
    m = re.search(r"(\bSR\b[:\s#-]*)?([A-Z0-9]{2,}\d{3,})", text, re.IGNORECASE)
    if m:
        sr = m.group(2).strip()

    # parse Name
    m2 = re.search(r"(Name|NAME|Student)[:\s\-]*([A-Z][a-zA-Z\. ]{2,50})", text)
    if m2:
        name = m2.group(2).strip()

    # fallback: longest capitalized word
    if not name:
        words = re.findall(r"[A-Z][a-z]{2,}(?: [A-Z][a-z]{2,})?", text)
        if words:
            name = words[0].strip()

    return sr, name, text


def get_face_from_camera():
    """Capture a face from webcam when SPACE pressed."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera")
    print("Press SPACE to capture face, ESC to cancel")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.imshow("Capture - press SPACE", frame)
        k = cv2.waitKey(1)
        if k == 27:  # ESC
            cap.release()
            cv2.destroyAllWindows()
            return None
        if k == 32:  # SPACE
            cap.release()
            cv2.destroyAllWindows()
            return frame


def get_face_from_file(path):
    """Load an image from disk."""
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img


def encode_face(img_bgr):
    """Return the first face encoding in the given BGR image."""
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model="hog")
    encs = face_recognition.face_encodings(rgb, boxes)
    return encs[0] if encs else None


def match_face(known_encs, known_labels, probe_enc):
    """Find the closest known encoding to the probe face."""
    dists = face_recognition.face_distance(known_encs, probe_enc)
    idx = np.argmin(dists)
    return known_labels[idx], float(dists[idx])


# ------------------------------
# Verify function (main API)
# ------------------------------
def verify(id_image=None, face_image=None, use_camera=False, face_frame=None):
    """
    Compare ID card face with live face & database.
    id_image: str (path to ID card) or None (use latest from id_cards/)
    face_image: str (path to face image)
    use_camera: bool (capture from webcam)
    face_frame: np.ndarray (live frame already captured, e.g. from main.py)
    """

    # --- pick ID image
    if id_image is None:
        files = [f for f in os.listdir(ID_CARDS_DIR) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
        if not files:
            raise FileNotFoundError("No files in id_cards/")
        id_image = os.path.join(ID_CARDS_DIR, sorted(files)[-1])
    print(f"[INFO] Using ID image: {id_image}")

    # --- OCR (for SR number and name)
    sr, ocr_name, raw_text = ocr_id(id_image)
    print("[OCR TEXT]\n", raw_text)
    print(f"[PARSED] sr={sr} | name={ocr_name}")

    # --- Encode face from ID card
    id_img = cv2.imread(id_image)
    id_enc = encode_face(id_img)
    if id_enc is None:
        return {"status": "denied", "reason": "no_face_in_id"}

    # --- Get probe (live) face
    if face_frame is not None:
        probe_img = face_frame
    elif use_camera:
        probe_img = get_face_from_camera()
        if probe_img is None:
            return {"status": "error", "reason": "camera_cancelled"}
    elif face_image:
        probe_img = get_face_from_file(face_image)
    else:
        raise ValueError("Provide face_frame, --face <path> or --camera")

    probe_enc = encode_face(probe_img)
    if probe_enc is None:
        return {"status": "denied", "reason": "no_face_in_probe"}

    # --- Compare ID card face ↔ live face
    match_id_live = face_recognition.compare_faces([id_enc], probe_enc, tolerance=FACE_DISTANCE_THRESHOLD)
    id_live_ok = match_id_live[0]
    dist_id_live = face_recognition.face_distance([id_enc], probe_enc)[0]

    print(f"[ID vs LIVE] distance={dist_id_live:.3f} ok={id_live_ok}")

    # --- Also match live face against known encodings
    known_encs, known_labels = load_encodings()
    label, distance = match_face(known_encs, known_labels, probe_enc)
    face_ok = distance <= FACE_DISTANCE_THRESHOLD
    print(f"[DB MATCH] matched label={label} dist={distance:.3f} ok={face_ok}")

    # --- Cross-check with database
    db = load_db()
    rec = db.get(label)
    sr_ok = False
    name_ok = False
    if rec:
        if sr and rec["sr_no"].lower() == sr.lower():
            sr_ok = True
        if ocr_name:
            dbn = re.sub(r'\s+', ' ', rec["name"].lower()).strip()
            on = re.sub(r'\s+', ' ', ocr_name.lower()).strip()
            name_ok = (on in dbn) or (dbn in on)
    else:
        print("[WARN] No DB record for matched label:", label)

    # --- Final decision
    status = "allowed" if id_live_ok and face_ok and (sr_ok or name_ok) else "denied"

    result = {
        "status": status,
        "face_label": label,
        "id_live_distance": dist_id_live,
        "id_live_ok": id_live_ok,
        "db_distance": distance,
        "db_face_ok": face_ok,
        "sr_parsed": sr,
        "ocr_name": ocr_name,
        "db_record": rec,
        "sr_ok": sr_ok,
        "name_ok": name_ok
    }
    print("[RESULT]", result)
    return result


# ------------------------------
# CLI
# ------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", help="Path to ID image (defaults to last file in id_cards/)")
    ap.add_argument("--face", help="Path to face image file (optional)")
    ap.add_argument("--camera", action="store_true", help="Capture face from webcam")
    args = ap.parse_args()
    verify(args.id, args.face, use_camera=args.camera)
