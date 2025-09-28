# scripts/build_encodings.py
import os
import pickle
from imutils import paths
import face_recognition

DATASET_DIR = "dataset"
OUTPUT_DIR = "models"
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "face_encodings.pkl")

def build():
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
    image_paths = list(paths.list_images(DATASET_DIR))
    print(f"[INFO] Found {len(image_paths)} images in {DATASET_DIR}")
    encodings = []
    labels = []
    for p in image_paths:
        label = os.path.basename(os.path.dirname(p))
        image = face_recognition.load_image_file(p)
        boxes = face_recognition.face_locations(image, model="hog")
        feats = face_recognition.face_encodings(image, boxes)
        if len(feats) == 0:
            print(f"[WARN] No face found in {p}")
            continue
        encodings.append(feats[0])
        labels.append(label)
        print(f"[INFO] {p} -> label {label}")
    data = {"encodings": encodings, "labels": labels}
    with open(OUTPUT_FILE, "wb") as f:
        pickle.dump(data, f)
    print(f"[DONE] Saved encodings to {OUTPUT_FILE}")

if __name__ == "__main__":
    build()
