import os
import cv2
import threading
import face_recognition
import numpy as np

from scripts.database_utils import load_all_students
from scripts.gate_control import init_hardware, open_gate, alert_buzzer, cleanup
from scripts.siren_alert import play_siren
from scripts.verify_id_face import verify


# ----------------------------
# 🔹 Helper: Find ID card for a student
# ----------------------------
def find_id_card(usn, id_folder="id_cards"):
    """Return the path to a student's ID card image if it exists."""
    if not os.path.exists(id_folder):
        print(f"[ERROR] ID folder '{id_folder}' not found!")
        return None

    for fname in os.listdir(id_folder):
        name, ext = os.path.splitext(fname)
        if fname.lower().startswith(str(usn).lower()) and ext.lower() in [".jpg", ".jpeg", ".png"]:
            path = os.path.join(id_folder, fname)
            print(f"[INFO] Found ID card for {usn}: {fname}")
            return path

    print(f"[WARN] No ID card found for {usn}")
    return None


# ----------------------------
# 🔹 Load student encodings from DB
# ----------------------------
students = load_all_students()
known_encodings, known_usns = [], []

for student in students:
    for enc in student.get("encodings", []):
        known_encodings.append(enc)
        known_usns.append(student["usn"])

print(f"[INFO] Loaded {len(known_usns)} student encodings from DB")

# Face match tolerance
TOL_FACE = 0.60  # relaxed threshold


# ----------------------------
# 🔹 Initialize hardware
# ----------------------------
init_hardware()


# ----------------------------
# 🔹 Start webcam
# ----------------------------
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Cannot open webcam")
    exit()

print("Starting main loop. Press 'q' to quit.")


# ----------------------------
# 🔹 State trackers
# ----------------------------
serial_counter = 1
serial_mapping = {}      # USN -> serial number
label_timers = {}        # USN -> frames left for display
LABEL_FRAMES = 30
recent_unknowns = set()  # Track unknown faces to avoid repeated sirens


# ----------------------------
# 🔹 Detect ID card in frame
# ----------------------------
def detect_id_card(frame):
    """Detect rectangular ID card-like objects and draw a blue box."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        area = cv2.contourArea(cnt)
        if len(approx) == 4 and area > 5000:  # Likely ID card shape
            x, y, w, h = cv2.boundingRect(approx)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.putText(frame, "ID CARD", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)


# ----------------------------
# 🔹 Main loop
# ----------------------------
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        current_frame_unknowns = set()

        # --- Detect ID card (blue box) ---
        detect_id_card(frame)

        for (top, right, bottom, left), face_enc in zip(face_locations, face_encodings):
            match_usn = None

            # --- Match against known encodings ---
            if known_encodings:
                distances = face_recognition.face_distance(known_encodings, face_enc)
                i = np.argmin(distances)
                if distances[i] <= TOL_FACE:
                    match_usn = known_usns[i]

            if match_usn:
                id_path = find_id_card(match_usn)
                if id_path:
                    # Crop the face for verify()
                    face_crop = frame[top:bottom, left:right]
                    result = verify(id_image=id_path, use_camera=False, face_frame=face_crop)

                    if result.get("status") == "allowed":
                        # Assign serial number
                        if match_usn not in serial_mapping:
                            serial_mapping[match_usn] = serial_counter
                            serial_counter += 1
                        serial_no = serial_mapping[match_usn]

                        # ✅ ACCESS GRANTED
                        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                        cv2.putText(
                            frame,
                            f"{match_usn} - ACCESS GRANTED",
                            (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 255, 0),
                            2,
                        )
                        print(f"✅ ACCESS GRANTED for {match_usn} (Serial {serial_no})")

                        threading.Thread(target=open_gate, kwargs={"duration": 2}, daemon=True).start()
                        label_timers[match_usn] = LABEL_FRAMES
                    else:
                        # ❌ ID mismatch
                        cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                        cv2.putText(
                            frame,
                            f"{match_usn} - ID MISMATCH",
                            (left, top - 10),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            (0, 0, 255),
                            2,
                        )
                        print(f"❌ ACCESS DENIED (ID mismatch) for {match_usn}")
                        threading.Thread(target=alert_buzzer, kwargs={"duration": 1}, daemon=True).start()
                # else: handled by find_id_card()

            else:
                # ❌ Unknown face
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    "UNKNOWN - ACCESS DENIED",
                    (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                )
                print("❌ ACCESS DENIED - Unknown face")
                threading.Thread(target=alert_buzzer, kwargs={"duration": 1}, daemon=True).start()

                face_id = (top, right, bottom, left)
                current_frame_unknowns.add(face_id)
                if face_id not in recent_unknowns:
                    threading.Thread(target=play_siren, daemon=True).start()
                    recent_unknowns.add(face_id)

        # Cooldown tracking for siren
        recent_unknowns = recent_unknowns.intersection(current_frame_unknowns)

        # Display labels for granted access (few frames)
        for usn in list(label_timers.keys()):
            if label_timers[usn] > 0:
                cv2.putText(
                    frame,
                    f"{usn}: Access Granted ✅",
                    (20, 30 + 30 * list(label_timers.keys()).index(usn)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2,
                )
                label_timers[usn] -= 1
            else:
                del label_timers[usn]

        # Show frame
        cv2.imshow("SmartGate", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
    cleanup()
    print("System exited cleanly.")
