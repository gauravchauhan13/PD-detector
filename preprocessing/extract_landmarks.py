"""Video -> MediaPipe landmark rows usable by features.tapping (same format as the browser sends)."""
import cv2, mediapipe as mp, numpy as np
def video_to_frames(path):
    cap = cv2.VideoCapture(str(path)); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    H = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=.5, min_tracking_confidence=.5)
    rows, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok: break
        r = H.process(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)); h, w = fr.shape[:2]
        if r.multi_hand_landmarks:
            l = r.multi_hand_landmarks[0].landmark
            rows.append([i / fps * 1000] + [v for k in (4, 8, 0, 9) for v in (l[k].x * w, l[k].y * h)])
        i += 1
    cap.release(); H.close(); return rows
