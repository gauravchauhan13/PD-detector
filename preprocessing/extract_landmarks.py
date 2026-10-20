"""Video -> MediaPipe landmark rows usable by features.tapping (same format as the browser sends)."""
import cv2, mediapipe as mp
def video_to_frames(path, max_frames=900, target_fps=30.0, return_hand=False):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps / target_fps)))
    H = mp.solutions.hands.Hands(max_num_hands=1, min_detection_confidence=.5, min_tracking_confidence=.5)
    rows, i = [], 0
    hand_counts = {"left": 0, "right": 0}
    while True:
        ok, fr = cap.read()
        if not ok or len(rows) >= max_frames:
            break
        if i % step == 0:
            h, w = fr.shape[:2]
            scale = 480.0 / max(h, w) if max(h, w) > 480 else 1.0
            small = cv2.resize(fr, (int(w * scale), int(h * scale))) if scale < 1.0 else fr
            r = H.process(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            if r.multi_hand_landmarks:
                l = r.multi_hand_landmarks[0].landmark
                rows.append([i / fps * 1000.0] + [v for k in (4, 8, 0, 9) for v in (l[k].x * w, l[k].y * h)])
                if r.multi_handedness:
                    raw_lbl = r.multi_handedness[0].classification[0].label.lower()
                    # MediaPipe assumes mirrored/selfie view; for standard unmirrored videos, invert:
                    lbl = "right" if raw_lbl == "left" else "left"
                    if lbl in hand_counts:
                        hand_counts[lbl] += 1
        i += 1
    cap.release()
    H.close()
    if return_hand:
        detected_hand = "left" if hand_counts["left"] > hand_counts["right"] else "right"
        return rows, detected_hand
    return rows
