"""
AI "eye" with a gateway: the vision model is only called when the scene
meaningfully changes, settles, and the cooldown/budget allows it.

pip install opencv-python numpy requests
"""
import base64
import time
from collections import deque

import cv2
import numpy as np
import requests

# ---------------- tunables ----------------
MOTION_PIXEL_RATIO = 0.02   # >2% of pixels changed vs background = "something happened"
SETTLE_SECONDS = 1.0        # scene must be still this long before we consider calling AI
STILL_RATIO = 0.005         # below this frame-to-frame change = "still"
NOVELTY_THRESHOLD = 0.25    # histogram distance vs last sent frame (0 = same, 1 = totally different)
COOLDOWN_SECONDS = 5.0      # minimum gap between AI calls
MAX_CALLS_PER_MINUTE = 6    # hard budget
BG_LEARN_RATE = 0.02        # how fast the background adapts to a static scene

API_KEY = "YOUR_OPENROUTER_KEY"
MODEL = "your/vision-model"   # any vision-capable model
# ------------------------------------------


def prep(frame):
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (320, 240))
    return cv2.GaussianBlur(g, (21, 21), 0)


def change_ratio(a, b):
    diff = cv2.absdiff(a, b)
    _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    return np.count_nonzero(mask) / mask.size


def hist_signature(frame):
    small = cv2.resize(frame, (160, 120))
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256])
    return cv2.normalize(h, h).flatten()


def novelty(sig_a, sig_b):
    # Bhattacharyya distance: 0 identical, 1 very different
    return cv2.compareHist(sig_a.astype("float32"), sig_b.astype("float32"),
                           cv2.HISTCMP_BHATTACHARYYA)


def ask_ai(frame, prompt="Describe what just appeared or changed in front of the camera. Be brief."):
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
    b64 = base64.b64encode(buf).decode()
    r = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {API_KEY}"},
        json={
            "model": MODEL,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }],
        },
        timeout=30,
    )
    return r.json()["choices"][0]["message"]["content"]


def main():
    cap = cv2.VideoCapture(0)
    background = None
    prev = None
    last_sent_sig = None
    last_call = 0.0
    call_times = deque()
    motion_seen = False       # we saw a change and are waiting for it to settle
    still_since = None

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = time.time()
        gray = prep(frame)

        if background is None:
            background = gray.astype("float32")
            prev = gray
            continue

        bg_u8 = cv2.convertScaleAbs(background)
        vs_bg = change_ratio(gray, bg_u8)        # change vs known scene
        vs_prev = change_ratio(gray, prev)       # frame-to-frame motion
        prev = gray

        # Layer 1: motion gate
        if vs_bg > MOTION_PIXEL_RATIO:
            motion_seen = True

        # Layer 2: settle check
        if vs_prev < STILL_RATIO:
            still_since = still_since or now
        else:
            still_since = None

        settled = still_since is not None and (now - still_since) >= SETTLE_SECONDS

        if motion_seen and settled:
            motion_seen = False
            sig = hist_signature(frame)

            # Layer 3: novelty vs last frame we actually sent
            is_new = last_sent_sig is None or novelty(sig, last_sent_sig) > NOVELTY_THRESHOLD

            # Layer 4: cooldown + per-minute budget
            while call_times and now - call_times[0] > 60:
                call_times.popleft()
            allowed = (now - last_call) >= COOLDOWN_SECONDS and len(call_times) < MAX_CALLS_PER_MINUTE

            if is_new and allowed:
                try:
                    print("AI:", ask_ai(frame))
                except Exception as e:
                    print("AI call failed:", e)
                last_sent_sig = sig
                last_call = now
                call_times.append(now)

            # Whatever we decided, the scene is now the new baseline
            background = gray.astype("float32")

        elif not motion_seen:
            # Static scene: let the background slowly adapt (lighting drift, etc.)
            cv2.accumulateWeighted(gray, background, BG_LEARN_RATE)

        cv2.imshow("eye", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()