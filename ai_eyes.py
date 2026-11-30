import cv2
import threading
import numpy as np
import time
import urllib.request
import base64
import json
import os
from dotenv import load_dotenv

load_dotenv()


class eyes:
    def __init__(self):
        self.cap = None
        self.significant_change = threading.Event()
        self.stop_event = threading.Event()
        self.frame_lock = threading.Lock()
        self.source = 0
        self.fetch_one_frame = None
        self.frame = None
        self.previous_frame = None  
        self.un_frame = None
        self.un_previous_frame = None

        self.main_signal = threading.Event()
        self.package = (0,0)

        self.last_ai_check = time.time()
        self.COOLDOWN = 3
        self._open_camera()

    def _open_camera(self) -> bool:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

        cap = cv2.VideoCapture()

        # Configure properties before opening when supported by the backend
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

        opened = (
            cap.open(self.source, cv2.CAP_DSHOW)
            if isinstance(self.source, int)
            else cap.open(self.source)
        )
        if not opened or not cap.isOpened():
            cap.release()
            return False

        # Re-apply buffer size after open in case the driver resets properties
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        # Let auto-exposure / gain settle on hardware cameras
        if isinstance(self.source, int):
            for _ in range(10):
                cap.read()

        self.cap = cap
        return True

    def _preprocess(self, frame):
        small = cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        # Stronger blur than (5, 5), 0:
        return cv2.GaussianBlur(gray, (15, 15), sigmaX=5.0)

    def worker(self,time_gaps=3):
        last_previous_frame = time.time()

        while True:
            now = time.time()
            with self.frame_lock:
                ret, frame = self.cap.read()

                if frame is None:
                    continue

                self.frame = self._preprocess(frame=frame)
                self.fetch_one_frame = frame

                if not self.significant_change.is_set():
                    self.un_frame = frame

                if now - last_previous_frame >= time_gaps:
                    self.previous_frame = self.frame

                    if not self.significant_change.is_set():
                        self.un_previous_frame = self.un_frame

                    last_previous_frame = now

            if self.previous_frame is not None:
                interesting, size = self.is_motion_interesting(self.previous_frame, self.frame)

                if interesting and not self.significant_change.is_set():
                    if now - self.last_ai_check >= self.COOLDOWN:
                        self.significant_change.set()
                        self.last_ai_check = now
                        print("Movement Detected, asking AI")
                        threading.Thread(target=self.ask_ai, daemon=True).start()

                if cv2.waitKey(30) & 0xFF == ord("q"):
                    break

    def fetch_current_frame(self):
            return self.fetch_one_frame

    def change_image_to_base64(self,frame, max_width: int = 854, quality: int = 85):

        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            raise RuntimeError("Failed to encode frame as JPEG")

        return base64.b64encode(encoded.tobytes()).decode("utf-8")

    def ask_ai(self) -> bool:
        if self.un_previous_frame is not None and self.un_frame is not None:
            b64_prev = self.change_image_to_base64(self.un_previous_frame) 
            b64_now = self.change_image_to_base64(self.un_frame)
            model = "deepseek/deepseek-v4.1-flash"
            key = os.environ.get("OPENROUTER_API_KEY")

            criteria = "something meaningful changed on screen or in view (such as an error, alert, new state, or person/object action), rather than minor cursor blinks, clock ticks, or routine motion"

            prompt = (
            "Compare IMAGE 1 (earlier) and IMAGE 2 (later). "
            f"Decide if something interesting happened: {criteria}. "
            'Reply ONLY with JSON in this exact format: {"interesting": true/false, "reason": "short explanation"}'
            )

            RESPONSE_FORMAT = {
                "type": "json_schema",
                "json_schema": {
                    "name": "interesting_check",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "interesting": {"type": "boolean"},
                            "reason": {"type": "string"},
                        },
                        "required": ["interesting", "reason"],
                        "additionalProperties": False,
                    },
                },
            }

            payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 300,
            "reasoning": {
                "effort": "none",
                "enabled": False,
            },
            "response_format" : RESPONSE_FORMAT,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_prev}"},
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64_now}"},
                        },
                    ],
                }
            ],
            }
            req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
            },
            method="POST",
            )

            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))

            raw_content = data.get("choices", [{}])[0].get("message", {}).get("content", "{}")
            if isinstance(raw_content, list):
                raw_content = "".join(
                    part.get("text", "") for part in raw_content if isinstance(part, dict)
                )

            parsed = json.loads(str(raw_content))
            self.significant_change.clear()

            if bool(parsed.get("interesting", False)):
                print(f"eyes find interesting because: {str(parsed.get("reason", ""))}")
                if not self.main_signal.is_set():
                    self.package = str(parsed.get("reason", ""))
                    self.main_signal.set()

            self.significant_change.clear()
            return 

    def is_motion_interesting(self,prev_gray: np.ndarray, curr_gray: np.ndarray, min_area_ratio: float = 0.5) -> tuple[bool, float]:
        # Frame differencing + threshold to isolate real changes
        diff = cv2.absdiff(prev_gray, curr_gray)
        _, thresh = cv2.threshold(diff, 22, 255, cv2.THRESH_BINARY)

        # Remove tiny isolated noise specks and join nearby changed pixels
        kernel = np.ones((5, 5), np.uint8)
        cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.dilate(cleaned, kernel, iterations=2)

        changed_pixels = cv2.countNonZero(cleaned)
        total_pixels = cleaned.shape[0] * cleaned.shape[1]
        area_ratio = changed_pixels / total_pixels

        return area_ratio >= min_area_ratio, area_ratio


if __name__ == "__main__":
    eyes = eyes()
    worker = threading.Thread(target=eyes.worker,daemon=True).start()

    while True:
        test = input()