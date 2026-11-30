import base64
import io
import json
import os
import re
import time
import pyautogui
from dotenv import load_dotenv
from openai import OpenAI

# Safety: move mouse rapidly to top-left corner to abort PyAutoGUI
pyautogui.FAILSAFE = True

load_dotenv()
api_key = os.getenv("OPENROUTER_API_KEY")
if not api_key:
    raise RuntimeError("OPENROUTER_API_KEY not found in .env")

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=api_key,
)

# Low-cost GUI agent model on OpenRouter ($0.10 / $0.20 per 1M tokens)
MODEL = "bytedance/ui-tars-1.5-7b"

# Resize screenshots to reduce image token cost and keep coordinates consistent
IMG_WIDTH = 1280


def capture_screen():
    real_w, real_h = pyautogui.size()
    img_height = int(real_h * (IMG_WIDTH / real_w))
    img = pyautogui.screenshot().resize((IMG_WIDTH, img_height))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64_png = base64.b64encode(buf.getvalue()).decode("utf-8")

    scale_x = real_w / IMG_WIDTH
    scale_y = real_h / img_height
    return b64_png, img_height, scale_x, scale_y


def extract_json(text: str) -> dict:
    # Strip optional markdown fences or reasoning text before/after JSON
    cleaned = re.sub(r"```(?:json)?|```", "", text).strip()
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if not match:
        raise ValueError(f"Model did not return JSON: {text}")
    return json.loads(match.group(0))


def ask_next_action(goal: str, history: list[str], b64_png: str, img_height: int) -> dict:
    recent_history = "\n".join(f"- {item}" for item in history[-6:]) or "- None yet"
    prompt = f"""Goal: {goal}
Screen resolution: {IMG_WIDTH}x{img_height}
Recent actions:
{recent_history}

Look at the screenshot and return ONLY one JSON object for the next action:
- {{"action": "click", "x": 100, "y": 200, "reason": "what this clicks"}}
- {{"action": "double_click", "x": 100, "y": 200, "reason": "what this double-clicks"}}
- {{"action": "type", "text": "hello", "press_enter": true, "reason": "what this types"}}
- {{"action": "hotkey", "keys": ["ctrl", "l"], "reason": "shortcut"}}
- {{"action": "scroll", "clicks": -3, "reason": "negative scrolls down, positive scrolls up"}}
- {{"action": "wait", "seconds": 2, "reason": "waiting for UI to load"}}
- {{"action": "done", "reason": "task is complete"}}
"""

    response = client.chat.completions.create(
        model=MODEL,
        max_tokens=300,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64_png}"},
                    },
                ],
            }
        ],
    )
    content = response.choices[0].message.content or ""
    return extract_json(content)


def execute_action(cmd: dict, scale_x: float, scale_y: float) -> str:
    action = cmd.get("action")

    if action == "click":
        x = round(float(cmd["x"]) * scale_x)
        y = round(float(cmd["y"]) * scale_y)
        pyautogui.click(x, y)
        return f"click({x}, {y}) - {cmd.get('reason', '')}"

    if action == "double_click":
        x = round(float(cmd["x"]) * scale_x)
        y = round(float(cmd["y"]) * scale_y)
        pyautogui.doubleClick(x, y)
        return f"double_click({x}, {y}) - {cmd.get('reason', '')}"

    if action == "type":
        text = str(cmd.get("text", ""))
        pyautogui.write(text, interval=0.03)
        if cmd.get("press_enter"):
            pyautogui.press("enter")
        return f"type({text!r}, enter={bool(cmd.get('press_enter'))})"

    if action == "hotkey":
        keys = [str(k) for k in cmd.get("keys", [])]
        if keys:
            pyautogui.hotkey(*keys)
        return f"hotkey({keys})"

    if action == "scroll":
        clicks = int(cmd.get("clicks", -3))
        pyautogui.scroll(clicks)
        return f"scroll({clicks})"

    if action == "wait":
        secs = float(cmd.get("seconds", 2))
        time.sleep(min(max(secs, 0.5), 10.0))
        return f"wait({secs}s)"

    raise ValueError(f"Unsupported action: {action}")


def run_task(goal: str, max_steps: int = 15):
    history: list[str] = []
    for step in range(1, max_steps + 1):
        b64_png, img_height, scale_x, scale_y = capture_screen()
        try:
            cmd = ask_next_action(goal, history, b64_png, img_height)
            print(f"[Step {step}] Model -> {cmd}")

            if cmd.get("action") == "done":
                print(f"Done: {cmd.get('reason', 'Task complete.')}")
                return

            summary = execute_action(cmd, scale_x, scale_y)
            history.append(summary)
        except Exception as exc:
            err_msg = f"Step {step} error: {exc}"
            print(err_msg)
            history.append(err_msg)

        time.sleep(1.2)

    print("Reached max_steps without finishing.")


if __name__ == "__main__":
    print("Ready. Slam mouse to top-left corner at any time to stop.")
    while True:
        task = input("\nWhat should I do? (or 'quit'): ").strip()
        if task.lower() in {"quit", "exit"}:
            break
        if task:
            run_task(task)