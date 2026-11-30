import random
import sys
import threading
import pygame

if sys.platform == "win32":
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

WINDOW_WIDTH, WINDOW_HEIGHT = 250, 250
IMAGE_WIDTH, IMAGE_HEIGHT = 250, 250


def load_and_scale(image_path, size):
    raw_image = pygame.image.load(image_path)
    if raw_image.get_alpha() is not None:
        raw_image = raw_image.convert_alpha()
    else:
        raw_image = raw_image.convert()
    return pygame.transform.smoothscale(raw_image, size)


class Body:
    def __init__(self):
        pygame.init()

        original_folder = "sprites/"
        self.expression_paths = {
            "Happy / Pleased": f"{original_folder}Smile.png",
            "Excited / Enthusiastic": f"{original_folder}laughter.png",
            "Alert / Hyper": f"{original_folder}Skepticism.png",
            "Angry / Frustrated": f"{original_folder}Aggression.png",
            "Upset / Displeased": f"{original_folder}Sadness.png",
            "Sad / Depressed": f"{original_folder}Cry.png",
            "Tired / Bored": f"{original_folder}Doubt.png",
            "Calm / Relaxed": f"{original_folder}Calm.png",
            "Thinking" : f"{original_folder}Thoughtfulness.png",
            "Talk" : f"{original_folder}Talk.png",
            "Neutral": f"{original_folder}Calm.png",
        }
        self.mouth_open = 0.0
        self._mouth_smooth = 0.0

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))   # 1. display first
        pygame.display.set_caption("Fixed Window & Fixed Image Size")
        self.clock = pygame.time.Clock()

        self.lock = threading.Lock()
        self.pending_image = None
        self.running = True

        self.mouth_image = load_and_scale(                                      # 2. then any image loads
            self.expression_paths["Neutral"], (IMAGE_WIDTH, IMAGE_HEIGHT)
        )
        self.talk_image = load_and_scale(                                       # 3. including this one
            self.expression_paths["Talk"], (IMAGE_WIDTH, IMAGE_HEIGHT)
        )
        self.fixed_image = load_and_scale(
            self.expression_paths["Neutral"], (IMAGE_WIDTH, IMAGE_HEIGHT)
        )
        self.image_rect = self.fixed_image.get_rect(
            center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2)
)

        self.lock = threading.Lock()
        self.pending_image = None
        self.running = True
        self.scanlines = self.make_scanlines(WINDOW_WIDTH, WINDOW_HEIGHT, gap=4, alpha=90)

        self.glitch_frames_left = 0
        self.glitch_cooldown = random.randint(90, 210)

    def queue_expression(self, text):
        key = text.strip()
        path = self.expression_paths.get(key, key)
        try:
            scaled = load_and_scale(path, (IMAGE_WIDTH, IMAGE_HEIGHT))
            with self.lock:
                self.pending_image = scaled
            print(f"Updated image from: {path}")
        except Exception as exc:
            print(f"Could not load '{path}': {exc}")

    def make_scanlines(self, width, height, gap=4, alpha=90):
        """Create a cached CRT horizontal scanline overlay."""
        overlay = pygame.Surface((width, height), pygame.SRCALPHA)
        line_color = (0, 0, 0, alpha)
        for y in range(0, height, gap):
            pygame.draw.line(overlay, line_color, (0, y), (width - 1, y), 1)
        return overlay

    def apply_slight_glitch(self, surface, target_rect, max_shift=8, strips=3):
        """Shift a few thin horizontal strips slightly inside target_rect."""
        for _ in range(strips):
            strip_h = random.randint(4, 14)
            max_y = target_rect.height - strip_h
            if max_y <= 0:
                continue

            rel_y = random.randint(0, max_y)
            abs_y = target_rect.y + rel_y
            dx = random.randint(-max_shift, max_shift)
            if dx == 0:
                dx = 2

            src_rect = pygame.Rect(target_rect.x, abs_y, target_rect.width, strip_h).clip(
                surface.get_rect()
            )
            if src_rect.width <= 0 or src_rect.height <= 0:
                continue

            strip = surface.subsurface(src_rect).copy()

            pygame.draw.rect(surface, (20, 20, 20), src_rect)
            surface.blit(strip, (src_rect.x + dx, src_rect.y))

    def run(self):
        while self.running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False

            with self.lock:
                if self.pending_image is not None:
                    self.fixed_image = self.pending_image
                    face = self.pending_image
                elif self._mouth_smooth > 0:
                    self.pending_image = None
                else:
                    self._mouth_smooth = self._mouth_smooth * 0.6 + self.mouth_open * 0.4
                    face = self.talk_image if self._mouth_smooth >= 0.15 else self.mouth_image

            self.screen.fill((20, 20, 20))
            self.screen.blit(face, self.image_rect)


            if self.glitch_frames_left > 0:
                self.glitch_frames_left -= 1
            else:
                self.glitch_cooldown -= 1
                if self.glitch_cooldown <= 0:
                    self.glitch_frames_left = random.randint(5, 8)
                    self.glitch_cooldown = random.randint(90, 210)

            if self.glitch_frames_left > 0:
                self.apply_slight_glitch(self.screen, self.image_rect, max_shift=8, strips=3)
            self.screen.blit(self.scanlines, (0, 0))

            pygame.display.flip()
            self.clock.tick(60)

        pygame.quit()
        sys.exit()


def input_loop(body_obj):
    while body_obj.running:
        try:
            user_input = input("here: ")
        except EOFError:
            break
        if body_obj.running:
            body_obj.queue_expression(user_input)


if __name__ == "__main__":
    app = Body()
    threading.Thread(target=input_loop, args=(app,), daemon=True).start()
    app.run()