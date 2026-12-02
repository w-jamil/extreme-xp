#!/usr/bin/env python3
"""Generate a demo video of the online regression dashboard.

Records the live dashboard with Playwright, prepends a title card, and adds a
gTTS voiceover. Runs the simulation in a fast-forward temporary copy of the
app so visible progress fits the recording window.

Extra dependencies (not needed to run the dashboard itself):
    pip install moviepy gtts pillow playwright
    playwright install chromium
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from moviepy import VideoFileClip, ImageClip, concatenate_videoclips, AudioFileClip
from gtts import gTTS
from PIL import Image, ImageDraw, ImageFont


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DASH_DIR = Path(__file__).parent.resolve()
DATA_DIR = (DASH_DIR / ".." / "data").resolve()
OUTPUT_DIR = DASH_DIR / "demo_videos"
OUTPUT_DIR.mkdir(exist_ok=True)
OUTPUT_PATH = OUTPUT_DIR / "dashboard_demo.mp4"

# The app serves the single CSV found in ../data (nslkkdd_test.csv in our
# case), so no dataset selection step exists in the recording.
DEMO_DURATION = 40                  # Seconds of live dashboard footage
TITLE_DURATION = 5                  # Seconds for the title card
VIEWPORT_WIDTH = 1400
VIEWPORT_HEIGHT = 900
VIDEO_FPS = 30

# Narration script (avoid the word "real-time"; use "online" / "continuously").
NARRATION = (
    "Welcome to the Online Regression Simulation Dashboard. "
    "This demo shows Physics-Informed Kernel Ridge Regression, PI-KRR. "
    "The model is trained on the N S L K D D train stream, learning the "
    "kernel weights offline, and then forecasts the test stream with those "
    "frozen trained weights. "
    "The numeric target is the attack indicator: one for attack traffic, "
    "zero for normal traffic, so every forecast is a predicted attack score. "
    "Pressing start begins the forecast. "
    "The dashboard updates continuously with the cumulative RMSE "
    "and the prequential R squared, while the system logs each processed block "
    "of rows. "
    "The forecast for every incoming row is the predicted number itself, "
    "shown in the live chart against the actual value. "
    "When the prediction error grows far beyond the model's own error level, "
    "an anomaly forecast appears with the forecast, the actual value, "
    "and the top contributing features driving the prediction. "
    "The pause and resume controls allow users to freeze the learning "
    "at any point during the stream."
)

# Temporary demo app settings. The paper stream is only 200 rows, so the
# demo slows the pace to 2 rows per tick at 0.4 s: 100 ticks is about
# 40 seconds of visible streaming, matching DEMO_DURATION. The QKRR fit on
# 800 rows takes well under a second, so no static-screen wait.
ROWS_PER_TICK_ORIGINAL = "ROWS_PER_TICK = 10"
ROWS_PER_TICK_DEMO = "ROWS_PER_TICK = 2"
TICK_SECONDS_ORIGINAL = "TICK_SECONDS = 0.6"
TICK_SECONDS_DEMO = "TICK_SECONDS = 0.4"


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def ensure_data_present() -> None:
    """Verify the pinned NSL-KDD train file exists in ../data."""
    required = (DATA_DIR / "nslkdd_train.csv",)
    missing = [path.name for path in required if not path.exists()]
    if missing:
        raise RuntimeError(
            f"Missing dataset file in {DATA_DIR}: {missing}. The demo "
            f"needs nslkdd_train.csv (the paper's expR1 protocol splits its "
            f"first 1000 rows into train/test).")
    print(f"Found dataset file: {[path.name for path in required]}")


def build_demo_app() -> Path:
    """Create a temporary fast-forward copy of app.py."""
    src = DASH_DIR / "app.py"
    dst = DASH_DIR / "app_demo.py"
    content = src.read_text()

    for original in (ROWS_PER_TICK_ORIGINAL, TICK_SECONDS_ORIGINAL):
        if original not in content:
            raise RuntimeError(f"Could not find '{original}' in app.py")

    content = content.replace(ROWS_PER_TICK_ORIGINAL, ROWS_PER_TICK_DEMO)
    content = content.replace(TICK_SECONDS_ORIGINAL, TICK_SECONDS_DEMO)

    dst.write_text(content)
    return dst


def choose_free_port() -> int:
    """Ask the OS for an unused localhost port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def run_flask(app_module: str, port: int) -> subprocess.Popen:
    """Launch the Flask app without debug/reloader."""
    env = os.environ.copy()
    env["FLASK_ENV"] = "production"
    env["FLASK_DEBUG"] = "0"

    cmd = [
        sys.executable,
        "-c",
        f"from {app_module} import app; "
        f"app.run(host='127.0.0.1', port={port}, debug=False, threaded=True)",
    ]
    return subprocess.Popen(
        cmd,
        cwd=DASH_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def wait_for_server(port: int, proc: subprocess.Popen,
                    timeout: int = 60) -> None:
    """Poll the root URL until Flask is serving.

    If the child process dies while we wait, raise immediately with its
    captured output so startup errors are visible instead of hidden.
    """
    start = time.time()
    while time.time() - start < timeout:
        if proc.poll() is not None:
            child_output = proc.communicate()
            raise RuntimeError(
                f"Flask process exited early with code {proc.returncode}.\n"
                f"--- stdout ---\n{child_output[0].decode(errors='replace')}\n"
                f"--- stderr ---\n{child_output[1].decode(errors='replace')}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/",
                                        timeout=2) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError(
        "Flask server did not start in time. The most common cause is the "
        "previous run's server still holding the port; the script now picks "
        "a free port automatically, so if this persists, run the printed "
        "command manually to see the error.")


def create_title_card(width: int, height: int, duration: int) -> ImageClip:
    """Render a simple title card as a MoviePy ImageClip."""
    img = Image.new("RGB", (width, height), color="#1a253c")
    draw = ImageDraw.Draw(img)

    title = "Online Regression Simulation Dashboard"
    subtitle = "Online PI-KRR forecasting demo"

    font_paths = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]

    def load_font(path, size):
        try:
            return ImageFont.truetype(path, size)
        except Exception:
            return None

    title_font = (load_font(font_paths[0], 48)
                  or load_font(font_paths[2], 48)
                  or ImageFont.load_default())
    subtitle_font = (load_font(font_paths[1], 28)
                     or load_font(font_paths[3], 28)
                     or ImageFont.load_default())

    def text_size(font, text):
        bbox = draw.textbbox((0, 0), text, font=font)
        return bbox[2] - bbox[0], bbox[3] - bbox[1]

    title_width, title_height = text_size(title_font, title)
    subtitle_width, subtitle_height = text_size(subtitle_font, subtitle)

    draw.text(((width - title_width) / 2, height / 2 - title_height - 20),
              title, fill="white", font=title_font)
    draw.text(((width - subtitle_width) / 2, height / 2 + 20),
              subtitle, fill="#cccccc", font=subtitle_font)

    card_path = OUTPUT_DIR / "title_card.png"
    img.save(card_path)
    return ImageClip(str(card_path), duration=duration)


def record_dashboard(port: int) -> Path:
    """Use Playwright to record the dashboard."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        context = browser.new_context(
            viewport={"width": VIEWPORT_WIDTH, "height": VIEWPORT_HEIGHT},
            record_video_dir=str(OUTPUT_DIR),
            record_video_size={"width": VIEWPORT_WIDTH,
                               "height": VIEWPORT_HEIGHT},
        )
        page = context.new_page()

        # Surface any browser alert (e.g. the dashboard's start-error popup)
        # in the console instead of letting it block the page.
        def handle_dialog(dialog):
            print(f"Browser dialog: {dialog.message}")
            dialog.dismiss()

        page.on("dialog", handle_dialog)

        # Load dashboard
        page.goto(f"http://127.0.0.1:{port}/", wait_until="networkidle")
        page.wait_for_selector("#start-button")
        time.sleep(2)  # Show initial idle state

        # Start simulation (single local dataset, no selection needed)
        page.click("#start-button")

        # The start request fits QKRR on 800 rows (sub-second) before
        # responding; allow ample time anyway. If it fails, the dashboard
        # logs show why.
        try:
            page.wait_for_selector("#pause-button:not([disabled])",
                                   timeout=120000)
        except Exception as start_error:
            raise RuntimeError(
                "Simulation did not start within 120 s of clicking Start. "
                "Check the dashboard logs above for the underlying error "
                "(most often a data-file problem).") from start_error

        # Let simulation run and update the UI
        time.sleep(DEMO_DURATION)

        # Pause briefly to demonstrate the control, then resume
        page.click("#pause-button")
        time.sleep(2)
        page.click("#pause-button")
        time.sleep(3)

        video_path = Path(page.video.path())
        context.close()
        browser.close()
        return video_path


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------
def main():
    print("Checking local datasets...")
    ensure_data_present()

    print("Building temporary demo app...")
    demo_app_path = build_demo_app()
    demo_module = demo_app_path.stem

    proc = None
    raw_video_path = None

    try:
        port = choose_free_port()
        print(f"Starting Flask server on port {port}...")
        proc = run_flask(demo_module, port)

        print("Waiting for Flask server...")
        wait_for_server(port, proc)

        print("Recording dashboard...")
        raw_video_path = record_dashboard(port)
        print(f"Raw recording: {raw_video_path}")

        print("Adding title card and voiceover...")
        raw_clip = VideoFileClip(str(raw_video_path))
        title_clip = create_title_card(VIEWPORT_WIDTH, VIEWPORT_HEIGHT,
                                       TITLE_DURATION)

        final_clip = concatenate_videoclips([title_clip, raw_clip],
                                            method="compose")

        # Generate narration audio
        narration_path = OUTPUT_DIR / "narration.mp3"
        tts = gTTS(NARRATION, lang="en", slow=False)
        tts.save(str(narration_path))
        audio_clip = AudioFileClip(str(narration_path))

        # Trim audio if it is longer than the video
        if audio_clip.duration > final_clip.duration:
            audio_clip = audio_clip.subclipped(0, final_clip.duration)

        final_clip = final_clip.with_audio(audio_clip)

        print("Exporting final MP4...")
        final_clip.write_videofile(
            str(OUTPUT_PATH),
            codec="libx264",
            audio_codec="aac",
            fps=VIDEO_FPS,
        )

        final_clip.close()
        raw_clip.close()
        title_clip.close()
        audio_clip.close()

        print(f"Done. Final video saved to: {OUTPUT_PATH}")

    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            leftover_stdout, leftover_stderr = proc.communicate()
            if leftover_stdout or leftover_stderr:
                print("--- Flask stdout ---")
                print(leftover_stdout.decode(errors="replace"))
                print("--- Flask stderr ---")
                print(leftover_stderr.decode(errors="replace"))

        # Clean up temporary files
        if demo_app_path.exists():
            demo_app_path.unlink()
        if raw_video_path and raw_video_path.exists():
            raw_video_path.unlink()
        title_card_path = OUTPUT_DIR / "title_card.png"
        if title_card_path.exists():
            title_card_path.unlink()
        narration_path = OUTPUT_DIR / "narration.mp3"
        if narration_path.exists():
            narration_path.unlink()


if __name__ == "__main__":
    main()
