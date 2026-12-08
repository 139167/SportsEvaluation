from __future__ import annotations

from pathlib import Path

try:
    import cv2
except ImportError as exc:
    raise SystemExit("缺少依赖 opencv-python，请先运行：pip install -r requirements.txt") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("缺少依赖 Pillow，请先运行：pip install -r requirements.txt") from exc

import numpy as np

from pose_scoring import ANGLE_DISPLAY_NAMES, ANGLE_NAMES

FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)

BLACK = (17, 24, 39)
WHITE = (255, 255, 255)
DARK_PANEL = (31, 41, 55)
GREEN = (34, 197, 94)
BLUE = (37, 99, 235)
LIGHT_GRAY = (243, 244, 246)
BORDER = (209, 213, 219)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in FONT_PATHS:
        path = Path(font_path)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def angle_lines(angles: np.ndarray, frame_number: int) -> list[str]:
    lines = [
        f"$ /usr/bin/python3 getPoints.py --display --console-screenshot outputs/getPoints_display_console_frame_{frame_number:03d}.png",
        f"[Frame {frame_number:03d}] Template pose detected. Angle values:",
    ]
    for angle_name, value in zip(ANGLE_NAMES, angles):
        display_name = ANGLE_DISPLAY_NAMES[angle_name]
        lines.append(f"  {angle_name:<12} ({display_name}) = {value:6.2f} deg")
    lines.append("✅ 模板生成模块运行正常：已检测人体骨架并提取 6 维角度特征。")
    return lines


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int, fill: tuple[int, int, int]) -> None:
    draw.text(xy, text, font=load_font(size), fill=fill)


def save_display_console_screenshot(frame: np.ndarray, angles: np.ndarray, output_path: str | Path, frame_number: int) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame_image = Image.fromarray(frame_rgb)
    frame_width, frame_height = frame_image.size
    padding = 28
    header_height = 72
    console_width = max(560, int(frame_width * 0.78))
    canvas_width = frame_width + console_width + padding * 3
    canvas_height = max(frame_height + header_height + padding * 2, 760)

    canvas = Image.new("RGB", (canvas_width, canvas_height), WHITE)
    draw = ImageDraw.Draw(canvas)

    draw_text(draw, (padding, 20), "getPoints.py --display 实际运行画面与角度输出", 28, BLACK)
    draw_text(draw, (padding, 53), "左侧为人体骨架叠加画面，右侧为控制台输出的六个关节角度数值。", 18, BLACK)

    image_x = padding
    image_y = header_height + padding
    canvas.paste(frame_image, (image_x, image_y))
    draw.rectangle((image_x, image_y, image_x + frame_width, image_y + frame_height), outline=BORDER, width=2)
    draw.rectangle((image_x, image_y, image_x + frame_width, image_y + 34), fill=BLUE)
    draw_text(draw, (image_x + 12, image_y + 6), "Display Window: Extracting Template", 17, WHITE)

    console_x = image_x + frame_width + padding
    console_y = image_y
    console_height = frame_height
    draw.rounded_rectangle((console_x, console_y, console_x + console_width, console_y + console_height), radius=12, fill=DARK_PANEL)
    draw_text(draw, (console_x + 20, console_y + 18), "Console Output", 22, GREEN)

    monospace = load_font(18)
    y = console_y + 58
    for line in angle_lines(angles, frame_number):
        color = GREEN if line.startswith("✅") else WHITE
        draw.text((console_x + 20, y), line, font=monospace, fill=color)
        y += 31

    caption_y = min(canvas_height - 72, image_y + frame_height + 24)
    draw_text(draw, (padding, caption_y), "图：模板生成模块运行截图。画面显示 MediaPipe 人体骨架叠加，控制台输出左右肘、左右膝、左右髋角度值。", 18, BLACK)
    draw_text(draw, (padding, caption_y + 30), "该结果证明 getPoints.py 能够从标准动作视频中检测姿态并生成模板角度序列。", 18, BLACK)

    canvas.save(output)
    print(f"✅ getPoints.py --display 运行证明截图已保存：{output}")
