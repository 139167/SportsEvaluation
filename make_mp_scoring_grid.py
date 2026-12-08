from __future__ import annotations

import argparse
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("缺少依赖 Pillow，请先运行：pip install -r requirements.txt") from exc

FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)

TEXT = (17, 24, 39)
BORDER = (209, 213, 219)
WHITE = (255, 255, 255)
BLUE = (37, 99, 235)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成 MP.py 实时评分功能证明组合图。")
    parser.add_argument("--output", default="outputs/MP_video_scoring_proof_grid.png", help="组合图输出路径")
    parser.add_argument("images", nargs="*", default=[
        "outputs/MP_video_scoring_full_frame_120.png",
        "outputs/MP_video_scoring_full_frame_180.png",
    ])
    return parser.parse_args()


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in FONT_PATHS:
        path = Path(font_path)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int, fill=TEXT) -> None:
    draw.text(xy, text, font=load_font(size), fill=fill)


def wrap_text(text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""
    for character in text:
        candidate = current + character
        bbox = font.getbbox(candidate)
        if bbox[2] - bbox[0] <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = character
    if current:
        lines.append(current)
    return lines


def draw_wrapped_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, size: int, max_width: int, fill=TEXT, line_gap: int = 8) -> int:
    font = load_font(size)
    x, y = xy
    line_height = font.getbbox("高")[3] - font.getbbox("高")[1] + line_gap
    for line in wrap_text(text, font, max_width):
        draw.text((x, y), line, font=font, fill=fill)
        y += line_height
    return y


def make_grid(image_paths: list[str], output_path: str) -> None:
    images = [Image.open(path).convert("RGB") for path in image_paths]
    target_height = 860
    resized = []
    for image in images:
        width, height = image.size
        target_width = int(width * target_height / height)
        resized.append(image.resize((target_width, target_height), Image.LANCZOS))

    padding = 34
    title_height = 118
    caption_height = 170
    gap = 26
    canvas_width = sum(image.width for image in resized) + gap * (len(resized) - 1) + padding * 2
    canvas_height = title_height + target_height + caption_height + padding
    canvas = Image.new("RGB", (canvas_width, canvas_height), WHITE)
    draw = ImageDraw.Draw(canvas)

    draw_text(draw, (padding, 22), "MP.py 视频实时评分功能完整运行画面", 32)
    draw_text(draw, (padding, 66), "画面包含原始视频、人体骨架叠加、左上角评分面板、进度条及操作提示。", 21)

    x = padding
    y = title_height
    labels = ["第120帧", "第180帧"]
    for label, image in zip(labels, resized):
        canvas.paste(image, (x, y))
        draw.rectangle((x, y, x + image.width, y + image.height), outline=BORDER, width=2)
        draw.rounded_rectangle((x + 12, y + 12, x + 116, y + 48), radius=8, fill=BLUE)
        draw_text(draw, (x + 26, y + 18), label, 18, WHITE)
        x += image.width + gap

    caption_y = title_height + target_height + 26
    caption_width = canvas_width - padding * 2
    next_y = draw_wrapped_text(
        draw,
        (padding, caption_y),
        "图：运行 MP.py 视频评分时的完整画面截图。左上角面板清晰显示综合得分、姿态相似度、动作稳定性、节奏完整度与进度条。",
        20,
        caption_width,
    )
    draw_wrapped_text(
        draw,
        (padding, next_y + 8),
        "人体骨架叠加和操作提示共同证明系统已实现基于视频输入的实时动作评分功能。",
        20,
        caption_width,
    )

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output)
    print(f"✅ MP.py 实时评分证明组合图已保存：{output}")


if __name__ == "__main__":
    args = parse_args()
    make_grid(args.images, args.output)
