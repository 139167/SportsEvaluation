from __future__ import annotations

import argparse
import math
from pathlib import Path

try:
    import cv2
except ImportError as exc:
    raise SystemExit("缺少依赖 opencv-python，请先运行：pip install -r requirements.txt") from exc

try:
    import mediapipe as mp
    from mediapipe.framework.formats import landmark_pb2
except ImportError as exc:
    raise SystemExit("缺少依赖 mediapipe，请先运行：pip install -r requirements.txt") from exc

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError as exc:
    raise SystemExit("缺少依赖 Pillow，请先运行：pip install -r requirements.txt") from exc

import numpy as np

from pose_scoring import ANGLE_NAMES, ANGLE_TRIPLETS, DEFAULT_VIDEO_PATH, JOINT_INDEX, joint_angle

ANGLE_LABELS = {
    "left_elbow": ("左肘", "左臂屈伸程度"),
    "right_elbow": ("右肘", "右臂屈伸程度"),
    "left_knee": ("左膝", "左腿屈伸程度"),
    "right_knee": ("右膝", "右腿屈伸程度"),
    "left_hip": ("左髋", "左侧躯干与大腿夹角"),
    "right_hip": ("右髋", "右侧躯干与大腿夹角"),
}

GREEN = (0, 190, 0)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成擒敌拳关键帧六个关节角度标注图。")
    parser.add_argument("--video", default=DEFAULT_VIDEO_PATH, help="标准动作视频路径，默认：CPAP_Boxing.mp4")
    parser.add_argument("--output", default="outputs/pose_angle_annotation.png", help="标注图输出路径")
    parser.add_argument("--frame-index", type=int, default=80, help="优先使用的视频帧序号，默认：80")
    parser.add_argument("--max-search", type=int, default=120, help="从指定帧开始最多向后搜索的帧数，默认：120")
    return parser.parse_args()


def point_from_landmark(landmarks, name: str, width: int, height: int) -> np.ndarray:
    landmark = landmarks[JOINT_INDEX[name]]
    return np.array([landmark.x * width, landmark.y * height], dtype=np.float32)


def load_pose_frame(video_path: str, frame_index: int, max_search: int):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    mp_pose = mp.solutions.pose
    capture.set(cv2.CAP_PROP_POS_FRAMES, max(frame_index, 0))
    with mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5) as pose:
        searched = 0
        while searched < max_search:
            success, frame = capture.read()
            if not success:
                break
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)
            if results.pose_landmarks:
                actual_frame = int(capture.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                capture.release()
                return frame, results.pose_landmarks.landmark, actual_frame
            searched += 1

    capture.release()
    raise RuntimeError("未在指定范围内检测到有效人体姿态，请调整 --frame-index 或 --max-search")


def angle_degrees(vector: np.ndarray) -> float:
    return float(math.degrees(math.atan2(vector[1], vector[0])))


def normalize_sweep(start_angle: float, end_angle: float) -> tuple[float, float]:
    while end_angle < start_angle:
        end_angle += 360.0
    if end_angle - start_angle > 180.0:
        start_angle, end_angle = end_angle, start_angle + 360.0
    return start_angle, end_angle


def arc_points(center: np.ndarray, point_a: np.ndarray, point_c: np.ndarray, radius: float) -> np.ndarray:
    start = angle_degrees(point_a - center)
    end = angle_degrees(point_c - center)
    start, end = normalize_sweep(start, end)
    values = np.linspace(math.radians(start), math.radians(end), 36)
    points = np.column_stack((center[0] + radius * np.cos(values), center[1] + radius * np.sin(values)))
    return points.astype(np.int32)


def load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for font_path in FONT_PATHS:
        path = Path(font_path)
        if path.exists():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


def put_chinese_text(
    frame: np.ndarray,
    text: str,
    origin: tuple[int, int],
    font_size: int = 22,
    text_color: tuple[int, int, int] = WHITE,
    background_color: tuple[int, int, int] | None = BLACK,
) -> None:
    image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(image)
    font = load_font(font_size)
    x, y = origin
    bbox = draw.textbbox((x, y), text, font=font)
    if background_color is not None:
        rgb_background = tuple(reversed(background_color))
        draw.rectangle((bbox[0] - 6, bbox[1] - 4, bbox[2] + 6, bbox[3] + 4), fill=rgb_background)
    rgb_text = tuple(reversed(text_color))
    draw.text((x, y), text, font=font, fill=rgb_text)
    frame[:] = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def draw_angle_arc(frame: np.ndarray, points: dict[str, np.ndarray], angle_name: str, triplet: tuple[str, str, str]) -> None:
    point_a, center, point_c = (points[name] for name in triplet)
    radius = max(18.0, min(np.linalg.norm(point_a - center), np.linalg.norm(point_c - center)) * 0.35)
    polyline = arc_points(center, point_a, point_c, radius)
    cv2.polylines(frame, [polyline], False, GREEN, 4, cv2.LINE_AA)

    angle_value = joint_angle(
        np.array([point_a[0], point_a[1], 0.0], dtype=np.float32),
        np.array([center[0], center[1], 0.0], dtype=np.float32),
        np.array([point_c[0], point_c[1], 0.0], dtype=np.float32),
    )
    label, _ = ANGLE_LABELS[angle_name]
    label_point = polyline[len(polyline) // 2]
    text_x = int(np.clip(label_point[0] + 8, 0, frame.shape[1] - 95))
    text_y = int(np.clip(label_point[1] - 24, 0, frame.shape[0] - 28))
    put_chinese_text(frame, f"{label} {angle_value:.0f}°", (text_x, text_y), font_size=22)


def draw_pose_skeleton(frame: np.ndarray, landmarks) -> None:
    height, width = frame.shape[:2]
    mp_pose = mp.solutions.pose
    landmark_list = landmark_pb2.NormalizedLandmarkList()
    landmark_list.landmark.extend(landmarks)
    mp.solutions.drawing_utils.draw_landmarks(frame, landmark_list, mp_pose.POSE_CONNECTIONS)

    for joint_name in JOINT_INDEX:
        point = point_from_landmark(landmarks, joint_name, width, height).astype(int)
        cv2.circle(frame, tuple(point), 5, WHITE, -1, cv2.LINE_AA)
        cv2.circle(frame, tuple(point), 5, GREEN, 2, cv2.LINE_AA)


def add_caption(frame: np.ndarray, actual_frame: int) -> np.ndarray:
    height, width = frame.shape[:2]
    caption_height = 185
    canvas = np.full((height + caption_height, width, 3), 255, dtype=np.uint8)
    canvas[:height] = frame

    put_chinese_text(canvas, f"图：擒敌拳标准动作第 {actual_frame} 帧关键姿态角度标注", (22, height + 18), font_size=24, text_color=BLACK, background_color=None)
    put_chinese_text(canvas, "绿色弧线标注左右肘、左右膝、左右髋共六个角度，各角度对应动作含义见表2。", (22, height + 55), font_size=21, text_color=BLACK, background_color=None)
    put_chinese_text(canvas, "左肘/右肘：左右臂屈伸程度；左膝/右膝：左右腿屈伸程度。", (22, height + 92), font_size=20, text_color=BLACK, background_color=None)
    put_chinese_text(canvas, "左髋/右髋：左右侧躯干与大腿夹角。", (22, height + 126), font_size=20, text_color=BLACK, background_color=None)
    return canvas


def annotate_pose_angles(video_path: str, output_path: str, frame_index: int, max_search: int) -> None:
    frame, landmarks, actual_frame = load_pose_frame(video_path, frame_index, max_search)
    height, width = frame.shape[:2]
    points = {name: point_from_landmark(landmarks, name, width, height) for name in JOINT_INDEX}

    annotated = frame.copy()
    draw_pose_skeleton(annotated, landmarks)
    for angle_name, triplet in zip(ANGLE_NAMES, ANGLE_TRIPLETS):
        draw_angle_arc(annotated, points, angle_name, triplet)

    annotated = add_caption(annotated, actual_frame)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), annotated):
        raise RuntimeError(f"标注图保存失败：{output}")
    print(f"✅ 六角度标注图已保存：{output}")


if __name__ == "__main__":
    args = parse_args()
    annotate_pose_angles(args.video, args.output, args.frame_index, args.max_search)
