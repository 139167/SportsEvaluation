from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
except ImportError as exc:
    raise SystemExit("缺少依赖 opencv-python，请先运行：pip install -r requirements.txt") from exc

try:
    import mediapipe as mp
except ImportError as exc:
    raise SystemExit("缺少依赖 mediapipe，请先运行：pip install -r requirements.txt") from exc

import numpy as np

ANGLE_NAMES = (
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
)

ANGLE_DISPLAY_NAMES = {
    "left_elbow": "左肘",
    "right_elbow": "右肘",
    "left_knee": "左膝",
    "right_knee": "右膝",
    "left_hip": "左髋",
    "right_hip": "右髋",
}

JOINT_INDEX = {
    "left_shoulder": 11,
    "left_elbow": 13,
    "left_wrist": 15,
    "right_shoulder": 12,
    "right_elbow": 14,
    "right_wrist": 16,
    "left_hip": 23,
    "left_knee": 25,
    "left_ankle": 27,
    "right_hip": 24,
    "right_knee": 26,
    "right_ankle": 28,
}

ANGLE_TRIPLETS = (
    ("left_shoulder", "left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow", "right_wrist"),
    ("left_hip", "left_knee", "left_ankle"),
    ("right_hip", "right_knee", "right_ankle"),
    ("left_shoulder", "left_hip", "left_knee"),
    ("right_shoulder", "right_hip", "right_knee"),
)

DEFAULT_TEMPLATE_PATH = "template_data.pkl"
DEFAULT_VIDEO_PATH = "CPAP_Boxing.mp4"


def landmark_point(landmarks, name: str, image_width: int, image_height: int) -> np.ndarray:
    landmark = landmarks[JOINT_INDEX[name]]
    return np.array(
        [
            landmark.x * image_width,
            landmark.y * image_height,
            landmark.z * image_width,
        ],
        dtype=np.float32,
    )


def joint_angle(point_a: np.ndarray, point_b: np.ndarray, point_c: np.ndarray) -> float:
    vector_a = point_a - point_b
    vector_b = point_c - point_b
    denominator = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)
    if denominator < 1e-6:
        return 0.0
    cosine = float(np.dot(vector_a, vector_b) / denominator)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def extract_angles(landmarks, image_width: int, image_height: int) -> np.ndarray:
    points = {
        name: landmark_point(landmarks, name, image_width, image_height)
        for name in JOINT_INDEX
    }
    return np.array(
        [joint_angle(points[a], points[b], points[c]) for a, b, c in ANGLE_TRIPLETS],
        dtype=np.float32,
    )


def smooth_sequence(sequence: np.ndarray, window_size: int = 5) -> np.ndarray:
    if len(sequence) == 0 or window_size <= 1:
        return sequence.astype(np.float32, copy=False)
    window_size = min(window_size, len(sequence))
    kernel = np.ones(window_size, dtype=np.float32) / window_size
    smoothed_columns = [np.convolve(sequence[:, i], kernel, mode="same") for i in range(sequence.shape[1])]
    return np.stack(smoothed_columns, axis=1).astype(np.float32)


def normalize_sequence(sequence: np.ndarray) -> np.ndarray:
    sequence = np.asarray(sequence, dtype=np.float32)
    if sequence.ndim != 2 or sequence.shape[1] != len(ANGLE_NAMES):
        raise ValueError(f"动作序列应为二维数组，形状为 (帧数, {len(ANGLE_NAMES)})")
    if len(sequence) == 0:
        raise ValueError("动作序列为空，无法用于模板或评分")
    mean = sequence.mean(axis=0, keepdims=True)
    std = sequence.std(axis=0, keepdims=True)
    return (sequence - mean) / np.maximum(std, 1e-6)


def save_template(sequence: np.ndarray, template_path: str | Path) -> None:
    template_path = Path(template_path)
    with template_path.open("wb") as file:
        pickle.dump(np.asarray(sequence, dtype=np.float32), file)


def load_template(template_path: str | Path) -> np.ndarray:
    template_path = Path(template_path)
    with template_path.open("rb") as file:
        sequence = pickle.load(file)
    return np.asarray(sequence, dtype=np.float32)


@dataclass(frozen=True)
class ScoreBreakdown:
    final_score: float
    similarity_score: float
    stability_score: float
    rhythm_score: float
    dtw_distance: float
    detected_frames: int
    template_frames: int


def _try_fastdtw(user_sequence: np.ndarray, template_sequence: np.ndarray) -> float | None:
    try:
        from fastdtw import fastdtw
    except ImportError:
        return None

    distance, _ = fastdtw(
        user_sequence,
        template_sequence,
        dist=lambda a, b: float(np.linalg.norm(np.asarray(a) - np.asarray(b))),
    )
    return float(distance)


def _banded_dtw_distance(
    user_sequence: np.ndarray,
    template_sequence: np.ndarray,
    window_ratio: float = 0.12,
) -> float:
    user_len = len(user_sequence)
    template_len = len(template_sequence)
    window = max(abs(user_len - template_len), int(max(user_len, template_len) * window_ratio), 8)
    previous = np.full(template_len + 1, np.inf, dtype=np.float64)
    current = np.full(template_len + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0

    for i in range(1, user_len + 1):
        current.fill(np.inf)
        start = max(1, i - window)
        end = min(template_len, i + window)
        for j in range(start, end + 1):
            cost = float(np.linalg.norm(user_sequence[i - 1] - template_sequence[j - 1]))
            current[j] = cost + min(previous[j], current[j - 1], previous[j - 1])
        previous, current = current, previous

    distance = float(previous[template_len])
    if np.isfinite(distance):
        return distance
    return _full_dtw_distance(user_sequence, template_sequence)


def _full_dtw_distance(user_sequence: np.ndarray, template_sequence: np.ndarray) -> float:
    template_len = len(template_sequence)
    previous = np.full(template_len + 1, np.inf, dtype=np.float64)
    current = np.full(template_len + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0

    for i in range(1, len(user_sequence) + 1):
        current.fill(np.inf)
        for j in range(1, template_len + 1):
            cost = float(np.linalg.norm(user_sequence[i - 1] - template_sequence[j - 1]))
            current[j] = cost + min(previous[j], current[j - 1], previous[j - 1])
        previous, current = current, previous

    return float(previous[template_len])


def dtw_distance(user_sequence: np.ndarray, template_sequence: np.ndarray) -> float:
    fast_distance = _try_fastdtw(user_sequence, template_sequence)
    if fast_distance is not None:
        return fast_distance
    return _banded_dtw_distance(user_sequence, template_sequence)


def calculate_score(
    user_sequence: np.ndarray,
    template_sequence: np.ndarray,
    similarity_weight: float = 0.65,
    stability_weight: float = 0.20,
    rhythm_weight: float = 0.15,
) -> ScoreBreakdown:
    user_sequence = np.asarray(user_sequence, dtype=np.float32)
    template_sequence = np.asarray(template_sequence, dtype=np.float32)
    if len(user_sequence) == 0:
        return ScoreBreakdown(0.0, 0.0, 0.0, 0.0, float("inf"), 0, len(template_sequence))

    user_normalized = normalize_sequence(smooth_sequence(user_sequence))
    template_normalized = normalize_sequence(smooth_sequence(template_sequence))
    distance = dtw_distance(user_normalized, template_normalized)
    path_length = max(len(user_sequence), len(template_sequence), 1)
    average_distance = distance / path_length

    similarity_score = max(0.0, 100.0 - average_distance * 22.0)

    user_motion = np.diff(user_sequence, axis=0)
    template_motion = np.diff(template_sequence, axis=0)
    if len(user_motion) == 0 or len(template_motion) == 0:
        stability_score = 0.0
    else:
        motion_gap = abs(float(np.std(user_motion)) - float(np.std(template_motion)))
        stability_score = max(0.0, 100.0 - motion_gap * 3.0)

    rhythm_gap = abs(len(user_sequence) - len(template_sequence)) / max(len(template_sequence), 1)
    rhythm_score = max(0.0, 100.0 - rhythm_gap * 100.0)

    total_weight = similarity_weight + stability_weight + rhythm_weight
    final_score = (
        similarity_score * similarity_weight
        + stability_score * stability_weight
        + rhythm_score * rhythm_weight
    ) / total_weight

    return ScoreBreakdown(
        final_score=float(np.clip(final_score, 0.0, 100.0)),
        similarity_score=float(np.clip(similarity_score, 0.0, 100.0)),
        stability_score=float(np.clip(stability_score, 0.0, 100.0)),
        rhythm_score=float(np.clip(rhythm_score, 0.0, 100.0)),
        dtw_distance=distance,
        detected_frames=len(user_sequence),
        template_frames=len(template_sequence),
    )


def open_video_source(source: str) -> cv2.VideoCapture:
    if source.isdigit():
        return cv2.VideoCapture(int(source))
    return cv2.VideoCapture(source)


def extract_sequence_from_video(
    video_source: str,
    display: bool = False,
    window_name: str = "Pose Extraction",
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
    screenshot_path: str | Path | None = None,
    screenshot_frame: int = 1,
    print_angles: bool = False,
    console_screenshot_path: str | Path | None = None,
    max_detected_frames: int | None = None,
) -> np.ndarray:
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    capture = open_video_source(video_source)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频源：{video_source}")

    sequence: list[np.ndarray] = []
    screenshot_saved = False
    console_screenshot_saved = False
    screenshot_frame = max(1, screenshot_frame)
    if max_detected_frames is not None:
        max_detected_frames = max(1, max_detected_frames)
    with mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=min_detection_confidence,
        min_tracking_confidence=min_tracking_confidence,
    ) as pose:
        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break

            image_height, image_width, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                angles = extract_angles(results.pose_landmarks.landmark, image_width, image_height)
                sequence.append(angles)
                if display or screenshot_path or console_screenshot_path:
                    mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                if print_angles:
                    values = ", ".join(
                        f"{ANGLE_DISPLAY_NAMES[name]}={angle:.2f}°"
                        for name, angle in zip(ANGLE_NAMES, angles)
                    )
                    print(f"Frame {len(sequence):04d}: {values}")
                if screenshot_path and not screenshot_saved and len(sequence) >= screenshot_frame:
                    output_path = Path(screenshot_path)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(output_path), frame):
                        raise RuntimeError(f"截图保存失败：{output_path}")
                    screenshot_saved = True
                if console_screenshot_path and not console_screenshot_saved and len(sequence) >= screenshot_frame:
                    from getpoints_display_capture import save_display_console_screenshot

                    save_display_console_screenshot(frame, angles, console_screenshot_path, len(sequence))
                    console_screenshot_saved = True
                if max_detected_frames is not None and len(sequence) >= max_detected_frames:
                    break

            if display:
                cv2.imshow(window_name, frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    capture.release()
    if display:
        cv2.destroyAllWindows()

    if not sequence:
        raise RuntimeError("未检测到有效人体姿态，请检查视频内容、光照、人物是否完整入镜")
    if screenshot_path and not screenshot_saved:
        raise RuntimeError("未保存截图：检测帧数不足或未出现有效人体姿态")
    if console_screenshot_path and not console_screenshot_saved:
        raise RuntimeError("未保存运行证明截图：检测帧数不足或未出现有效人体姿态")
    return np.asarray(sequence, dtype=np.float32)


def draw_score_panel(frame: np.ndarray, score: ScoreBreakdown | None, progress: float) -> None:
    panel_x = 12
    panel_y = 12
    panel_width = 500
    panel_height = 215
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (18, 24, 38), -1)
    cv2.rectangle(frame, (panel_x, panel_y), (panel_x + panel_width, panel_y + panel_height), (96, 165, 250), 2)

    cv2.putText(frame, "Sports Action Scoring", (panel_x + 18, panel_y + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (230, 245, 255), 2, cv2.LINE_AA)
    if score is None:
        cv2.putText(frame, "Final Score: --", (panel_x + 18, panel_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, "Collecting pose frames...", (panel_x + 18, panel_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, "Similarity: --   Stability: --   Rhythm: --", (panel_x + 18, panel_y + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 220, 230), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, f"Final Score: {score.final_score:.1f}", (panel_x + 18, panel_y + 78), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3, cv2.LINE_AA)
        cv2.putText(frame, f"Similarity: {score.similarity_score:.1f}", (panel_x + 18, panel_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Stability: {score.stability_score:.1f}", (panel_x + 185, panel_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, f"Rhythm: {score.rhythm_score:.1f}", (panel_x + 352, panel_y + 118), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, f"DTW distance: {score.dtw_distance:.2f}", (panel_x + 18, panel_y + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 220, 230), 1, cv2.LINE_AA)

    progress = min(max(progress, 0.0), 1.0)
    bar_x = panel_x + 18
    bar_y = panel_y + 168
    bar_width = panel_width - 36
    bar_height = 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (55, 65, 81), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (34, 197, 94), -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (230, 230, 230), 1)
    cv2.putText(frame, f"Progress: {progress * 100:.0f}%", (bar_x, panel_y + 207), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 235), 1, cv2.LINE_AA)
    cv2.putText(frame, "Operation: press 'q' to quit", (panel_x + 250, panel_y + 207), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 245, 235), 1, cv2.LINE_AA)


def score_video_stream(
    video_source: str,
    template_sequence: np.ndarray,
    display: bool = True,
    min_ready_ratio: float = 0.8,
    screenshot_path: str | Path | None = None,
    screenshot_frame: int = 1,
    max_detected_frames: int | None = None,
) -> ScoreBreakdown | None:
    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    capture = open_video_source(video_source)
    if not capture.isOpened():
        raise RuntimeError(f"无法打开视频源：{video_source}")

    user_buffer: list[np.ndarray] = []
    latest_score: ScoreBreakdown | None = None
    min_ready_frames = max(1, int(len(template_sequence) * min_ready_ratio))
    screenshot_saved = False
    screenshot_frame = max(1, screenshot_frame)
    if max_detected_frames is not None:
        max_detected_frames = max(1, max_detected_frames)

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while capture.isOpened():
            success, frame = capture.read()
            if not success:
                break

            image_height, image_width, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(rgb_frame)

            if results.pose_landmarks:
                user_buffer.append(extract_angles(results.pose_landmarks.landmark, image_width, image_height))
                if len(user_buffer) > len(template_sequence):
                    user_buffer.pop(0)

                if len(user_buffer) >= min_ready_frames:
                    latest_score = calculate_score(np.asarray(user_buffer, dtype=np.float32), template_sequence)

                if display or screenshot_path:
                    mp_draw.draw_landmarks(frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

            if display or screenshot_path:
                progress = len(user_buffer) / max(len(template_sequence), 1)
                draw_score_panel(frame, latest_score, progress)
                cv2.putText(frame, "Press 'q' to quit", (10, image_height - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2, cv2.LINE_AA)
                if screenshot_path and not screenshot_saved and len(user_buffer) >= screenshot_frame:
                    output_path = Path(screenshot_path)
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    if not cv2.imwrite(str(output_path), frame):
                        raise RuntimeError(f"实时评分截图保存失败：{output_path}")
                    screenshot_saved = True
                if display:
                    cv2.imshow("Sports Intelligent Scoring", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            if max_detected_frames is not None and len(user_buffer) >= max_detected_frames:
                break

    capture.release()
    if display:
        cv2.destroyAllWindows()

    if screenshot_path and not screenshot_saved:
        raise RuntimeError("未保存实时评分截图：检测帧数不足或未出现有效人体姿态")
    if latest_score is None and user_buffer:
        latest_score = calculate_score(np.asarray(user_buffer, dtype=np.float32), template_sequence)
    return latest_score
