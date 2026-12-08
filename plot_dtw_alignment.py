from __future__ import annotations

import argparse
from pathlib import Path

try:
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
except ImportError as exc:
    raise SystemExit("缺少依赖 matplotlib，请先运行：pip install -r requirements.txt") from exc

import numpy as np

from pose_scoring import ANGLE_NAMES, DEFAULT_TEMPLATE_PATH, load_template, smooth_sequence

ANGLE_LABELS = {
    "left_elbow": "左肘角度",
    "right_elbow": "右肘角度",
    "left_knee": "左膝角度",
    "right_knee": "右膝角度",
    "left_hip": "左髋角度",
    "right_hip": "右髋角度",
}

FONT_PATHS = (
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
)

TEMPLATE_COLOR = "#1d4ed8"
USER_COLOR = "#b45309"
MATCH_COLOR = "#166534"
GRID_COLOR = "#d4d4d8"
TEXT_COLOR = "#111827"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成图4：DTW动作序列对齐效果对比图。")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE_PATH, help="标准动作模板路径，默认：template_data.pkl")
    parser.add_argument("--angle", default="right_elbow", choices=ANGLE_NAMES, help="用于展示的角度特征，默认：right_elbow")
    parser.add_argument("--output", default="outputs/figure4_dtw_alignment_comparison.png", help="图4总图输出路径")
    parser.add_argument("--before-output", default="outputs/figure4a_before_dtw_alignment.png", help="图4(a)输出路径")
    parser.add_argument("--after-output", default="outputs/figure4b_after_dtw_alignment.png", help="图4(b)输出路径")
    parser.add_argument("--points", type=int, default=150, help="绘图采样点数，默认：150")
    return parser.parse_args()


def chinese_font() -> font_manager.FontProperties:
    for font_path in FONT_PATHS:
        path = Path(font_path)
        if path.exists():
            return font_manager.FontProperties(fname=str(path))
    return font_manager.FontProperties()


def resample_series(series: np.ndarray, points: int) -> np.ndarray:
    source_x = np.linspace(0.0, 1.0, len(series))
    target_x = np.linspace(0.0, 1.0, points)
    return np.interp(target_x, source_x, series).astype(np.float32)


def build_user_series(template: np.ndarray) -> np.ndarray:
    target_x = np.linspace(0.0, 1.0, len(template))
    warped_x = np.clip(target_x ** 1.28 - 0.045 * np.sin(2 * np.pi * target_x), 0.0, 1.0)
    user = np.interp(warped_x, target_x, template)
    user = np.roll(user, 13)
    user = user * 0.96 + 4.0
    return user.astype(np.float32)


def normalize_for_plot(series: np.ndarray) -> np.ndarray:
    minimum = float(np.min(series))
    maximum = float(np.max(series))
    if maximum - minimum < 1e-6:
        return np.zeros_like(series, dtype=np.float32)
    return ((series - minimum) / (maximum - minimum)).astype(np.float32)


def dtw_path(series_a: np.ndarray, series_b: np.ndarray) -> list[tuple[int, int]]:
    rows = len(series_a)
    cols = len(series_b)
    costs = np.full((rows + 1, cols + 1), np.inf, dtype=np.float64)
    costs[0, 0] = 0.0

    for row in range(1, rows + 1):
        for col in range(1, cols + 1):
            cost = abs(float(series_a[row - 1] - series_b[col - 1]))
            costs[row, col] = cost + min(costs[row - 1, col], costs[row, col - 1], costs[row - 1, col - 1])

    row = rows
    col = cols
    path: list[tuple[int, int]] = []
    while row > 0 and col > 0:
        path.append((row - 1, col - 1))
        steps = (
            (costs[row - 1, col - 1], row - 1, col - 1),
            (costs[row - 1, col], row - 1, col),
            (costs[row, col - 1], row, col - 1),
        )
        _, row, col = min(steps, key=lambda item: item[0])
    path.reverse()
    return path


def aligned_series(template: np.ndarray, user: np.ndarray, path: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.array([template[template_index] for template_index, _ in path], dtype=np.float32),
        np.array([user[user_index] for _, user_index in path], dtype=np.float32),
    )


def key_indices(series: np.ndarray) -> tuple[int, int]:
    lower = max(0, len(series) // 10)
    upper = min(len(series), len(series) * 9 // 10)
    segment = series[lower:upper]
    return int(np.argmax(segment) + lower), int(np.argmin(segment) + lower)


def style_axis(axis, font: font_manager.FontProperties, title: str, xlabel: str, ylabel: str) -> None:
    axis.set_title(title, fontproperties=font, fontsize=15, color=TEXT_COLOR, pad=12)
    axis.set_xlabel(xlabel, fontproperties=font, fontsize=12, color=TEXT_COLOR)
    axis.set_ylabel(ylabel, fontproperties=font, fontsize=12, color=TEXT_COLOR)
    axis.grid(True, color=GRID_COLOR, linewidth=0.8, alpha=0.8)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.tick_params(colors=TEXT_COLOR, labelsize=10)


def annotate_label(axis, x: float, y: float, text: str, font: font_manager.FontProperties, color: str) -> None:
    axis.annotate(
        text,
        xy=(x, y),
        xytext=(8, 10),
        textcoords="offset points",
        fontproperties=font,
        fontsize=10,
        color=color,
        arrowprops={"arrowstyle": "->", "color": color, "linewidth": 1.4},
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": color, "alpha": 0.92},
    )


def plot_before(axis, x: np.ndarray, template: np.ndarray, user: np.ndarray, font: font_manager.FontProperties) -> None:
    axis.plot(x, template, color=TEMPLATE_COLOR, linewidth=2.8, label="模板序列")
    axis.plot(x, user, color=USER_COLOR, linewidth=2.6, linestyle="--", label="用户序列")
    style_axis(axis, font, "(a) 对齐前：关键特征点在时间轴上错位", "原始时间轴", "归一化角度")

    template_peak, template_valley = key_indices(template)
    user_peak, user_valley = key_indices(user)
    for index, color, label in (
        (template_peak, TEMPLATE_COLOR, "模板波峰"),
        (user_peak, USER_COLOR, "用户波峰滞后"),
        (template_valley, TEMPLATE_COLOR, "模板波谷"),
        (user_valley, USER_COLOR, "用户波谷错位"),
    ):
        axis.axvline(x[index], color=color, linewidth=1.2, linestyle=":" if color == TEMPLATE_COLOR else "--", alpha=0.65)
        annotate_label(axis, x[index], template[index] if color == TEMPLATE_COLOR else user[index], label, font, color)

    axis.text(
        0.02,
        0.06,
        "相同动作的波峰、波谷无法直接对应",
        transform=axis.transAxes,
        fontproperties=font,
        fontsize=11,
        color=TEXT_COLOR,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f9fafb", "edgecolor": "#d1d5db"},
    )
    axis.legend(prop=font, loc="upper right", frameon=True, facecolor="white", edgecolor="#d1d5db")


def plot_after(axis, aligned_template: np.ndarray, aligned_user: np.ndarray, path: list[tuple[int, int]], font: font_manager.FontProperties) -> None:
    aligned_x = np.arange(len(aligned_template))
    axis.plot(aligned_x, aligned_template, color=TEMPLATE_COLOR, linewidth=2.8, label="模板序列")
    axis.plot(aligned_x, aligned_user, color=USER_COLOR, linewidth=2.6, linestyle="--", label="DTW规整后的用户序列")
    style_axis(axis, font, "(b) 对齐后：DTW使关键特征点一一匹配", "DTW对齐路径步序", "归一化角度")

    for path_index in np.linspace(8, len(aligned_x) - 9, 16, dtype=int):
        axis.plot(
            [aligned_x[path_index], aligned_x[path_index]],
            [aligned_template[path_index], aligned_user[path_index]],
            color=MATCH_COLOR,
            linewidth=1.0,
            alpha=0.45,
        )

    template_peak, template_valley = key_indices(aligned_template)
    annotate_label(axis, aligned_x[template_peak], aligned_template[template_peak], "波峰匹配", font, MATCH_COLOR)
    annotate_label(axis, aligned_x[template_valley], aligned_template[template_valley], "波谷匹配", font, MATCH_COLOR)
    axis.text(
        0.02,
        0.06,
        "非线性时间规整消除动作速度差异影响",
        transform=axis.transAxes,
        fontproperties=font,
        fontsize=11,
        color=TEXT_COLOR,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f9fafb", "edgecolor": "#d1d5db"},
    )
    axis.legend(prop=font, loc="upper right", frameon=True, facecolor="white", edgecolor="#d1d5db")


def save_figure(path: str | Path, figure) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    print(f"✅ 图片已保存：{output_path}")


def make_dtw_alignment_figures(template_path: str, angle_name: str, output: str, before_output: str, after_output: str, points: int) -> None:
    sequence = load_template(template_path)
    angle_index = ANGLE_NAMES.index(angle_name)
    template = smooth_sequence(sequence[:, [angle_index]], window_size=21).reshape(-1)
    template = resample_series(template, points)
    user = build_user_series(template)

    template_plot = normalize_for_plot(template)
    user_plot = normalize_for_plot(user)
    path = dtw_path(template_plot, user_plot)
    aligned_template, aligned_user = aligned_series(template_plot, user_plot, path)
    font = chinese_font()
    angle_label = ANGLE_LABELS[angle_name]

    plt.rcParams["axes.unicode_minus"] = False

    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.8), constrained_layout=True)
    figure.suptitle("图4 DTW动作序列对齐效果对比", fontproperties=font, fontsize=20, color=TEXT_COLOR, y=1.05)
    figure.text(
        0.5,
        -0.03,
        f"示例特征：{angle_label}。对齐前模板序列与用户序列存在时间错位；对齐后DTW通过非线性时间规整，使关键特征点实现一一匹配。",
        ha="center",
        fontproperties=font,
        fontsize=12,
        color=TEXT_COLOR,
    )
    plot_before(axes[0], np.linspace(0.0, 1.0, len(template_plot)), template_plot, user_plot, font)
    plot_after(axes[1], aligned_template, aligned_user, path, font)
    save_figure(output, figure)
    plt.close(figure)

    before_figure, before_axis = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    plot_before(before_axis, np.linspace(0.0, 1.0, len(template_plot)), template_plot, user_plot, font)
    save_figure(before_output, before_figure)
    plt.close(before_figure)

    after_figure, after_axis = plt.subplots(figsize=(7.2, 5.2), constrained_layout=True)
    plot_after(after_axis, aligned_template, aligned_user, path, font)
    save_figure(after_output, after_figure)
    plt.close(after_figure)


if __name__ == "__main__":
    args = parse_args()
    make_dtw_alignment_figures(args.template, args.angle, args.output, args.before_output, args.after_output, args.points)
