from __future__ import annotations

import argparse

from pose_scoring import DEFAULT_TEMPLATE_PATH, DEFAULT_VIDEO_PATH, load_template, score_video_stream


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="基于 MediaPipe 姿态估计和 DTW 的体育动作智能打分系统。")
    parser.add_argument("--source", default=DEFAULT_VIDEO_PATH, help="待评分视频路径或摄像头编号，默认：CPAP_Boxing.mp4；摄像头可传 0")
    parser.add_argument("--template", default=DEFAULT_TEMPLATE_PATH, help="标准动作模板路径，默认：template_data.pkl")
    parser.add_argument("--no-display", action="store_true", help="不显示实时可视化窗口，仅输出最终得分")
    parser.add_argument("--ready-ratio", type=float, default=0.8, help="开始评分所需的最小采集比例，默认：0.8")
    parser.add_argument("--screenshot", help="保存一张包含原始视频、骨架叠加、评分面板、进度条和操作提示的实时评分画面")
    parser.add_argument("--screenshot-frame", type=int, default=1, help="保存第几个检测到姿态的有效帧，默认：1")
    parser.add_argument("--max-detected-frames", type=int, help="检测到指定数量的有效姿态帧后自动结束，默认处理完整视频")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    template_sequence = load_template(args.template)
    print("🎯 体育智能打分系统启动，请模仿标准动作。")
    score = score_video_stream(
        video_source=args.source,
        template_sequence=template_sequence,
        display=not args.no_display,
        min_ready_ratio=args.ready_ratio,
        screenshot_path=args.screenshot,
        screenshot_frame=args.screenshot_frame,
        max_detected_frames=args.max_detected_frames,
    )
    if score is None:
        print("未检测到可评分动作。")
        return
    print(
        "最终得分："
        f"{score.final_score:.2f}，"
        f"姿态相似度：{score.similarity_score:.2f}，"
        f"动作稳定性：{score.stability_score:.2f}，"
        f"节奏完整度：{score.rhythm_score:.2f}"
    )


if __name__ == "__main__":
    main()
