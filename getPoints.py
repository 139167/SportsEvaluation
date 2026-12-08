from __future__ import annotations

import argparse

from pose_scoring import DEFAULT_TEMPLATE_PATH, DEFAULT_VIDEO_PATH, extract_sequence_from_video, save_template


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="从标准示范视频中提取姿态角度序列并保存为评分模板。")
    parser.add_argument("--video", default=DEFAULT_VIDEO_PATH, help="标准示范视频路径，默认：CPAP_Boxing.mp4")
    parser.add_argument("--output", default=DEFAULT_TEMPLATE_PATH, help="模板输出路径，默认：template_data.pkl")
    parser.add_argument("--display", action="store_true", help="显示姿态提取过程，按 q 可提前退出")
    parser.add_argument("--screenshot", help="保存一张叠加 33 个关键点和 Pose Connections 骨骼连线的检测画面")
    parser.add_argument("--screenshot-frame", type=int, default=20, help="保存第几个检测到姿态的有效帧，默认：20")
    parser.add_argument("--print-angles", action="store_true", help="在控制台逐帧输出左右肘、左右膝、左右髋六个角度值")
    parser.add_argument("--console-screenshot", help="保存一张包含骨架叠加画面和控制台角度输出的运行证明截图")
    parser.add_argument("--max-detected-frames", type=int, help="检测到指定数量的有效姿态帧后自动结束，默认处理完整视频")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sequence = extract_sequence_from_video(
        args.video,
        display=args.display,
        window_name="Extracting Template",
        screenshot_path=args.screenshot,
        screenshot_frame=args.screenshot_frame,
        print_angles=args.print_angles,
        console_screenshot_path=args.console_screenshot,
        max_detected_frames=args.max_detected_frames,
    )
    save_template(sequence, args.output)
    print(f"✅ 示范视频提取完成：共提取 {len(sequence)} 帧标准动作数据，已保存到 {args.output}")
    if args.screenshot:
        print(f"✅ 姿态检测截图已保存到 {args.screenshot}")
    if args.console_screenshot:
        print(f"✅ getPoints.py --display 运行证明截图已保存到 {args.console_screenshot}")


if __name__ == "__main__":
    main()
