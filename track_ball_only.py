"""
track_ball_only.py
- 목적: 스트라이크존/판정 로직과 연결하지 않고, "공 추적"만 단독으로 먼저 검증한다.
- ball_tracker.py 의 BallTracker(배경차분 + 원형도 + 정지물체 제외, 색상 임계값 안 씀)를 그대로 사용.
- 여러 영상(baseball1.mp4 ~ baseball9.mp4)에 바로바로 테스트할 수 있게 파일명을 인자로 받는다.

사용법:
    python track_ball_only.py                          # 기본값(baseball9.mp4) 실행, 화면 표시
    python track_ball_only.py baseball7.mp4             # 위치 인자로 파일명 지정 (가장 간단)
    python track_ball_only.py --video baseball7.mp4     # 옵션으로도 지정 가능 (동일)
    python track_ball_only.py baseball3.mp4 --no-show --save out3.mp4
    python track_ball_only.py baseball9.mp4 --min-radius 3 --max-radius 50 --min-circularity 0.6

정지 물체 오탐이 계속되면(트레일이 한 점에 고정):
    python track_ball_only.py baseball9.mp4 --static-lock-frames 4 --static-tolerance 10

조작:
    재생 중 'q' 또는 ESC 를 누르면 종료.
"""

import argparse
import os
import sys

import cv2

from ball_tracker import BallTracker, BallTrackerConfig


def parse_args():
    p = argparse.ArgumentParser(description="공 추적 단독 테스트 스크립트")
    p.add_argument(
        "video_pos", nargs="?", default=None,
        help="입력 영상 파일 (위치 인자, 예: baseball9.mp4). --video 와 동시 지정 시 이게 우선",
    )
    p.add_argument("--video", default="baseball9.mp4", help="입력 영상 파일 (기본: baseball9.mp4)")
    p.add_argument("--save", default=None, help="결과 영상을 저장할 파일 경로 (예: out.mp4). 지정 안 하면 저장 안 함")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음(서버/배치 실행용)")
    p.add_argument("--min-radius", type=int, default=4, help="공으로 볼 최소 반지름(px)")
    p.add_argument("--max-radius", type=int, default=40, help="공으로 볼 최대 반지름(px)")
    p.add_argument("--min-circularity", type=float, default=0.65, help="원형도 최소값(0~1, 1이 완벽한 원)")
    p.add_argument("--var-threshold", type=float, default=25.0, help="배경차분 민감도(낮을수록 민감)")
    p.add_argument("--static-lock-frames", type=int, default=6, help="이 프레임 수만큼 안 움직이면 정지 물체로 판정")
    p.add_argument("--static-tolerance", type=int, default=8, help="이 px 이내 움직임은 '정지'로 간주")
    p.add_argument("--exclusion-margin", type=int, default=15, help="정지 물체 제외 구역 여유 반경(px)")
    args = p.parse_args()

    # 위치 인자가 있으면 그게 우선 (--video 는 기본값 취급)
    if args.video_pos is not None:
        args.video = args.video_pos
    return args


def main():
    args = parse_args()

    video_path = args.video
    if not os.path.isabs(video_path):
        video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), video_path)

    if not os.path.exists(video_path):
        print(f"[에러] 영상을 찾을 수 없음: {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[에러] 영상을 열 수 없음: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    config = BallTrackerConfig(
        min_radius_px=args.min_radius,
        max_radius_px=args.max_radius,
        min_circularity=args.min_circularity,
        var_threshold=args.var_threshold,
        static_lock_frames=args.static_lock_frames,
        static_lock_tolerance_px=args.static_tolerance,
        exclusion_margin_px=args.exclusion_margin,
    )
    tracker = BallTracker(config)

    writer = None
    if args.save:
        save_path = args.save
        if not os.path.isabs(save_path):
            save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_path)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
        print(f"[정보] 결과 저장 예정: {save_path}")

    frame_idx = 0
    detected_count = 0

    print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        result = tracker.detect(frame)
        if result is not None:
            detected_count += 1
            x, y, r = result
            cv2.putText(
                frame, f"ball ({x},{y}) r={r}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2,
            )

        tracker.draw(frame)

        cv2.putText(
            frame, f"frame {frame_idx} | detected {detected_count}", (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )

        if writer is not None:
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("track_ball_only", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    total = frame_idx if frame_idx else 1
    print(f"[결과] 총 프레임 {frame_idx} / 공 검출 {detected_count} ({detected_count / total * 100:.1f}%)")


if __name__ == "__main__":
    main()
