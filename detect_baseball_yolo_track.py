"""
detect_baseball_yolo_track.py
- Ultralytics YOLOv8 + ByteTrack(모델 내장 트래커)로 영상에서 공을 탐지/추적한다.
- 기존 detect_ball_yolo.py 와 달리, 직접 짠 게이트 로직 대신 ultralytics가 제공하는
  정식 model.track(tracker="bytetrack.yaml")를 사용한다. ByteTrack은 신뢰도가 낮은
  박스까지 2단계로 활용해서 연결하기 때문에, 공이 순간적으로 흐릿해지거나(모션 블러)
  신뢰도가 뚝 떨어지는 프레임에서도 트랙이 끊기지 않고 이어질 확률이 더 높다.

왜 만들었나 (첨부 문서 요약 반영):
  1. 야구공은 작고 빠른 물체라 입력 해상도를 키워야 한다 -> --imgsz 기본 1280
  2. COCO 'sports ball'(클래스 32) 자체가 축구공/농구공 등과 뭉뚱그려 학습된 클래스라
     완벽하지 않다 -> 검출이 계속 0이면 --conf-thres 를 더 낮추거나(0.03~0.05),
     야구공 전용 파인튜닝 모델(.pt)을 만들어 --model 로 넘기는 게 근본적인 해결책이다.
  3. 트래킹(ByteTrack)으로 프레임 간 연속성을 확보하고,
  4. 마지막으로 놓친 구간은 선형 보간(interpolation)으로 궤적을 매끄럽게 메운다.

설치:
    pip install ultralytics

사용법:
    python detect_baseball_yolo_track.py baseball9.mp4
    python detect_baseball_yolo_track.py baseball9.mp4 --conf-thres 0.03
    python detect_baseball_yolo_track.py baseball9.mp4 --imgsz 1536 --model yolov8s.pt
    python detect_baseball_yolo_track.py baseball9.mp4 --model my_baseball_finetuned.pt --class-id 0
    python detect_baseball_yolo_track.py baseball9.mp4 --save-video out9.mp4 --no-show
    python detect_baseball_yolo_track.py baseball9.mp4 --roi 400,200,1100,700

첫 실행 시 --model 로 지정한 가중치(예: yolov8n.pt)가 없으면 ultralytics가 자동 다운로드함(인터넷 필요).
"""

import argparse
import os
import sys

import cv2

from ultralytics import YOLO

COCO_SPORTS_BALL_CLASS_ID = 32  # COCO 데이터셋 기준 'sports ball' 클래스 번호 (파인튜닝 모델이면 보통 0)


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8 + ByteTrack 으로 영상에서 야구공 탐지/추적")
    p.add_argument("video_pos", nargs="?", default=None, help="입력 영상 파일 (위치 인자, 예: baseball9.mp4)")
    p.add_argument("--video", default="baseball9.mp4", help="입력 영상 파일 (기본: baseball9.mp4)")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO 가중치 파일 (기본: yolov8n.pt, 없으면 자동 다운로드)")
    p.add_argument("--save-video", default=None, help="결과 영상을 저장할 파일 경로 (예: out.mp4)")
    p.add_argument("--save-csv", default=None, help="검출 결과를 저장할 csv 경로 (기본: <영상이름>_yolo_track.csv)")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음")
    p.add_argument("--conf-thres", type=float, default=0.05, help="이 신뢰도 미만 검출은 버림 (공이 작아서 기본값 낮게 잡음)")
    p.add_argument("--imgsz", type=int, default=1280, help="추론 해상도 (높일수록 작은 물체 탐지에 유리, 느려짐)")
    p.add_argument("--class-id", type=int, default=COCO_SPORTS_BALL_CLASS_ID,
                    help="탐지할 클래스 ID (기본: 32=COCO sports ball. 야구공 전용 파인튜닝 모델이면 보통 0)")
    p.add_argument("--tracker", default="bytetrack.yaml", help="ultralytics 트래커 설정 (bytetrack.yaml 또는 botsort.yaml)")
    p.add_argument("--roi", default=None,
                    help="탐지 영역을 x1,y1,x2,y2 픽셀로 제한 (예: 400,200,1100,700). 지정 안 하면 전체 화면")
    p.add_argument("--max-gap", type=int, default=15,
                    help="이 프레임 수 이내로 끊긴 구간은 선형 보간으로 궤적을 메움 (기본 15프레임)")
    args = p.parse_args()
    if args.video_pos is not None:
        args.video = args.video_pos
    return args


def parse_roi(roi_str, width, height):
    if not roi_str:
        return None
    parts = [int(v.strip()) for v in roi_str.split(",")]
    if len(parts) != 4:
        print("[에러] --roi 는 x1,y1,x2,y2 형식이어야 합니다.")
        sys.exit(1)
    x1, y1, x2, y2 = parts
    x1 = max(0, min(x1, width))
    x2 = max(0, min(x2, width))
    y1 = max(0, min(y1, height))
    y2 = max(0, min(y2, height))
    return (x1, y1, x2, y2)


def interpolate_gaps(points_by_frame, max_gap):
    """
    points_by_frame: {frame_idx: (cx, cy)} 형태의 실제 검출값.
    검출이 비어있는 프레임들 중, 앞뒤 검출 사이 간격이 max_gap 이하면 선형 보간으로 채운다.
    반환: {frame_idx: (cx, cy, is_interpolated)}
    """
    if not points_by_frame:
        return {}

    known_frames = sorted(points_by_frame.keys())
    filled = {f: (points_by_frame[f][0], points_by_frame[f][1], False) for f in known_frames}

    for i in range(len(known_frames) - 1):
        f0, f1 = known_frames[i], known_frames[i + 1]
        gap = f1 - f0
        if gap <= 1 or gap > max_gap:
            continue
        x0, y0 = points_by_frame[f0]
        x1, y1 = points_by_frame[f1]
        for f in range(f0 + 1, f1):
            t = (f - f0) / gap
            ix = x0 + (x1 - x0) * t
            iy = y0 + (y1 - y0) * t
            filled[f] = (ix, iy, True)

    return filled


def main():
    args = parse_args()

    video_path = args.video
    if not os.path.isabs(video_path):
        video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), video_path)
    if not os.path.exists(video_path):
        print(f"[에러] 영상을 찾을 수 없음: {video_path}")
        sys.exit(1)

    print(f"[정보] 모델 로딩: {args.model} (없으면 자동 다운로드, 인터넷 필요)")
    model = YOLO(args.model)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[에러] 영상을 열 수 없음: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()  # ultralytics track()이 자체적으로 영상을 다시 연다

    roi = parse_roi(args.roi, width, height)

    save_video_path = args.save_video
    if save_video_path and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_video_path)

    csv_path = args.save_csv
    if csv_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_yolo_track.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
    print(f"[정보] 클래스 ID: {args.class_id} | 신뢰도 임계값: {args.conf_thres} | imgsz: {args.imgsz} | tracker: {args.tracker}")
    print(f"[정보] roi: {roi} | max-gap(보간): {args.max_gap} 프레임")
    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    # ultralytics track()에 스트림 모드로 영상 전체를 넘기고, 프레임 단위로 순회한다.
    results_gen = model.track(
        source=video_path,
        conf=args.conf_thres,
        imgsz=args.imgsz,
        classes=[args.class_id],
        tracker=args.tracker,
        persist=True,
        stream=True,
        verbose=False,
    )

    raw_points = {}   # frame_idx -> (cx, cy)  (가장 신뢰도 높은 후보 1개만 채택)
    raw_rows = []      # 원본 검출 로그
    frames_cache = []  # 화면 표시/저장용으로 프레임을 잠깐 들고 있어야 함 (메모리 부담되면 --no-show --no-save 권장)

    frame_idx = 0
    for r in results_gen:
        frame = r.orig_img
        candidates = []
        if r.boxes is not None:
            for box in r.boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                if roi is not None:
                    rx1, ry1, rx2, ry2 = roi
                    cx_chk, cy_chk = (x1 + x2) // 2, (y1 + y2) // 2
                    if not (rx1 <= cx_chk <= rx2 and ry1 <= cy_chk <= ry2):
                        continue
                track_id = int(box.id[0]) if box.id is not None else -1
                candidates.append((x1, y1, x2, y2, conf, track_id))

        if candidates:
            x1, y1, x2, y2, conf, track_id = max(candidates, key=lambda c: c[4])
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            raw_points[frame_idx] = (cx, cy)
            raw_rows.append((frame_idx, x1, y1, x2, y2, round(conf, 4), track_id))

        frames_cache.append(frame)
        frame_idx += 1

    total_frames = frame_idx
    detected_count = len(raw_points)
    print(f"[정보] YOLO 추적 1차 완료: {total_frames} 프레임 중 {detected_count} 프레임에서 검출")

    filled_points = interpolate_gaps(raw_points, args.max_gap)

    # ---- 2차 패스: 렌더링 + 저장 ----
    writer = None
    if save_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
        print(f"[정보] 결과 저장 예정: {save_video_path}")

    out_rows = [("frame", "x", "y", "interpolated")]

    for idx, frame in enumerate(frames_cache):
        point = filled_points.get(idx)
        if point is not None:
            cx, cy, is_interp = point
            cx, cy = int(cx), int(cy)

            color = (0, 200, 255) if not is_interp else (255, 200, 0)  # 실제 검출=주황, 보간=하늘색
            cv2.circle(frame, (cx, cy), 16, color, 4)
            label = "ball" if not is_interp else "ball (interp)"
            cv2.putText(frame, label, (cx + 18, cy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

            out_rows.append((idx, cx, cy, is_interp))

        cv2.putText(
            frame, f"frame {idx} | raw detected {detected_count}/{total_frames}", (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )
        if roi is not None:
            cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 0, 0), 1)

        if writer is not None:
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("detect_baseball_yolo_track", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    with open(csv_path, "w", encoding="utf-8") as f:
        for row in out_rows:
            f.write(",".join(str(v) for v in row) + "\n")

    total = total_frames if total_frames else 1
    print(f"[결과] 총 프레임 {total_frames} / 실검출 {detected_count} ({detected_count / total * 100:.1f}%) "
          f"/ 보간 포함 {len(filled_points)} ({len(filled_points) / total * 100:.1f}%)")
    print(f"[정보] CSV 저장: {csv_path}")

    if detected_count == 0:
        print(
            "\n[안내] 검출이 하나도 없습니다. 다음을 시도해보세요:\n"
            "  1) --conf-thres 를 더 낮춰보세요 (예: --conf-thres 0.02)\n"
            "  2) --imgsz 를 더 키워보세요 (예: --imgsz 1536 또는 1920)\n"
            "  3) --model yolov8s.pt 처럼 더 큰 사전학습 모델을 써보세요\n"
            "  4) COCO 'sports ball' 클래스는 야구공 전용이 아니라서 한계가 있습니다.\n"
            "     가장 확실한 해결책은 야구공만 라벨링한 데이터로 파인튜닝한 모델을 만들어\n"
            "     --model my_baseball.pt --class-id 0 처럼 쓰는 것입니다.\n"
        )


if __name__ == "__main__":
    main()
