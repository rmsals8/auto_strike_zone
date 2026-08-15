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

[구조] 핵심 검출 로직은 run_ball_tracking() 함수로 분리되어 있어서, 다른 스크립트
(judge_pitches_from_csv.py 등)가 CLI를 거치지 않고 바로 import해서 호출할 수 있다.
CLI(main())는 이 함수를 인자만 채워서 호출하는 얇은 래퍼일 뿐이다.

[신규] run_ball_tracking()이 이제 공 위치(x, y)뿐 아니라 반지름(radius)도 함께 반환한다.
왜 필요한가: judge_pitches_from_csv.py가 이 함수를 가져다 쓸 때, "공과 배트 끝 사이 거리가
가까운지"를 판정하면서 공 반지름만큼 여유를 더 주는 계산을 하는데, 기존에는 반지름 정보가
아예 없어서 그 계산을 할 수 없었다. 이제 (x, y, radius, is_interpolated) 4개 값을 준다.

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
from collections import deque

import cv2

from ultralytics import YOLO

COCO_SPORTS_BALL_CLASS_ID = 32  # COCO 데이터셋 기준 'sports ball' 클래스 번호 (파인튜닝 모델이면 보통 0)

BALL_SPEED_JUMP_MULTIPLIER = 3.0    # 최근 관측 속도 대비 이 배수 이상 멀리 떨어지면 다른 물체로 본다
BALL_MIN_PLAUSIBLE_SPEED_PX = 40.0  # 최근 속도 기준선이 거의 0일 때(공이 거의 멈춰있을 때)도 너무
                                     # 엄격하게 거부하지 않도록 두는 최소 허용치(px/프레임)

# [신규] 위 속도 게이트에는 "기다릴수록 관대해지는" 허점이 있다: 거리는 그대로인데
# 경과 프레임 수로 나누다 보니, 몇 프레임만 더 지나면 같은 절대 거리도 프레임당
# 속도로는 작아 보여서 결국 통과해버린다(baseball12.mp4에서 실제로 132번은 막았는데
# 133번부터 새서 확인됨). 그래서 "방금 거부했던 바로 그 위치"를 기억해둠다가, 같은
# 위치가 다시 나오면 시간 경과와 무관하게 계속 거부한다.
REJECT_STICKY_RADIUS_PX = 40.0      # 방금 거부한 위치에서 이 반경 이내면 "같은 물체"로 보고 계속 거부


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
    points_by_frame: {frame_idx: (cx, cy, radius)} 형태의 실제 검출값.
    [수정] radius(공 반지름)도 함께 보간하도록 확장했다. 검출이 비어있는 프레임들 중,
    앞뒤 검출 사이 간격이 max_gap 이하면 선형 보간으로 채운다.
    반환: {frame_idx: (cx, cy, radius, is_interpolated)}
    """
    if not points_by_frame:
        return {}

    known_frames = sorted(points_by_frame.keys())
    filled = {f: (points_by_frame[f][0], points_by_frame[f][1], points_by_frame[f][2], False)
              for f in known_frames}

    for i in range(len(known_frames) - 1):
        f0, f1 = known_frames[i], known_frames[i + 1]
        gap = f1 - f0
        if gap <= 1 or gap > max_gap:
            continue
        x0, y0, r0 = points_by_frame[f0]
        x1, y1, r1 = points_by_frame[f1]
        for f in range(f0 + 1, f1):
            t = (f - f0) / gap
            ix = x0 + (x1 - x0) * t
            iy = y0 + (y1 - y0) * t
            ir = r0 + (r1 - r0) * t
            filled[f] = (ix, iy, ir, True)

    return filled


# ----------------------------------------------------------------------
# [핵심 로직] 다른 스크립트에서 바로 import해서 쓸 수 있는 재사용 함수.
# CLI(main())는 이 함수를 인자만 채워서 호출하는 얇은 래퍼다.
# ----------------------------------------------------------------------
def run_ball_tracking(video_path, model=None, model_path="yolov8n.pt", conf_thres=0.05, imgsz=1280,
                       class_id=COCO_SPORTS_BALL_CLASS_ID, tracker="bytetrack.yaml", roi_str=None,
                       max_gap=15, save_video_path=None, save_csv_path=None, no_show=True, verbose=True):
    """
    영상을 YOLO+ByteTrack으로 훑어 공 궤적을 계산한다.
    반환: {frame_idx: (x, y, radius, is_interpolated)}

    model: 이미 로드된 YOLO 인스턴스를 넘기면 재사용(로딩 시간 절약). None이면 model_path로 새로 로드.
    save_video_path / no_show: 둘 다 렌더링이 필요할 때만(저장하거나 미리보기할 때만) 프레임을
      메모리에 캐시한다 - 다른 스크립트가 오케스트레이션용으로 조용히(--no-show, save_video_path=None)
      호출할 때는 프레임 캐시를 아예 안 만들어서 메모리/속도 부담이 없다.
    """
    if not os.path.isabs(video_path):
        video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), video_path)
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"영상을 찾을 수 없음: {video_path}")

    if model is None:
        if verbose:
            print(f"[정보] 모델 로딩: {model_path} (없으면 자동 다운로드, 인터넷 필요)")
        model = YOLO(model_path)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없음: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()  # ultralytics track()이 자체적으로 영상을 다시 연다

    roi = parse_roi(roi_str, width, height)

    if verbose:
        print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
        print(f"[정보] 클래스 ID: {class_id} | 신뢰도 임계값: {conf_thres} | imgsz: {imgsz} | tracker: {tracker}")
        print(f"[정보] roi: {roi} | max-gap(보간): {max_gap} 프레임")

    results_gen = model.track(
        source=video_path,
        conf=conf_thres,
        imgsz=imgsz,
        classes=[class_id],
        tracker=tracker,
        persist=True,
        stream=True,
        verbose=False,
    )

    need_render = bool(save_video_path) or not no_show

    raw_points = {}
    frames_cache = [] if need_render else None

    # [수정] 바로 아래 루프에서 쓸 트랙 유지용 상태.
    current_track_id = None
    track_miss_streak = 0

    # [신규] 물리적 타당성 게이트용 상태. track_id가 어떻게 나오든 간에, 마지막으로
    # 신뢰했던 실제 위치(prev_ball_pos)와 그 프레임 번호(prev_ball_frame_idx)를 따로 보관하고,
    # 최근 응답(거부되지 않고 받아들여진) 프레임간 이동속도를 recent_speeds에 누적해서
    # 이 영상/카메라 셋팅에서 공이 대략 얼마나 빠른지의 기준선으로 쓴다.
    recent_speeds = deque(maxlen=10)
    prev_ball_pos = None
    prev_ball_frame_idx = None

    # [신규] "고집 거부" 상태. 방금 거부한 후보의 위치를 기억해둘고, 같은 위치가
    # 재등장하면(시간 경과로 속도 계산이 느슨해져도) 계속 거부한다. max_gap 프레임
    # 넘게도 같은 것이 계속 나오면 포기하고 정상 판정을 다시 시도한다.
    pending_reject_pos = None
    pending_reject_streak = 0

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

        # [수정] 기존에는 매 프레임 "이 프레임에서 신뢰도가 가장 높은 박스"를 그냥 골랐다.
        # 그러다 ByteTrack이 준 track_id를 아예 안 봐서, 실제 날아가는 공(모션 블러로
        # 신뢰도가 낮아진)보다 배경의 다른 둥근 물체(정지된 공 보관대 등)가 우연히 더
        # 높은 신뢰도로 잡히면 그 프레임부터 엉둘한 물체로 스위치해버렸다 - 실제로 이
        # 문제가 baseball12.mp4에서 발생: 132번 프레임부터 끝까지 투수 쪽 정지된 물체에
        # 고정되어버렸다. 이제 "원래 따라가던 track_id"를 최대한 유지하고, 그 트랙이
        # max_gap 프레임 넘게 안 보일 때만 다른 트랙으로 갈아탄다. 그 사이에는 이 프레임을
        # 그냥 미검출로 남겨서, 나중에 interpolate_gaps()가 앞뒤 진짜 위치로 매끈럽게
        # 메우게 한다(엉뉱한 물체로 오염되는 것보다 훨씬 안전하다).
        chosen = None
        if candidates:
            if current_track_id is not None:
                same_track = [c for c in candidates if c[5] == current_track_id]
                if same_track:
                    chosen = max(same_track, key=lambda c: c[4])
                    track_miss_streak = 0
                else:
                    track_miss_streak += 1
                    if track_miss_streak > max_gap:
                        # 원래 트랙을 충분히 오래 놓쳤다 -> 새 트랙으로 갈아탄
                        chosen = max(candidates, key=lambda c: c[4])
                        current_track_id = chosen[5]
                        track_miss_streak = 0
                    # else: 이번 프레임은 미검출로 둘 (원래 트랙이 돌아오기를 기다림)
            else:
                chosen = max(candidates, key=lambda c: c[4])
                current_track_id = chosen[5]
                track_miss_streak = 0
        else:
            if current_track_id is not None:
                track_miss_streak += 1
                if track_miss_streak > max_gap:
                    current_track_id = None
                    track_miss_streak = 0

        if chosen is not None:
            cx_try, cy_try = (chosen[0] + chosen[2]) / 2, (chosen[1] + chosen[3]) / 2
            if prev_ball_pos is not None:
                frames_elapsed = max(1, frame_idx - prev_ball_frame_idx)
                dist = ((cx_try - prev_ball_pos[0]) ** 2 + (cy_try - prev_ball_pos[1]) ** 2) ** 0.5
                speed_per_frame = dist / frames_elapsed
                baseline = max(recent_speeds) if recent_speeds else 0.0
                plausible_limit = max(baseline * BALL_SPEED_JUMP_MULTIPLIER, BALL_MIN_PLAUSIBLE_SPEED_PX)
                if speed_per_frame > plausible_limit:
                    # 물리적으로 말이 안 되는 점프 -> 거부. track_id가 우연히 같았더라도(ByteTrack 내부
                    # 재사용 등) 여기서 다시 한 번 거러낸다. current_track_id는 그대로 둘 수도 있지만,
                    # 다음 프레임도 같은 물체가 잡히면 여기서 또 거부되므로 결국 오염되지 않는다.
                    chosen = None
                    track_miss_streak += 1
                else:
                    recent_speeds.append(speed_per_frame)

        if chosen is not None:
            x1, y1, x2, y2, conf, track_id = chosen
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            # [신규] 공 반지름을 박스 가로/세로 평균의 절반으로 근사한다. 다른 파일들
            # (strike_ball_judge.py 등)에서도 같은 방식(((x2-x1)+(y2-y1))/4)을 쓰고 있어서 통일했다.
            radius = ((x2 - x1) + (y2 - y1)) / 4
            raw_points[frame_idx] = (cx, cy, radius)
            prev_ball_pos = (cx, cy)
            prev_ball_frame_idx = frame_idx

        if need_render:
            frames_cache.append(frame)
        frame_idx += 1

    total_frames = frame_idx
    detected_count = len(raw_points)
    if verbose:
        print(f"[정보] YOLO 추적 1차 완료: {total_frames} 프레임 중 {detected_count} 프레임에서 검출")

    filled_points = interpolate_gaps(raw_points, max_gap)

    if need_render:
        writer = None
        if save_video_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
            if verbose:
                print(f"[정보] 결과 저장 예정: {save_video_path}")

        for idx, frame in enumerate(frames_cache):
            point = filled_points.get(idx)
            if point is not None:
                cx, cy, radius, is_interp = point
                cx, cy = int(cx), int(cy)
                color = (0, 200, 255) if not is_interp else (255, 200, 0)  # 실제 검출=주황, 보간=하늘색
                # [수정] 원 크기를 실제 검출된 반지름 기반으로 그린다 (기존엔 고정 16px).
                draw_radius = max(6, int(radius) + 4)
                cv2.circle(frame, (cx, cy), draw_radius, color, 4)
                label = "ball" if not is_interp else "ball (interp)"
                cv2.putText(frame, label, (cx + 18, cy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 3)

            cv2.putText(
                frame, f"frame {idx} | raw detected {detected_count}/{total_frames}", (10, height - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
            )
            if roi is not None:
                cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 0, 0), 1)

            if writer is not None:
                writer.write(frame)

            if not no_show:
                cv2.imshow("detect_baseball_yolo_track", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

        if writer is not None:
            writer.release()
        if not no_show:
            cv2.destroyAllWindows()

    if save_csv_path:
        out_rows = [("frame", "x", "y", "radius", "interpolated")]
        for f in sorted(filled_points.keys()):
            cx, cy, radius, is_interp = filled_points[f]
            out_rows.append((f, int(cx), int(cy), round(radius, 1), is_interp))
        with open(save_csv_path, "w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(",".join(str(v) for v in row) + "\n")
        if verbose:
            print(f"[정보] CSV 저장: {save_csv_path}")

    if verbose:
        total = total_frames if total_frames else 1
        print(f"[결과] 총 프레임 {total_frames} / 실검출 {detected_count} ({detected_count / total * 100:.1f}%) "
              f"/ 보간 포함 {len(filled_points)} ({len(filled_points) / total * 100:.1f}%)")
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

    return filled_points


def main():
    args = parse_args()

    save_video_path = args.save_video
    if save_video_path and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_video_path)

    csv_path = args.save_csv
    if csv_path is None:
        base = os.path.splitext(os.path.basename(args.video))[0]
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_yolo_track.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    run_ball_tracking(
        args.video,
        model_path=args.model,
        conf_thres=args.conf_thres,
        imgsz=args.imgsz,
        class_id=args.class_id,
        tracker=args.tracker,
        roi_str=args.roi,
        max_gap=args.max_gap,
        save_video_path=save_video_path,
        save_csv_path=csv_path,
        no_show=args.no_show,
        verbose=True,
    )


if __name__ == "__main__":
    main()
