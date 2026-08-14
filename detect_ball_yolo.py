"""
detect_ball_yolo.py
- Ultralytics YOLO(COCO 사전학습, 'sports ball' 클래스=32)로 로컬에서 공 탐지.
- Roboflow처럼 매 프레임 네트워크 호출 안 하고 내 컴퓨터에서 바로 추론 -> 더 빠름.

[개선 이력 - 트래킹이 안 되던 문제 수정]
기존 버전은 매 프레임 "신뢰도가 가장 높은 sports ball 박스" 하나만 뽑았다.
이게 실전에서 안 좋은 이유: 관중 머리, 헬멧, 글러브, 심판 얼굴 등도 종종
'sports ball'로 오탐되는데, 그게 하필 실제 공보다 신뢰도가 높으면 박스가
그쪽으로 튀어버리고, 진짜 공(작고 흐릿함 = 낮은 신뢰도)은 무시된다.
그 결과 "트래킹 자체를 못 한다"는 증상이 나타난다.

이번 버전은 다음을 추가한다:
1. 궤적 기반 후보 선택(트래킹 게이트)
   - 공을 2프레임 이상 연속으로 잡은 뒤에는, 직전 두 위치로 다음 위치를
     선형 예측(등속도 가정)하고, 그 예측 지점에서 --gate-radius px 이내에
     있는 후보 중 신뢰도가 제일 높은 것을 고른다.
   - 예측 지점 근처에 후보가 하나도 없으면(공을 놓친 것) 게이트를 풀고
     화면 전체에서 신뢰도 1등을 다시 찾는다(재획득).
2. 박스 종횡비 필터
   - 공은 거의 정사각형 박스여야 한다(--max-aspect-ratio, 기본 1.6).
     너무 길쭉한 박스(팔, 배트, 글러브 윤곽 등)는 애초에 후보에서 제외.
3. 놓친 프레임 카운터 + 재획득
   - --max-lost-frames 이상 연속으로 못 찾으면 트랙을 리셋하고, 다음
     탐지부터는 다시 전체 화면에서 최고 신뢰도로 새 트랙을 시작한다.
4. --roi 옵션으로 투수~홈플레이트 사이 등 특정 영역만 탐지 대상으로 제한 가능
   (관중석/코치박스에서 나오는 오탐을 원천 차단하고 싶을 때 사용)
5. 디버그 오버레이: 이번 프레임 후보 개수, 게이트 상태(추적중/재획득중)를
   화면에 표시해서 왜 이렇게 잡히는지 눈으로 바로 확인 가능.

주의: 야구공 전용으로 학습된 모델이 아니라서(축구공/농구공 등 포함 범용
클래스), 위 개선을 해도 작고 빠른 공을 100% 잡지는 못한다. 그래도 최소한
"엉뚱한 물체로 튀는" 문제는 크게 줄어든다. 정확도를 더 올리고 싶으면
① --model yolov8s.pt 이상으로 키우거나 ② 야구공만 라벨링한 소규모
데이터셋으로 파인튜닝하는 게 정공법이다(파인튜닝 스크립트는 요청하면
별도로 만들어줄 수 있음).

설치:
    pip install ultralytics

사용법:
    python detect_ball_yolo.py baseball9.mp4
    python detect_ball_yolo.py baseball9.mp4 --save-video out9.mp4
    python detect_ball_yolo.py baseball9.mp4 --conf-thres 0.08 --imgsz 1280
    python detect_ball_yolo.py baseball9.mp4 --model yolov8s.pt   # 더 크고 정확한 모델(느림)
    python detect_ball_yolo.py baseball9.mp4 --roi 400,200,1100,700  # x1,y1,x2,y2 픽셀 영역만 탐지
    python detect_ball_yolo.py baseball9.mp4 --gate-radius 120 --max-lost-frames 8
    python detect_ball_yolo.py baseball9.mp4 --no-show

첫 실행 시 --model 로 지정한 가중치(예: yolov8n.pt)가 없으면 ultralytics가 자동 다운로드함(인터넷 필요).
"""

import argparse
import math
import os
import sys

import cv2

from ultralytics import YOLO

COCO_SPORTS_BALL_CLASS_ID = 32  # COCO 데이터셋 기준 'sports ball' 클래스 번호


def parse_args():
    p = argparse.ArgumentParser(description="YOLO(COCO)로 영상에서 공 탐지 (궤적 기반 트래킹)")
    p.add_argument("video_pos", nargs="?", default=None, help="입력 영상 파일 (위치 인자, 예: baseball9.mp4)")
    p.add_argument("--video", default="baseball9.mp4", help="입력 영상 파일 (기본: baseball9.mp4)")
    p.add_argument("--model", default="yolov8n.pt", help="YOLO 가중치 파일 (기본: yolov8n.pt, 없으면 자동 다운로드)")
    p.add_argument("--save-video", default=None, help="결과 영상을 저장할 파일 경로 (예: out.mp4)")
    p.add_argument("--save-csv", default=None, help="검출 결과를 저장할 csv 경로 (기본: <영상이름>_yolo.csv)")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음")
    p.add_argument("--conf-thres", type=float, default=0.08, help="이 신뢰도 미만 검출은 버림 (공이 작아서 기본값 낮게 잡음)")
    p.add_argument("--imgsz", type=int, default=1280, help="추론 해상도 (높일수록 작은 물체 탐지에 유리, 느려짐)")
    p.add_argument("--class-id", type=int, default=COCO_SPORTS_BALL_CLASS_ID, help="탐지할 COCO 클래스 ID (기본: 32=sports ball)")
    p.add_argument("--max-aspect-ratio", type=float, default=1.6,
                    help="박스 가로/세로 비율이 이보다 크면(너무 길쭉하면) 공 후보에서 제외")
    p.add_argument("--gate-radius", type=int, default=100,
                    help="트래킹 중일 때, 예측 위치에서 이 반경(px) 이내 후보만 인정 (재획득 전까지)")
    p.add_argument("--max-lost-frames", type=int, default=10,
                    help="이 프레임 수 이상 연속으로 못 찾으면 트랙을 리셋하고 전체 화면에서 재획득 시도")
    p.add_argument("--roi", default=None,
                    help="탐지 영역을 x1,y1,x2,y2 픽셀로 제한 (예: 400,200,1100,700). 지정 안 하면 전체 화면")
    p.add_argument("--debug", action="store_true", help="후보 개수/트랙 상태를 화면에 표시")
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


class BallTrack:
    """궤적 기반 트래킹 상태. 최근 두 위치로 다음 위치를 선형 예측한다."""

    def __init__(self, gate_radius, max_lost_frames):
        self.gate_radius = gate_radius
        self.max_lost_frames = max_lost_frames
        self.positions = []  # 최근 위치들 (센터 x, y)
        self.lost_streak = 0

    @property
    def is_tracking(self):
        return len(self.positions) >= 1 and self.lost_streak == 0

    def predict_next(self):
        """직전 두 위치로 등속도 예측. 위치가 1개 이하면 예측 불가(None)."""
        if len(self.positions) < 2:
            return None
        (x0, y0), (x1, y1) = self.positions[-2], self.positions[-1]
        return (x1 + (x1 - x0), y1 + (y1 - y0))

    def pick_candidate(self, candidates):
        """
        candidates: [(cx, cy, x1, y1, x2, y2, conf), ...]
        반환: 선택된 후보 하나 또는 None. 선택 방식도 함께 반환("gated" / "reacquire" / "none").
        """
        if not candidates:
            self.lost_streak += 1
            if self.lost_streak > self.max_lost_frames:
                self.positions = []  # 트랙 리셋 -> 다음엔 완전 재획득 모드
            return None, "none"

        predicted = self.predict_next()

        if predicted is not None and self.lost_streak <= self.max_lost_frames and self.positions:
            # 예측 지점 주변(gate) 안에 있는 후보 중 신뢰도 1등
            gated = [
                c for c in candidates
                if math.hypot(c[0] - predicted[0], c[1] - predicted[1]) <= self.gate_radius
            ]
            if gated:
                best = max(gated, key=lambda c: c[6])
                self._commit(best)
                return best, "gated"
            # 게이트 안에 없으면 놓친 것으로 처리 (아직 리셋은 안 함, max_lost_frames 안이면 유지)
            self.lost_streak += 1
            if self.lost_streak > self.max_lost_frames:
                self.positions = []
            return None, "none"

        # 트랙이 없거나(첫 프레임) 이미 리셋된 상태 -> 전체 화면에서 신뢰도 1등으로 재획득
        best = max(candidates, key=lambda c: c[6])
        self._commit(best)
        return best, "reacquire"

    def _commit(self, candidate):
        cx, cy = candidate[0], candidate[1]
        self.positions.append((cx, cy))
        if len(self.positions) > 5:
            self.positions.pop(0)
        self.lost_streak = 0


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

    roi = parse_roi(args.roi, width, height)

    save_video_path = args.save_video
    if save_video_path and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_video_path)

    csv_path = args.save_csv
    if csv_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_yolo.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    writer = None
    if save_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
        print(f"[정보] 결과 저장 예정: {save_video_path}")

    print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
    print(f"[정보] 클래스 ID: {args.class_id} | 신뢰도 임계값: {args.conf_thres} | imgsz: {args.imgsz}")
    print(f"[정보] gate-radius: {args.gate_radius}px | max-lost-frames: {args.max_lost_frames} | roi: {roi}")
    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    trail = []
    max_trail_len = 20

    track = BallTrack(gate_radius=args.gate_radius, max_lost_frames=args.max_lost_frames)

    frame_idx = 0
    detected_count = 0
    rows = [("frame", "x1", "y1", "x2", "y2", "confidence", "mode")]

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        infer_frame = frame
        offset_x, offset_y = 0, 0
        if roi is not None:
            x1r, y1r, x2r, y2r = roi
            infer_frame = frame[y1r:y2r, x1r:x2r]
            offset_x, offset_y = x1r, y1r

        results = model(infer_frame, conf=args.conf_thres, imgsz=args.imgsz, classes=[args.class_id], verbose=False)

        candidates = []  # (cx, cy, x1, y1, x2, y2, conf)
        for r in results:
            for box in r.boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1, y1, x2, y2 = x1 + offset_x, y1 + offset_y, x2 + offset_x, y2 + offset_y
                bw, bh = x2 - x1, y2 - y1
                if bw <= 0 or bh <= 0:
                    continue
                aspect = max(bw, bh) / max(1, min(bw, bh))
                if aspect > args.max_aspect_ratio:
                    continue  # 너무 길쭉함 -> 공이 아닐 가능성 높음
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                candidates.append((cx, cy, x1, y1, x2, y2, conf))

        chosen, mode = track.pick_candidate(candidates)

        if chosen is not None:
            detected_count += 1
            cx, cy, x1, y1, x2, y2, conf = chosen
            trail.append((cx, cy))
            if len(trail) > max_trail_len:
                trail.pop(0)

            color = (0, 165, 255) if mode == "gated" else (0, 255, 255)  # 재획득 시 색 다르게
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                frame, f"ball {conf:.2f} [{mode}]", (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
            )
            rows.append((frame_idx, x1, y1, x2, y2, round(conf, 4), mode))

        if args.debug:
            cv2.putText(
                frame, f"candidates: {len(candidates)} | lost_streak: {track.lost_streak}",
                (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1,
            )
            if roi is not None:
                cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 0, 0), 1)

        for i in range(1, len(trail)):
            cv2.line(frame, trail[i - 1], trail[i], (0, 165, 255), 2)

        cv2.putText(
            frame, f"frame {frame_idx} | detected {detected_count}", (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )

        if writer is not None:
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("detect_ball_yolo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
    if not args.no_show:
        cv2.destroyAllWindows()

    with open(csv_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(",".join(str(v) for v in row) + "\n")

    total = frame_idx if frame_idx else 1
    print(f"[결과] 총 프레임 {frame_idx} / 공 검출 {detected_count} ({detected_count / total * 100:.1f}%)")
    print(f"[정보] CSV 저장: {csv_path}")


if __name__ == "__main__":
    main()
