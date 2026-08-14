"""
detect_baseball_roboflow.py
- Roboflow 호스팅 API(inference_sdk)를 이용해 영상에서 야구공을 탐지한다.
- 모델: baseball-detection-2/1 (Roboflow Universe)
- 프레임마다 HTTP 요청을 보내는 구조라 로컬 처리보다 느림 -> --frame-skip 으로 매 N프레임만 호출 가능.

설치:
    pip install inference-sdk

사용법:
    python detect_baseball_roboflow.py baseball9.mp4
    python detect_baseball_roboflow.py --video baseball9.mp4
    python detect_baseball_roboflow.py baseball9.mp4 --save-video out9.mp4
    python detect_baseball_roboflow.py baseball9.mp4 --frame-skip 2 --conf-thres 0.3
    python detect_baseball_roboflow.py baseball9.mp4 --no-show

API 키는 --api-key 로 넘기거나 환경변수 ROBOFLOW_API_KEY 로 설정 가능 (기본값은 사용자가 준 키로 내장).
"""

import argparse
import os
import sys

import cv2

from inference_sdk import InferenceHTTPClient

DEFAULT_API_KEY = "Z7iSA6eLAZThx32eryus"
DEFAULT_MODEL_ID = "baseball-detection-2/1"


def parse_args():
    p = argparse.ArgumentParser(description="Roboflow API로 영상에서 야구공 탐지")
    p.add_argument("video_pos", nargs="?", default=None, help="입력 영상 파일 (위치 인자, 예: baseball9.mp4)")
    p.add_argument("--video", default="baseball9.mp4", help="입력 영상 파일 (기본: baseball9.mp4)")
    p.add_argument("--save-video", default=None, help="결과 영상을 저장할 파일 경로 (예: out.mp4)")
    p.add_argument("--save-csv", default=None, help="검출 결과를 저장할 csv 경로 (기본: <영상이름>_baseball_roboflow.csv)")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음")
    p.add_argument("--api-key", default=os.environ.get("ROBOFLOW_API_KEY", DEFAULT_API_KEY), help="Roboflow API 키")
    p.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Roboflow 모델 ID (기본: baseball-detection-2/1)")
    p.add_argument("--conf-thres", type=float, default=0.25, help="이 신뢰도 미만 검출은 버림")
    p.add_argument("--frame-skip", type=int, default=1, help="매 N프레임마다 1번만 API 호출 (기본 1 = 매 프레임)")
    args = p.parse_args()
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

    if not args.api_key:
        print("[에러] Roboflow API 키가 없습니다. --api-key 로 넘기거나 ROBOFLOW_API_KEY 환경변수를 설정하세요.")
        sys.exit(1)

    client = InferenceHTTPClient(api_url="https://serverless.roboflow.com", api_key=args.api_key)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[에러] 영상을 열 수 없음: {video_path}")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    save_video_path = args.save_video
    if save_video_path and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_video_path)

    csv_path = args.save_csv
    if csv_path is None:
        base = os.path.splitext(os.path.basename(video_path))[0]
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_baseball_roboflow.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    writer = None
    if save_video_path:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
        print(f"[정보] 결과 저장 예정: {save_video_path}")

    print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
    print(f"[정보] 모델: {args.model_id} | 신뢰도 임계값: {args.conf_thres} | frame-skip: {args.frame_skip}")
    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    trail = []
    max_trail_len = 20

    frame_idx = 0
    detected_count = 0
    rows = [("frame", "x", "y", "width", "height", "confidence", "class")]
    last_box = None  # 프레임 스킵 구간에서도 마지막 박스를 화면에 유지하기 위함

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        do_infer = (frame_idx % max(1, args.frame_skip) == 0)

        if do_infer:
            try:
                result = client.infer(frame, model_id=args.model_id)
            except Exception as e:
                print(f"[경고] frame {frame_idx} 추론 실패: {e}")
                result = None

            best = None
            if result and "predictions" in result:
                for pred in result["predictions"]:
                    if pred.get("confidence", 0) < args.conf_thres:
                        continue
                    if best is None or pred["confidence"] > best["confidence"]:
                        best = pred

            if best is not None:
                detected_count += 1
                cx, cy = int(best["x"]), int(best["y"])
                bw, bh = int(best["width"]), int(best["height"])
                conf = best["confidence"]
                cls_name = best.get("class", "baseball")
                last_box = (cx, cy, bw, bh, conf, cls_name)

                trail.append((cx, cy))
                if len(trail) > max_trail_len:
                    trail.pop(0)

                rows.append((frame_idx, cx, cy, bw, bh, round(conf, 4), cls_name))
            else:
                last_box = None

        # 화면 표시 (스킵된 프레임엔 마지막 박스를 계속 보여줌)
        if last_box is not None:
            cx, cy, bw, bh, conf, cls_name = last_box
            x1, y1 = cx - bw // 2, cy - bh // 2
            x2, y2 = cx + bw // 2, cy + bh // 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(
                frame, f"{cls_name} {conf:.2f}", (x1, max(y1 - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2,
            )

        for i in range(1, len(trail)):
            cv2.line(frame, trail[i - 1], trail[i], (0, 165, 255), 2)

        cv2.putText(
            frame, f"frame {frame_idx} | detected {detected_count}", (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
        )

        if writer is not None:
            writer.write(frame)

        if not args.no_show:
            cv2.imshow("detect_baseball_roboflow", frame)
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
    print(f"[결과] 총 프레임 {frame_idx} / 야구공 검출 {detected_count} ({detected_count / total * 100:.1f}%)")
    print(f"[정보] CSV 저장: {csv_path}")


if __name__ == "__main__":
    main()
