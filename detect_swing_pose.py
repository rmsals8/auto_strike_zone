"""
detect_swing_pose.py
- Ultralytics YOLOv8-Pose 모델로 타자(사람)의 관절 키포인트를 뽑고,
  손목(wrist) 좌표의 프레임 간 이동 속도를 계산해서 스윙 여부를 판정한다.

원리:
  1. 매 프레임 pose 모델로 사람 키포인트를 추출한다 (추가 학습 불필요, 사전학습 모델 그대로 사용).
  2. 화면에서 가장 크게(또는 --roi 안에) 잡힌 사람 1명을 타자로 간주한다.
  3. 왼쪽/오른쪽 손목 중 위치를 채택한다 (히스테리시스로 프레임마다 뒤바뀌는 것 방지).
  4. 손목의 프레임 간 이동 거리(px)를 "사람 박스 높이 대비 비율"로 환산해서 속도로 쓰고,
     최근 N프레임 이동평균으로 노이즈를 줄인다.
  5. 이 속도(비율)가 임계값 이상으로 --min-swing-frames 이상 연속되면 "스윙 구간"으로
     판정한다. 스윙 판정 후에는 --cooldown-frames 동안 재판정을 쉬어서 같은 스윙을 여러
     번 카운트하지 않게 한다.

[중요] 임계값을 "고정 숫자"가 아니라 "그 영상 자체에서 자동 계산"한다:
  처음엔 --speed-thres 를 절대 픽셀 -> 박스 높이 대비 비율로 바꾸면 카메라 거리가 달라도
  통할 거라 생각했는데, 실제로 여러 영상(baseball7~11)을 돌려보니 그것만으로는 부족했다.
  아이의 스윙 크기, 카메라 프레임레이트, 촬영 거리/각도가 영상마다 달라서 "진짜 스윙"의
  속도 비율 자체가 영상마다 천차만별이었다 (baseball10.mp4는 최대 0.044, baseball11.mp4는
  0.015 정도밖에 안 나오는 장면도 있었다). 그래서 baseball10.mp4에 맞춰 0.03으로 고정하면
  baseball11.mp4에서는 하나도 못 잡는 식으로 계속 오버핏 문제가 반복됐다.

  근본적으로 고치기 위해 2-pass 구조로 바꿨다:
    - 1차 패스: YOLO로 영상 전체를 한 번 훑으면서 프레임별 손목 속도(비율)를 전부 계산해서
      메모리에 저장해둔다 (아직 스윙 판정은 안 함).
    - 그 영상 자체의 속도 분포에서 "가만히 있을 때 노이즈 수준"을 중앙값(median)과
      MAD(median absolute deviation, 중앙값 절대편차)로 통계 내서, "노이즈보다 --adaptive-k
      배 이상 확실히 튀는 구간"만 스윙 후보로 잡는 임계값을 그 영상에 맞게 자동 계산한다.
      (중앙값/MAD를 쓰는 이유: 평균/표준편차는 스윙처럼 큰 값 몇 개에도 쉽게 휘둘리지만,
      중앙값/MAD는 그런 소수의 큰 값에 거의 영향을 안 받는 "로버스트" 통계라서 "평소 노이즈
      수준"을 더 안정적으로 대표한다.)
    - 2차 패스: 계산된 임계값으로 실제 스윙 판정(연속 프레임/쿨다운 로직)을 하고, 화면
      오버레이를 다시 그리면서 저장/미리보기한다 (YOLO는 다시 안 돌리고 1차 패스에서
      캐시해둔 관절 좌표를 재사용하므로 크게 느려지지 않는다).
  --speed-thres 를 직접 지정하면 이 자동 계산을 끄고 그 값을 그대로 쓴다 (수동 오버라이드는
  여전히 가능).

자세 필터 (오탐 방지):
  - 공을 줍거나 물건을 집으려고 몸을 숙이는 동작이 "손목이 빠르게 움직인다"는
    조건만으로는 스윙과 구분이 안 될 때가 있어서, 아래 필터를 추가로 적용한다.
    (a) torso_tilt_deg: 어깨-골반 라인이 수직에서 너무 많이 기울면(허리를 깊이 숙임) 제외
    (b) wrist_below_hip_ratio: 손목이 골반보다 한참 아래에 있으면 제외
    (c) wrist_near_feet_ratio: 손목이 사람 박스 전체 세로 길이 중 발쪽(하단)에 너무
        가까우면 제외.
  - 방향 필터(min_horizontal_dominance)는 손목이 "주로 가로로" 움직여야 스윙으로 인정.

추적 오류(outlier) 필터:
  - 사람 추적(YOLO-Pose)이 순간적으로 다른 사람/사물로 튀거나, 왼쪽/오른쪽 손목 선택이
    프레임마다 뒤바뀌면서(get_wrist_point의 히스테리시스로 대부분 막히지만 완전히는 아님)
    손목 좌표가 한 프레임 만에 비현실적으로 크게 점프하는 경우가 있다. 이것도 "박스 높이
    대비 비율"로 판단해서(--max-plausible-speed) 카메라 거리와 무관하게 걸러낸다.

주의:
  - 이건 "손목이 빠르게 움직였다"는 것만 보고 판단하는 간단한 방법이라, 헛스윙/파울/번트를
    구분하지는 못한다. 진짜 정밀하게 하려면 방망이(bat) 탐지 + 각도 분석을 추가하는 게 좋다.
  - --debug-pose 를 켜면 화면에 speed ratio(%) 값이 함께 표시된다.

설치:
    pip install ultralytics

사용법:
    python detect_swing_pose.py baseball9.mp4
    python detect_swing_pose.py baseball9.mp4 --save-video swing_out.mp4 --no-show --debug-pose
    python detect_swing_pose.py baseball9.mp4 --speed-thres 0.03   # 자동 계산 끄고 수동 지정
    python detect_swing_pose.py baseball9.mp4 --roi 100,100,600,800   # 타자 박스 근처만 보고 싶을 때

첫 실행 시 yolov8n-pose.pt 가 없으면 ultralytics가 자동 다운로드함(인터넷 필요).
"""

import argparse
import math
import os
import sys
from collections import deque

import cv2

from ultralytics import YOLO

# COCO pose 키포인트 인덱스
LEFT_SHOULDER, RIGHT_SHOULDER = 5, 6
LEFT_ELBOW, RIGHT_ELBOW = 7, 8
LEFT_WRIST, RIGHT_WRIST = 9, 10
LEFT_HIP, RIGHT_HIP = 11, 12

SKELETON_EDGES = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # 어깨-팔꿈치-손목
    (5, 11), (6, 12), (11, 12),               # 상체-골반
]


def parse_args():
    p = argparse.ArgumentParser(description="YOLOv8-Pose로 타자 손목 속도를 측정해 스윙 감지")
    p.add_argument("video_pos", nargs="?", default=None, help="입력 영상 파일 (위치 인자, 예: baseball9.mp4)")
    p.add_argument("--video", default="baseball9.mp4", help="입력 영상 파일 (기본: baseball9.mp4)")
    p.add_argument("--model", default="yolov8n-pose.pt", help="YOLO-Pose 가중치 (기본: yolov8n-pose.pt, 없으면 자동 다운로드)")
    p.add_argument("--save-video", default=None, help="결과 영상을 저장할 파일 경로 (예: swing_out.mp4)")
    p.add_argument("--save-csv", default=None, help="결과 csv 경로 (기본: <영상이름>_swing.csv)")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음")
    p.add_argument("--conf-thres", type=float, default=0.3, help="사람 검출 신뢰도 임계값")
    p.add_argument("--imgsz", type=int, default=960, help="추론 해상도")
    p.add_argument("--kp-conf-thres", type=float, default=0.3, help="키포인트(손목 등) 신뢰도 임계값")
    p.add_argument("--roi", default=None, help="타자 탐지 영역 x1,y1,x2,y2 (지정 안 하면 전체 화면에서 최대 사람)")
    p.add_argument("--smooth-window", type=int, default=3, help="손목 속도를 평활화할 이동평균 윈도우 (프레임 수)")
    p.add_argument("--speed-thres", type=float, default=None,
                    help="[수정] 기본은 None = 자동 계산. 이 영상 자체의 '가만히 있을 때' 속도 분포에서 "
                         "중앙값 + adaptive-k*MAD 로 임계값을 매 영상마다 자동으로 구한다. 값을 직접 "
                         "넘기면 자동 계산을 끄고 그 값을 그대로 쓴다 (기존처럼 수동 튜닝하고 싶을 때).")
    p.add_argument("--adaptive-k", type=float, default=5.0,
                    help="[추가] 자동 임계값 계산에 쓰는 배수. '평소 노이즈 수준(중앙값)'보다 MAD 기준 "
                         "몇 배 이상 튀어야 스윙 후보로 볼지 (기본 5.0). 스윙이 너무 안 잡히면 낮추고"
                         "(예: 3.5), 너무 잘 잡히면(오탐) 높이면(예: 7) 된다.")
    p.add_argument("--adaptive-floor", type=float, default=0.008,
                    help="[추가] 자동 계산된 임계값의 최소값. 영상이 너무 정적이어서 MAD가 0에 가까울 때 "
                         "임계값이 비현실적으로 낮아지는 것을 막는다 (기본 0.008).")
    p.add_argument("--adaptive-ceiling", type=float, default=0.35,
                    help="[추가] 자동 계산된 임계값의 최대값 (기본 0.35). 위쪽 안전판.")
    p.add_argument("--min-swing-frames", type=int, default=2,
                    help="스윙 후보 속도가 이 프레임 수 이상 연속돼야 실제 스윙으로 확정")
    p.add_argument("--cooldown-frames", type=int, default=15,
                    help="스윙 확정 후 이 프레임 수 동안은 재판정하지 않음 (중복 카운트 방지)")
    p.add_argument("--swing-text-hold-frames", type=int, default=20,
                    help="'SWING!' 텍스트를 화면에 유지할 프레임 수 (기본 20프레임, 30fps 기준 약 0.7초)")
    p.add_argument("--max-torso-tilt-deg", type=float, default=65.0,
                    help="어깨-골반 라인이 수직에서 이 각도(도) 넘게 기울면(허리 숙임) 스윙 후보에서 제외 (기본 65도)")
    p.add_argument("--max-wrist-below-hip-ratio", type=float, default=0.35,
                    help="손목이 골반보다 이 비율(상체 길이 기준) 이상 아래로 내려가면(공 줍기 등) 스윙 후보에서 제외 (기본 0.35)")
    p.add_argument("--max-wrist-near-feet-ratio", type=float, default=0.82,
                    help="손목이 사람 박스 세로 길이 중 이 비율(0~1, 1이면 박스 맨 아래=발 위치) 보다 "
                         "더 아래로 내려가면 스윙 후보에서 제외한다 (기본 0.82)")
    p.add_argument("--direction-window", type=int, default=6,
                    help="손목 이동 방향(수평 vs 수직)을 판단할 때 볼 최근 프레임 수 (기본 6)")
    p.add_argument("--min-horizontal-dominance", type=float, default=0.6,
                    help="이 윈도우 동안 |가로이동| 이 |세로이동| 의 몇 배여야 스윙으로 인정할지 (기본 0.6)")
    p.add_argument("--max-plausible-speed", type=float, default=0.12,
                    help="[수정] 기존 0.5는 너무 느슨해서 손목 좌/우 선택이 뒤바뀌며 생기는 가짜 점프를 "
                         "못 걸렀다 (baseball10.mp4 79프레임에서 0.197 관측, 안 걸림). 0.12로 낮춰서 "
                         "이걸 잡는다. 단위는 '사람 박스 높이 대비 비율'.")
    p.add_argument("--wrist-switch-margin", type=float, default=0.15,
                    help="[추가] 왼/오른쪽 손목 선택 히스테리시스 여유값. 둘 다 비슷한 신뢰도로 잡힐 때 "
                         "프레임마다 왼/오른이 뒤바뀌면서 생기는 가짜 속도 스파이크를 막는다 (기본 0.15).")
    p.add_argument("--debug-pose", action="store_true", help="상체 기울기/손목높이/이동방향 값을 화면에 표시")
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


def pick_batter(result, roi):
    """
    한 프레임의 pose 결과에서 '타자'로 볼 사람 1명을 고른다.
    roi가 있으면 그 안에 중심이 있는 사람 중 바운딩박스가 가장 큰 사람,
    없으면 전체 화면에서 바운딩박스가 가장 큰 사람을 선택한다.
    반환: (keypoints_xy: (17,2) ndarray, keypoints_conf: (17,) ndarray, box) 또는 None
    """
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None

    boxes = result.boxes.xyxy.cpu().numpy()
    kpts_xy = result.keypoints.xy.cpu().numpy()       # (N, 17, 2)
    kpts_conf = result.keypoints.conf
    kpts_conf = kpts_conf.cpu().numpy() if kpts_conf is not None else None

    best_idx = None
    best_area = -1
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        if roi is not None:
            rx1, ry1, rx2, ry2 = roi
            if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
                continue
        area = (x2 - x1) * (y2 - y1)
        if area > best_area:
            best_area = area
            best_idx = i

    if best_idx is None:
        return None

    conf_arr = kpts_conf[best_idx] if kpts_conf is not None else None
    return kpts_xy[best_idx], conf_arr, boxes[best_idx]


def get_wrist_point(kxy, kconf, kp_conf_thres, prev_side=None, switch_margin=0.15):
    """왼쪽/오른쪽 손목 중 손목 위치를 채택한다. 선택된 쪽(L/R)도 함께 반환한다.

    [수정] 매 프레임 독립적으로 "이번 프레임에 신뢰도 더 높은 쪽"을 다시 고르면, 두 손목이
    비슷한 신뢰도로 잡히는 구간에서 프레임마다 왼쪽↔오른쪽이 뒤바뀌면서, 실제로는 안
    움직였는데도 순간적으로 큰 거리를 이동한 것처럼 계산되는 가짜 속도 스파이크가 생긴다
    (baseball10.mp4 79프레임에서 실제로 관찰됨). 그래서 이전 프레임에서 쓰던 쪽을 그대로
    유지하다가, 반대쪽 신뢰도가 switch_margin 이상 확실히 높을 때만 갈아탄다(히스테리시스)."""
    scores = {}
    for side, idx in (("L", LEFT_WRIST), ("R", RIGHT_WRIST)):
        conf = kconf[idx] if kconf is not None else 1.0
        x, y = kxy[idx]
        if conf >= kp_conf_thres and x > 0 and y > 0:
            scores[side] = (conf, x, y)

    if not scores:
        return None, None

    if prev_side is not None and prev_side in scores:
        chosen_side = prev_side
        prev_conf = scores[prev_side][0]
        for other_side, (oconf, ox, oy) in scores.items():
            if other_side != prev_side and oconf > prev_conf + switch_margin:
                chosen_side = other_side
    else:
        chosen_side = max(scores, key=lambda s: scores[s][0])

    conf, x, y = scores[chosen_side]
    return (float(x), float(y)), chosen_side


def compute_body_geometry(kxy, kconf, kp_conf_thres):
    """
    어깨 중심 / 골반 중심 / 상체 길이(body_height) / 상체 기울기(torso_tilt_deg)를 계산.
    어깨나 골반 키포인트 신뢰도가 부족하면 None 반환.
    """
    needed = (LEFT_SHOULDER, RIGHT_SHOULDER, LEFT_HIP, RIGHT_HIP)
    for idx in needed:
        conf = kconf[idx] if kconf is not None else 1.0
        x, y = kxy[idx]
        if conf < kp_conf_thres or x <= 0 or y <= 0:
            return None

    lsh, rsh = kxy[LEFT_SHOULDER], kxy[RIGHT_SHOULDER]
    lhip, rhip = kxy[LEFT_HIP], kxy[RIGHT_HIP]
    shoulder_center = ((lsh[0] + rsh[0]) / 2, (lsh[1] + rsh[1]) / 2)
    hip_center = ((lhip[0] + rhip[0]) / 2, (lhip[1] + rhip[1]) / 2)

    dx = shoulder_center[0] - hip_center[0]
    dy = shoulder_center[1] - hip_center[1]
    body_height = max(1.0, (dx ** 2 + dy ** 2) ** 0.5)
    torso_tilt_deg = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

    return {
        "shoulder_center": shoulder_center,
        "hip_center": hip_center,
        "body_height": body_height,
        "torso_tilt_deg": torso_tilt_deg,
    }


def compute_adaptive_threshold(speed_values, k=5.0, floor=0.008, ceiling=0.35):
    """[추가] 이 영상 자체의 '가만히 있을 때' 속도 분포에서 중앙값(median)과
    MAD(median absolute deviation)를 구해서, 노이즈 수준보다 k*MAD 이상 확실히
    튀는 지점만 스윙 후보로 잡는 임계값을 자동 계산한다.

    중앙값/MAD를 쓰는 이유: 평균/표준편차는 스윙처럼 드물게 큰 값 몇 개에도 쉽게
    휘둘리지만(끌려 올라감), 중앙값/MAD는 그런 소수의 큰 값에 거의 영향을 안 받는
    "로버스트" 통계라서 '평소 노이즈 수준'을 훨씬 안정적으로 대표한다."""
    values = sorted(v for v in speed_values if v is not None)
    if not values:
        return floor
    n = len(values)
    median = values[n // 2] if n % 2 == 1 else (values[n // 2 - 1] + values[n // 2]) / 2
    abs_dev = sorted(abs(v - median) for v in values)
    mad = abs_dev[n // 2] if n % 2 == 1 else (abs_dev[n // 2 - 1] + abs_dev[n // 2]) / 2
    mad_std = mad * 1.4826  # 정규분포 기준 MAD -> 표준편차 환산 상수
    thres = median + k * mad_std
    return max(floor, min(ceiling, thres))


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
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_swing.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
    print("[정보] 1차 패스: 관절/속도 분석 중...")

    # ------------------------------------------------------------------
    # 1차 패스: YOLO로 프레임별 손목 속도/자세를 계산해 메모리에 캐시.
    # (아직 스윙 판정은 안 함 - 임계값을 이 결과로부터 계산해야 하므로)
    # ------------------------------------------------------------------
    speed_buffer = deque(maxlen=args.smooth_window)
    prev_wrist = None
    prev_wrist_side = None
    wrist_history = deque(maxlen=args.direction_window)

    records = []  # 프레임별 캐시 (2차 패스에서 재사용)
    speed_pool_for_threshold = []  # 정상 프레임(outlier 아님)의 속도값 -> 임계값 자동계산용

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model(frame, conf=args.conf_thres, imgsz=args.imgsz, classes=[0], verbose=False)
        result = results[0]
        picked = pick_batter(result, roi)

        wrist = None
        wrist_side = None
        speed_raw_px = 0.0
        speed_ratio = 0.0
        speed_smoothed = 0.0
        is_outlier_jump = False
        geom = None
        box = None
        box_h = None
        kxy = kconf = None
        pose_valid = True
        wrist_below_hip_ratio = None
        wrist_near_feet_ratio = None
        dx_win = dy_win = 0.0

        if picked is not None:
            kxy, kconf, box = picked
            wrist, wrist_side = get_wrist_point(kxy, kconf, args.kp_conf_thres, prev_wrist_side, args.wrist_switch_margin)
            geom = compute_body_geometry(kxy, kconf, args.kp_conf_thres)
            x1, y1, x2, y2 = map(int, box)
            box_h = max(1.0, float(y2 - y1))

        if wrist is not None:
            prev_wrist_side = wrist_side
            wx, wy = wrist
            if prev_wrist is not None:
                speed_raw_px = ((wx - prev_wrist[0]) ** 2 + (wy - prev_wrist[1]) ** 2) ** 0.5
            speed_ratio = speed_raw_px / box_h if box_h else 0.0

            is_outlier_jump = prev_wrist is not None and speed_ratio > args.max_plausible_speed
            if is_outlier_jump:
                pose_valid = False
                # [수정] 이 프레임의 튀은 속도값은 이동평균(speed_buffer)에 넣지 않는다(노이즈로
                # 취급). 하지만 prev_wrist(다음 프레임 거리 계산의 기준점)는 아래에서 무조건
                # 지금 위치로 갱신한다. [버그] 원래는 outlier일 때 prev_wrist를 안 갱신해서,
                # 진짜 스윈(손목이 빠르게 움직이는 구간)이 시작되자마자 한 번 outlier로 걸리면
                # prev_wrist가 그 시점에 얼어붙고, 다음 프레임들은 전부 "오래된 얼어붙은 기준점 대비
                # 거리"로 계산되면서 값이 계속 커지기만 해서(실제 손목은 그 기준점에서 계속 멀어져가니까)
                # 스윈 구간 전체가 영상 끝까지 계속 outlier로 간주되어 영원히 스윈 후보에서 제외되는
                # 도미노 버그가 있었다(baseball11.mp4에서 실제 관찰됨: 33번부터 영상 끝까지
                # 계속 outlier=True, speed_smoothed가 0.0153에서 아예 멈춤). prev_wrist를 항상 갱신하면
                # 다음 프레임은 바로 직전 실제 위치 기준으로 정상적으로 거리가 계산되면서,
                # 틀린 L/R 선택으로 인한 단일 프레임 스파이크만 정확히 걸러내고, 진짜 스윈은 그
                # 바로 다음 프레임부터 다시 정상 측정된다.
                speed_smoothed = sum(speed_buffer) / len(speed_buffer) if speed_buffer else 0.0
            else:
                speed_buffer.append(speed_ratio)
                speed_smoothed = sum(speed_buffer) / len(speed_buffer)
            prev_wrist = (wx, wy)

            if geom is not None:
                torso_tilt_deg = geom["torso_tilt_deg"]
                hip_y = geom["hip_center"][1]
                body_height = geom["body_height"]
                wrist_below_hip_ratio = (wy - hip_y) / body_height
                if torso_tilt_deg > args.max_torso_tilt_deg:
                    pose_valid = False
                if wrist_below_hip_ratio > args.max_wrist_below_hip_ratio:
                    pose_valid = False

            if box is not None:
                bx1, by1, bx2, by2 = box
                wrist_near_feet_ratio = (wy - by1) / box_h
                if wrist_near_feet_ratio > args.max_wrist_near_feet_ratio:
                    pose_valid = False

            if not is_outlier_jump:
                wrist_history.append((wx, wy))
            if len(wrist_history) >= 2:
                dx_win = wrist_history[-1][0] - wrist_history[0][0]
                dy_win = wrist_history[-1][1] - wrist_history[0][1]
                direction_valid = abs(dx_win) >= args.min_horizontal_dominance * abs(dy_win)
                pose_valid = pose_valid and direction_valid

            if pose_valid and not is_outlier_jump:
                speed_pool_for_threshold.append(speed_smoothed)
        else:
            prev_wrist = None
            speed_buffer.clear()
            prev_wrist_side = None

        records.append({
            "wrist": wrist, "box": box, "kxy": kxy, "kconf": kconf, "geom": geom,
            "speed_smoothed": speed_smoothed, "pose_valid": pose_valid,
            "is_outlier_jump": is_outlier_jump, "speed_raw_px": speed_raw_px,
            "speed_ratio": speed_ratio, "wrist_below_hip_ratio": wrist_below_hip_ratio,
            "wrist_near_feet_ratio": wrist_near_feet_ratio, "dx_win": dx_win, "dy_win": dy_win,
        })
        frame_idx += 1

    cap.release()
    total_frames = frame_idx

    # ------------------------------------------------------------------
    # 임계값 결정: 수동 지정이 없으면 이 영상 데이터로 자동 계산
    # ------------------------------------------------------------------
    if args.speed_thres is not None:
        speed_thres = args.speed_thres
        print(f"[정보] speed-thres 수동 지정: {speed_thres:.4f}")
    else:
        speed_thres = compute_adaptive_threshold(
            speed_pool_for_threshold, k=args.adaptive_k,
            floor=args.adaptive_floor, ceiling=args.adaptive_ceiling,
        )
        print(f"[정보] speed-thres 자동 계산: {speed_thres:.4f}  "
              f"(이 영상의 정상 프레임 {len(speed_pool_for_threshold)}개 분포 기준, "
              f"adaptive-k={args.adaptive_k})")

    print(f"[정보] min-swing-frames: {args.min_swing_frames} | cooldown: {args.cooldown_frames}프레임 "
          f"| max-plausible-speed(비율): {args.max_plausible_speed}")

    # ------------------------------------------------------------------
    # 스윙 판정: 캐시된 speed_smoothed/pose_valid 시퀀스에 대해 연속프레임+쿨다운 로직 적용
    # (YOLO 재실행 없음 - 순수 파이썬 순회라 빠르다)
    # ------------------------------------------------------------------
    above_thres_streak = 0
    cooldown = 0
    swing_count = 0
    for rec in records:
        is_swing_frame = False
        swing_event = False
        if cooldown > 0:
            cooldown -= 1
            above_thres_streak = 0
        else:
            if rec["speed_smoothed"] >= speed_thres and rec["pose_valid"]:
                above_thres_streak += 1
            else:
                above_thres_streak = 0
            if above_thres_streak >= args.min_swing_frames:
                is_swing_frame = True
                swing_event = True
                swing_count += 1
                cooldown = args.cooldown_frames
                above_thres_streak = 0
        rec["is_swing_frame"] = is_swing_frame
        rec["swing_event"] = swing_event

    print(f"[정보] 2차 패스: 렌더링/저장 중... (스윙 감지 {swing_count}회)")

    # ------------------------------------------------------------------
    # 2차 패스: 영상을 다시 읽으면서(캐시된 관절 데이터 재사용, YOLO 재실행 없음)
    # 오버레이를 그려서 저장/미리보기
    # ------------------------------------------------------------------
    need_render = bool(save_video_path) or not args.no_show
    writer = None
    if need_render:
        cap2 = cv2.VideoCapture(video_path)
        if save_video_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
            print(f"[정보] 결과 저장 예정: {save_video_path}")

        swing_text_remaining = 0
        running_swing_count = 0
        idx = 0
        while True:
            ok, frame = cap2.read()
            if not ok or idx >= len(records):
                break
            rec = records[idx]

            if rec["kxy"] is not None:
                kxy, kconf = rec["kxy"], rec["kconf"]
                for a, b in SKELETON_EDGES:
                    pa, pb = kxy[a], kxy[b]
                    ca = kconf[a] if kconf is not None else 1.0
                    cb = kconf[b] if kconf is not None else 1.0
                    if ca >= args.kp_conf_thres and cb >= args.kp_conf_thres and pa[0] > 0 and pb[0] > 0:
                        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (200, 200, 200), 2)

            if rec["box"] is not None:
                x1, y1, x2, y2 = map(int, rec["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

            if rec["wrist"] is not None:
                wx, wy = rec["wrist"]
                if args.debug_pose:
                    geom = rec["geom"]
                    tilt_txt = f"{geom['torso_tilt_deg']:.0f}deg" if geom is not None else "N/A"
                    whr = rec["wrist_below_hip_ratio"]
                    whr_txt = f"{whr:.2f}" if whr is not None else "N/A"
                    feet = rec["wrist_near_feet_ratio"]
                    feet_txt = f"{feet:.2f}" if feet is not None else "N/A"
                    outlier_txt = "OUTLIER!" if rec["is_outlier_jump"] else ""
                    cv2.putText(
                        frame,
                        f"tilt {tilt_txt} | wrist/hip {whr_txt} | feet ratio {feet_txt} | "
                        f"speed {rec['speed_smoothed']*100:.1f}% (thres {speed_thres*100:.1f}%) | "
                        f"dx {rec['dx_win']:.0f} dy {rec['dy_win']:.0f} | valid {rec['pose_valid']} {outlier_txt}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 255, 0) if rec["pose_valid"] else (0, 0, 255), 1,
                    )
                if rec["is_outlier_jump"]:
                    wrist_color = (0, 0, 255)
                elif rec["pose_valid"]:
                    wrist_color = (0, 255, 0)
                else:
                    wrist_color = (150, 150, 150)
                cv2.circle(frame, (int(wx), int(wy)), 14, wrist_color, 3)

            if rec["swing_event"]:
                swing_text_remaining = args.swing_text_hold_frames
                running_swing_count += 1
            if swing_text_remaining > 0:
                cv2.putText(frame, "SWING!", (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 0, 255), 4)
                swing_text_remaining -= 1

            cv2.putText(
                frame, f"wrist speed: {rec['speed_smoothed']*100:.1f}% | swings: {running_swing_count}",
                (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
            )
            if roi is not None:
                cv2.rectangle(frame, (roi[0], roi[1]), (roi[2], roi[3]), (255, 0, 0), 1)

            if writer is not None:
                writer.write(frame)
            if not args.no_show:
                cv2.imshow("detect_swing_pose", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

            idx += 1

        cap2.release()
        if writer is not None:
            writer.release()
        if not args.no_show:
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # CSV 저장
    # ------------------------------------------------------------------
    rows = [("frame", "speed_ratio", "speed_smoothed_ratio", "speed_thres_used",
              "pose_valid", "is_outlier_jump", "is_swing_frame", "swing_event")]
    for i, rec in enumerate(records):
        rows.append((i, round(rec["speed_ratio"], 4), round(rec["speed_smoothed"], 4),
                     round(speed_thres, 4), rec["pose_valid"], rec["is_outlier_jump"],
                     rec["is_swing_frame"], rec["swing_event"]))
    with open(csv_path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(",".join("" if v is None else str(v) for v in row) + "\n")

    print(f"[결과] 총 프레임 {total_frames} / 스윙 감지 {swing_count}회 / 사용된 speed_thres {speed_thres:.4f}")
    print(f"[정보] CSV 저장: {csv_path}")
    print(
        "\n[안내] 스윙이 너무 안 잡히거나 너무 많이 잡히면:\n"
        "  - 기본은 이 영상 데이터로 자동 계산된 speed_thres를 씁니다 (위 출력값 확인).\n"
        "  - 너무 안 잡히면 --adaptive-k 를 낮춰보세요 (예: 5.0 -> 3.5).\n"
        "  - 너무 잘 잡히면(오탐) --adaptive-k 를 높여보세요 (예: 5.0 -> 7.0).\n"
        "  - 특정 값으로 고정하고 싶으면 --speed-thres 를 직접 지정하면 자동 계산을 끄고 그 값을 씁니다.\n"
        "  - CSV의 is_outlier_jump 컬럼이 True인 행이 많으면 --max-plausible-speed 를 낮춰보세요.\n"
        "  - 공 줍기 등이 계속 스윙으로 잡히면 --max-wrist-near-feet-ratio 를 낮춰보세요.\n"
        "  - 오탐(사람이 아닌데 잡힘, 관중 등)이 많으면 --roi 로 타자 영역만 지정하세요.\n"
        "  - --debug-pose 를 켜고 저장된 영상을 보면서 실제 speed% 와 thres% 를 비교하면 감이 잡힙니다.\n"
    )


if __name__ == "__main__":
    main()
