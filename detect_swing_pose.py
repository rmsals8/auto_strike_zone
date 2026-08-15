"""
detect_swing_pose.py
- Ultralytics YOLOv8-Pose 모델로 타자(사람)의 관절 키포인트를 뽑고,
  손목(wrist) 좌표의 프레임 간 이동 속도를 계산해서 스윙 여부를 판정한다.

[구조] 핵심 로직은 run_swing_detection() 함수로 분리되어 있어서, 다른 스크립트
(judge_pitches_from_csv.py 등)가 CLI를 거치지 않고 바로 import해서 "영상 전체의
스윙 여부표"를 한 번에 뽑아 쓸 수 있다. CLI(main())는 이 함수를 인자만 채워서
호출하는 얇은 래퍼일 뿐이다. (detect_baseball_yolo_track.py의 run_ball_tracking()과 동일한 패턴)

[복구된 기능 - 중요] 이 파일이 한 번 리팩터링되면서 이전에 이미 고쳐뒀던 버그 3개가
되돌아갔던 걸 다시 복구했다:
  1) 적응형(adaptive) 임계값 계산이 통째로 빠져있었다 (--adaptive-k 등 CLI 인자 자체가
     없어서, 예전에 쓰던 --adaptive-k 2.0 --adaptive-floor 0.003 같은 명령이 아예 실행
     안 되는 상태였다). speed_thres=None이면 이 영상 자체의 "가만히 있을 때" 속도 분포에서
     중앙값(median) + adaptive_k * MAD 로 임계값을 자동 계산하는 2-pass 구조를 복구했다.
     (평균/표준편차 대신 중앙값/MAD를 쓰는 이유: 스윙처럼 드물게 큰 값 몇 개에 덜 휘둘리는
     "로버스트" 통계라서 '평소 노이즈 수준'을 더 안정적으로 대표하기 때문)
  2) outlier(추적 오류로 손목이 순간 크게 튄) 프레임에서 prev_wrist(다음 프레임 거리 계산의
     기준점)를 갱신 안 하던 버그가 되돌아와 있었다. 이러면 스윙이 시작되자마자 한 번
     outlier로 걸리는 순간 기준점이 그 자리에 얼어붙고, 그 뒤 모든 프레임이 "오래된 기준점
     대비 거리"로 계산되며 값이 계속 커지기만 해서 영상 끝까지 계속 outlier로 오판되는
     도미노 버그가 있었다(baseball10/11.mp4에서 실제 관찰됨). prev_wrist는 outlier든
     아니든 항상 지금 위치로 갱신하도록 복구했다 - 그래야 다음 프레임은 직전 실제 위치
     기준으로 정상 계산되고, 진짜 스윙은 바로 다음 프레임부터 다시 정상 측정된다.
  3) max_plausible_speed 기본값이 0.12 -> 0.5로 되돌아가 있었다. 0.5는 너무 느슨해서
     좌/우 손목 선택이 프레임마다 뒤바뀌며 생기는 가짜 속도 스파이크를 못 걸렀다. 0.12로
     복구했다.
  + 좌/우 손목 선택에 히스테리시스(wrist_switch_margin)도 복구했다. 두 손목이 비슷한
    신뢰도로 잡힐 때 프레임마다 왼/오른이 뒤바뀌면서 생기는 가짜 속도 스파이크를 막는다.

원리:
  1. 매 프레임 pose 모델로 사람 키포인트를 추출한다.
  2. 화면에서 가장 크게(또는 --roi 안에) 잡힌 사람 1명을 타자로 간주한다.
  3. 왼쪽/오른쪽 손목 중 위치를 채택한다 (히스테리시스로 프레임마다 뒤바뀌는 것 방지).
  4. 손목의 프레임 간 이동 거리(px)를 "사람 박스 높이 대비 비율"로 환산해서 속도로 쓰고,
     최근 N프레임 이동평균으로 노이즈를 줄인다 (카메라 거리/줌이 달라도 같은 비율 기준이 통함).
  5. 이 속도(비율)가 임계값 이상으로 min_swing_frames 이상 연속되면 "스윙 구간"으로
     판정한다. 판정 후에는 cooldown_frames 동안 재판정을 쉬어서 중복 카운트를 막는다.

자세 필터 (오탐 방지):
  (a) torso_tilt_deg: 어깨-골반 라인이 수직에서 너무 기울면(허리 깊이 숙임) 제외
  (b) wrist_below_hip_ratio: 손목이 골반보다 한참 아래에 있으면 제외
  (c) wrist_near_feet_ratio: 손목이 사람 박스 세로 길이 중 발쪽에 너무 가까우면 제외
      (공 줍기 등은 골반 자체도 같이 내려가서 (b)만으론 못 거르는 경우가 있어 (c)로 보강)
  방향 필터(min_horizontal_dominance): 배트는 원 그리듯 휘둘러 세로 이동도 크므로 완화된 값 사용.

설치:
    pip install ultralytics

사용법:
    python detect_swing_pose.py baseball9.mp4
    python detect_swing_pose.py baseball11.mp4 --save-video swing_out3.mp4 --no-show --debug-pose --adaptive-k 2.0 --adaptive-floor 0.003 --min-swing-frames 1
    python detect_swing_pose.py baseball9.mp4 --speed-thres 0.03   # 자동 계산 끄고 수동 지정

다른 스크립트에서 재사용:
    from detect_swing_pose import run_swing_detection
    swing_track = run_swing_detection("baseball9.mp4", no_show=True, save_video_path=None,
                                       adaptive_k=2.0, adaptive_floor=0.003, min_swing_frames=1)
    # swing_track: {frame_idx: {"is_swing_frame": bool, "swing_event": bool,
    #                            "speed_smoothed_ratio": float, "pose_valid": bool,
    #                            "is_outlier_jump": bool}}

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
    p.add_argument("--model", default="yolov8n-pose.pt", help="YOLO-Pose 가중치 (기본: yolov8n-pose.pt)")
    p.add_argument("--save-video", default=None, help="결과 영상을 저장할 파일 경로 (예: swing_out.mp4)")
    p.add_argument("--save-csv", default=None, help="결과 csv 경로 (기본: <영상이름>_swing.csv)")
    p.add_argument("--no-show", action="store_true", help="화면 미리보기를 띄우지 않음")
    p.add_argument("--conf-thres", type=float, default=0.3, help="사람 검출 신뢰도 임계값")
    p.add_argument("--imgsz", type=int, default=960, help="추론 해상도")
    p.add_argument("--kp-conf-thres", type=float, default=0.3, help="키포인트(손목 등) 신뢰도 임계값")
    p.add_argument("--roi", default=None, help="타자 탐지 영역 x1,y1,x2,y2 (지정 안 하면 전체 화면에서 최대 사람)")
    p.add_argument("--smooth-window", type=int, default=3, help="손목 속도를 평활화할 이동평균 윈도우 (프레임 수)")
    p.add_argument("--speed-thres", type=float, default=None,
                    help="기본은 None = 자동(적응형) 계산. 이 영상 자체의 '가만히 있을 때' 속도 분포에서 "
                         "중앙값 + adaptive-k*MAD 로 임계값을 매 영상마다 자동으로 구한다. 값을 직접 "
                         "넘기면 자동 계산을 끄고 그 값을 그대로 쓴다.")
    p.add_argument("--adaptive-k", type=float, default=3.5,
                    help="자동 임계값 계산에 쓰는 배수. '평소 노이즈 수준(중앙값)'보다 MAD 기준 몇 배 "
                         "이상 튀어야 스윙 후보로 볼지 (기본 3.5). --adaptive-trim으로 노이즈 기준선 "
                         "자체에서 스윙 후보를 먼저 걸러내므로, 예전 기본값(5.0~7.0)보다 낮춰도 "
                         "오탐에 덜 취약하다. 스윙이 너무 안 잡히면 낮추고(예: 2.0~3.0), 오탐이 "
                         "남으면 높이면(예: 5~7) 된다.")
    p.add_argument("--adaptive-floor", type=float, default=0.015,
                    help="자동 계산된 임계값의 최소값. 영상이 너무 정적이어서 MAD가 0에 가까울 때 "
                         "임계값이 비현실적으로 낮아지는 것을 막는다 (기본 0.015).")
    p.add_argument("--adaptive-ceiling", type=float, default=0.35,
                    help="자동 계산된 임계값의 최대값 (기본 0.35). 위쪽 안전판.")
    p.add_argument("--adaptive-trim", type=float, default=0.2,
                    help="'평소 노이즈' 기준선(median/MAD)을 구하기 전에, 속도값 분포 상위 이 비율을 "
                         "'잠재적 스윙 후보'로 보고 먼저 제외한다 (기본 0.2 = 상위 20%). 이렇게 안 하면 "
                         "실제 스윙 프레임이 스스로의 '평소' 기준에 섞여 들어가 임계값이 스윙 피크값 "
                         "바로 밑까지 따라 올라가버린다.")
    p.add_argument("--min-swing-frames", type=int, default=2,
                    help="스윙 후보 속도가 이 프레임 수 이상 연속돼야 실제 스윙으로 확정 (기본 2)")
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
    p.add_argument("--min-horizontal-dominance", type=float, default=0.2,
                    help="이 윈도우 동안 |가로이동| 이 |세로이동| 의 몇 배여야 스윙으로 인정할지 (기본 0.2 - "
                         "0.6이었을 때 baseball3.mp4에서 실제 관찰됨: 진짜 스윙의 초반(로딩~다운스윙) "
                         "구간은 아직 회전이 안 붙어서 세로 이동이 가로보다 커서(dx=7.6,dy=27.4 등) "
                         "필터에 걸려 스윙 전체가 통째로 무효 처리됐다. '공 줍기'처럼 순수 수직 이동만 "
                         "있는 경우는 wrist-below-hip/wrist-near-feet 필터가 이미 걸러주므로 이 값은 "
                         "낮춰도 안전하다.")
    p.add_argument("--max-plausible-speed", type=float, default=0.15,
                    help="단위는 '사람 박스 높이 대비 비율' (기본 0.15 - baseball3.mp4에서 실제 관찰: 0.12는 "
                         "너무 낮아서 진짜 스윙의 팔로우스루(최고 속도 순간, 0.1254)까지 추적 오류로 "
                         "오인해 제외시켰다). 이보다 크게 한 프레임 만에 움직이면 '진짜 스윙'이 아니라 "
                         "추적 오류(다른 사람으로 순간 튐, 좌/우 손목 뒤바뀜 등)로 보고 이번 프레임을 "
                         "속도 계산에서 제외한다.")
    p.add_argument("--wrist-switch-margin", type=float, default=0.15,
                    help="왼/오른쪽 손목 선택 히스테리시스 여유값. 둘 다 비슷한 신뢰도로 잡힐 때 "
                         "프레임마다 왼/오른이 뒤바뀌면서 생기는 가짜 속도 스파이크를 막는다 (기본 0.15).")
    p.add_argument("--debug-pose", action="store_true", help="상체 기울기/손목높이/이동방향/속도 값을 화면에 표시")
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
    """한 프레임의 pose 결과에서 '타자'로 볼 사람 1명을 고른다 (roi 안에서, 또는 전체에서 박스가 가장 큰 사람)."""
    if result.boxes is None or len(result.boxes) == 0 or result.keypoints is None:
        return None

    boxes = result.boxes.xyxy.cpu().numpy()
    kpts_xy = result.keypoints.xy.cpu().numpy()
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

    [복구] 매 프레임 독립적으로 "이번 프레임에 신뢰도 더 높은 쪽"을 다시 고르면, 두 손목이
    비슷한 신뢰도로 잡히는 구간에서 프레임마다 왼쪽<->오른쪽이 뒤바뀌면서 가짜 속도 스파이크가
    생긴다. 이전 프레임에서 쓰던 쪽을 유지하다가, 반대쪽 신뢰도가 switch_margin 이상 확실히
    높을 때만 갈아탄다(히스테리시스)."""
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
    """어깨/골반 중심, 상체 길이, 상체 기울기(도)를 계산. 신뢰도 부족하면 None."""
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


def compute_adaptive_threshold(speed_values, k=3.5, floor=0.015, ceiling=0.35, trim_ratio=0.2):
    """[복구] 이 영상 자체의 '가만히 있을 때' 속도 분포에서 중앙값(median)과
    MAD(median absolute deviation)를 구해서, 노이즈 수준보다 k*MAD 이상 확실히
    튀는 지점만 스윙 후보로 잡는 임계값을 자동 계산한다.

    중앙값/MAD를 쓰는 이유: 평균/표준편차는 스윙처럼 드물게 큰 값 몇 개에도 쉽게
    휘둘리지만, 중앙값/MAD는 그런 소수의 큰 값에 거의 영향을 안 받는 "로버스트"
    통계라서 '평소 노이즈 수준'을 훨씬 안정적으로 대표한다.

    [수정] 그런데 이 '평소 노이즈 수준' 자체를 구할 때 영상 전체의 모든 유효 프레임을
    그대로 다 넣으면, 실제 스윙 프레임(값이 큰 소수)이 자기 자신의 '평소' 분포 계산에
    섞여 들어가 MAD를 부풀린다. MAD는 '소수의 튀는 값'에는 로버스트하지만, 스윙이 전체
    유효 프레임의 10~20%씩 차지하는 영상에서는 그 로버스트함이 깨진다 - 실제로
    baseball12.mp4에서 관찰됨: k=5.0(원래 기본값)이든 k=7.0이든 계산된 임계값이 실제
    스윙 피크(0.055)에 바짝 붙어버려서(0.053~0.071) 약한/짧은 스윙을 통째로 놓쳤다.
    그래서 분포 상위 trim_ratio(기본 20%)를 '잠재적 스윙 후보'로 보고 먼저 제외한 뒤,
    남은(더 확실히 '가만히 있는') 값들로만 median/MAD를 계산한다. 이러면 k를 다시
    낮춰도(3.5) '가만히 있을 때' 기준선이 스윙에 오염되지 않아 안전하다."""
    values = sorted(v for v in speed_values if v is not None)
    if not values:
        return floor
    n = len(values)
    keep_n = max(1, int(n * (1 - trim_ratio)))
    trimmed = values[:keep_n]
    tn = len(trimmed)
    median = trimmed[tn // 2] if tn % 2 == 1 else (trimmed[tn // 2 - 1] + trimmed[tn // 2]) / 2
    abs_dev = sorted(abs(v - median) for v in trimmed)
    mad = abs_dev[tn // 2] if tn % 2 == 1 else (abs_dev[tn // 2 - 1] + abs_dev[tn // 2]) / 2
    mad_std = mad * 1.4826  # 정규분포 기준 MAD -> 표준편차 환산 상수
    thres = median + k * mad_std
    return max(floor, min(ceiling, thres))


# ----------------------------------------------------------------------
# [핵심 로직] 다른 스크립트에서 바로 import해서 쓸 수 있는 재사용 함수.
# 2-pass 구조: 1차 패스로 프레임별 관절/속도를 전부 계산해 캐시해두고(아직 스윙 판정
# 안 함), 그 결과로 적응형 임계값을 구한 뒤, 2차 패스에서 연속프레임/쿨다운 로직을
# 적용하며 필요하면 렌더링한다. (YOLO는 1차 패스에서 한 번만 돌린다)
# ----------------------------------------------------------------------
def run_swing_detection(video_path, model=None, model_path="yolov8n-pose.pt", roi_str=None,
                         conf_thres=0.3, imgsz=960, kp_conf_thres=0.3, smooth_window=3,
                         speed_thres=None, adaptive_k=3.5, adaptive_floor=0.015, adaptive_ceiling=0.35,
                         adaptive_trim=0.2, min_swing_frames=2, cooldown_frames=15,
                         swing_text_hold_frames=20, max_torso_tilt_deg=65.0,
                         max_wrist_below_hip_ratio=0.35, max_wrist_near_feet_ratio=0.82,
                         direction_window=6, min_horizontal_dominance=0.2, max_plausible_speed=0.15,
                         wrist_switch_margin=0.15,
                         save_video_path=None, save_csv_path=None, no_show=True, debug_pose=False,
                         verbose=True):
    """
    영상을 YOLOv8-Pose로 훑어 프레임별 스윙 여부를 계산한다.
    반환: {frame_idx: {"is_swing_frame": bool, "swing_event": bool,
                        "speed_smoothed_ratio": float, "pose_valid": bool,
                        "is_outlier_jump": bool}}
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
    roi = parse_roi(roi_str, width, height)

    if verbose:
        print(f"[정보] 영상: {video_path} ({width}x{height} @ {fps:.1f}fps)")
        print("[정보] 1차 패스: 관절/속도 분석 중...")

    # ------------------------------------------------------------------
    # 1차 패스: 프레임별 손목 속도/자세를 계산해 캐시 (아직 스윙 판정 안 함)
    # ------------------------------------------------------------------
    speed_buffer = deque(maxlen=smooth_window)
    prev_wrist = None
    prev_wrist_side = None
    wrist_history = deque(maxlen=direction_window)

    records = []
    speed_pool_for_threshold = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model(frame, conf=conf_thres, imgsz=imgsz, classes=[0], verbose=False)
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
            wrist, wrist_side = get_wrist_point(kxy, kconf, kp_conf_thres, prev_wrist_side, wrist_switch_margin)
            geom = compute_body_geometry(kxy, kconf, kp_conf_thres)
            x1, y1, x2, y2 = map(int, box)
            box_h = max(1.0, float(y2 - y1))

        if wrist is not None:
            prev_wrist_side = wrist_side
            wx, wy = wrist
            if prev_wrist is not None:
                speed_raw_px = ((wx - prev_wrist[0]) ** 2 + (wy - prev_wrist[1]) ** 2) ** 0.5
            speed_ratio = speed_raw_px / box_h if box_h else 0.0

            is_outlier_jump = prev_wrist is not None and speed_ratio > max_plausible_speed
            if is_outlier_jump:
                pose_valid = False
                # [복구] outlier 프레임의 튄 속도값은 이동평균(speed_buffer)에 안 넣지만,
                # prev_wrist(다음 프레임 거리 계산 기준점)는 항상 지금 위치로 갱신한다.
                # 그래야 스윙이 시작되며 한 번 outlier로 걸려도 다음 프레임부터 바로
                # 정상적으로 다시 측정된다 (얼어붙는 도미노 버그 방지).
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
                if torso_tilt_deg > max_torso_tilt_deg:
                    pose_valid = False
                if wrist_below_hip_ratio > max_wrist_below_hip_ratio:
                    pose_valid = False

            if box is not None:
                bx1, by1, bx2, by2 = box
                wrist_near_feet_ratio = (wy - by1) / box_h
                if wrist_near_feet_ratio > max_wrist_near_feet_ratio:
                    pose_valid = False

            if not is_outlier_jump:
                wrist_history.append((wx, wy))
            if len(wrist_history) >= 2:
                dx_win = wrist_history[-1][0] - wrist_history[0][0]
                dy_win = wrist_history[-1][1] - wrist_history[0][1]
                direction_valid = abs(dx_win) >= min_horizontal_dominance * abs(dy_win)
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
    # 임계값 결정: 수동 지정 없으면 이 영상 데이터로 자동(적응형) 계산
    # ------------------------------------------------------------------
    if speed_thres is not None:
        thres_used = speed_thres
        if verbose:
            print(f"[정보] speed-thres 수동 지정: {thres_used:.4f}")
    else:
        thres_used = compute_adaptive_threshold(
            speed_pool_for_threshold, k=adaptive_k, floor=adaptive_floor, ceiling=adaptive_ceiling,
            trim_ratio=adaptive_trim,
        )
        if verbose:
            print(f"[정보] speed-thres 자동 계산: {thres_used:.4f}  "
                  f"(정상 프레임 {len(speed_pool_for_threshold)}개 분포 기준, adaptive-k={adaptive_k})")

    if verbose:
        print(f"[정보] min-swing-frames: {min_swing_frames} | cooldown: {cooldown_frames}프레임 "
              f"| max-plausible-speed(비율): {max_plausible_speed}")

    # ------------------------------------------------------------------
    # 2차 패스(순수 파이썬, YOLO 재실행 없음): 연속프레임+쿨다운 로직 적용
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
            if rec["speed_smoothed"] >= thres_used and rec["pose_valid"]:
                above_thres_streak += 1
            else:
                above_thres_streak = 0
            if above_thres_streak >= min_swing_frames:
                is_swing_frame = True
                swing_event = True
                swing_count += 1
                cooldown = cooldown_frames
                above_thres_streak = 0
        rec["is_swing_frame"] = is_swing_frame
        rec["swing_event"] = swing_event

    if verbose:
        print(f"[정보] 스윙 감지: {swing_count}회")

    # ------------------------------------------------------------------
    # (필요할 때만) 렌더링: 캐시된 관절 데이터 재사용, YOLO 재실행 없음
    # ------------------------------------------------------------------
    need_render = bool(save_video_path) or not no_show
    if need_render:
        cap2 = cv2.VideoCapture(video_path)
        writer = None
        if save_video_path:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(save_video_path, fourcc, fps, (width, height))
            if verbose:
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
                    if ca >= kp_conf_thres and cb >= kp_conf_thres and pa[0] > 0 and pb[0] > 0:
                        cv2.line(frame, (int(pa[0]), int(pa[1])), (int(pb[0]), int(pb[1])), (200, 200, 200), 2)

            if rec["box"] is not None:
                x1, y1, x2, y2 = map(int, rec["box"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (100, 100, 100), 1)

            if rec["wrist"] is not None:
                wx, wy = rec["wrist"]
                if debug_pose:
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
                        f"speed {rec['speed_smoothed']*100:.1f}% (thres {thres_used*100:.1f}%) | "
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
                swing_text_remaining = swing_text_hold_frames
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
            if not no_show:
                cv2.imshow("detect_swing_pose", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break

            idx += 1

        cap2.release()
        if writer is not None:
            writer.release()
        if not no_show:
            cv2.destroyAllWindows()

    # ------------------------------------------------------------------
    # CSV 저장 + 반환값 구성
    # ------------------------------------------------------------------
    frame_results = {}
    if save_csv_path:
        rows = [("frame", "speed_ratio", "speed_smoothed_ratio", "speed_thres_used",
                  "pose_valid", "is_outlier_jump", "is_swing_frame", "swing_event")]
        for i, rec in enumerate(records):
            rows.append((i, round(rec["speed_ratio"], 4), round(rec["speed_smoothed"], 4),
                         round(thres_used, 4), rec["pose_valid"], rec["is_outlier_jump"],
                         rec["is_swing_frame"], rec["swing_event"]))
        with open(save_csv_path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(",".join("" if v is None else str(v) for v in row) + "\n")
        if verbose:
            print(f"[정보] CSV 저장: {save_csv_path}")

    for i, rec in enumerate(records):
        frame_results[i] = {
            "is_swing_frame": rec["is_swing_frame"],
            "swing_event": rec["swing_event"],
            "speed_smoothed_ratio": round(rec["speed_smoothed"], 4),
            "pose_valid": rec["pose_valid"],
            "is_outlier_jump": rec["is_outlier_jump"],
        }

    if verbose:
        print(f"[결과] 총 프레임 {total_frames} / 스윙 감지 {swing_count}회 / 사용된 speed_thres {thres_used:.4f}")

    return frame_results


def main():
    args = parse_args()

    save_video_path = args.save_video
    if save_video_path and not os.path.isabs(save_video_path):
        save_video_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), save_video_path)

    csv_path = args.save_csv
    if csv_path is None:
        base = os.path.splitext(os.path.basename(args.video))[0]
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"{base}_swing.csv")
    elif not os.path.isabs(csv_path):
        csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), csv_path)

    print("[정보] 재생 중 'q' 또는 ESC 로 종료")

    run_swing_detection(
        args.video,
        model_path=args.model,
        roi_str=args.roi,
        conf_thres=args.conf_thres,
        imgsz=args.imgsz,
        kp_conf_thres=args.kp_conf_thres,
        smooth_window=args.smooth_window,
        speed_thres=args.speed_thres,
        adaptive_k=args.adaptive_k,
        adaptive_floor=args.adaptive_floor,
        adaptive_ceiling=args.adaptive_ceiling,
        adaptive_trim=args.adaptive_trim,
        min_swing_frames=args.min_swing_frames,
        cooldown_frames=args.cooldown_frames,
        swing_text_hold_frames=args.swing_text_hold_frames,
        max_torso_tilt_deg=args.max_torso_tilt_deg,
        max_wrist_below_hip_ratio=args.max_wrist_below_hip_ratio,
        max_wrist_near_feet_ratio=args.max_wrist_near_feet_ratio,
        direction_window=args.direction_window,
        min_horizontal_dominance=args.min_horizontal_dominance,
        max_plausible_speed=args.max_plausible_speed,
        wrist_switch_margin=args.wrist_switch_margin,
        save_video_path=save_video_path,
        save_csv_path=csv_path,
        no_show=args.no_show,
        debug_pose=args.debug_pose,
        verbose=True,
    )

    print(
        "\n[안내] 스윙이 너무 안 잡히거나 너무 많이 잡히면:\n"
        "  - 기본은 이 영상 데이터로 자동 계산된 speed_thres를 씁니다 (위 출력값 확인).\n"
        "  - 너무 안 잡히면 --adaptive-k 를 낮춰보세요 (예: 5.0 -> 2.0~3.5).\n"
        "  - 너무 잘 잡히면(오탐) --adaptive-k 를 높여보세요 (예: 5.0 -> 7.0).\n"
        "  - 특정 값으로 고정하고 싶으면 --speed-thres 를 직접 지정하세요.\n"
        "  - CSV의 is_outlier_jump 컬럼이 True인 행이 많으면 --max-plausible-speed 를 낮춰보세요.\n"
        "  - 공 줍기 등이 계속 스윙으로 잡히면 --max-wrist-near-feet-ratio 를 낮춰보세요.\n"
        "  - 오탐(사람이 아닌데 잡힘, 관중 등)이 많으면 --roi 로 타자 영역만 지정하세요.\n"
        "  - --debug-pose 를 켜고 저장된 영상을 보면서 실제 speed% 와 thres% 를 비교하면 감이 잡힙니다.\n"
    )


if __name__ == "__main__":
    main()
