"""
스트라이크/볼 판정 (Ball Tracking + Zone Crossing Judge)
- video_auto_strike_zone.py의 StrikeZoneEstimator(타자 인식 + 존 고정/잠금)를 그대로 가져와 쓴다.
- [수정] 공 추적은 더 이상 배경 차분(MOG2)을 쓰지 않는다. 손으로 들고 찍은 영상은
  카메라가 매 프레임 미세하게 흔들려서, 배경 차분이 화면 전체(의자, 바닥 타일 등)를
  "움직이는 물체"로 잘못 잡아내는 문제가 있었다. 대신 공이 흰색/거의 흰색인 점을
  이용해 **색상(밝기 높고 채도 낮은 흰색 영역) 기반**으로 프레임 하나하나에서 독립적으로
  탐지한다 — 프레임 간 차이를 안 보므로 손떨림에 영향을 받지 않는다.
- 원형 컨투어 필터(반경/원형도)로 후보를 좁힌 뒤, 공이 화면에서 사라지는(포수 미트 도달)
  순간의 좌표를 존 박스와 비교해 스트라이크/볼을 판정한다.
- 3스트라이크 = 삼진 아웃, 4볼 = 볼넷. 카운트는 화면 우상단에 계속 표시된다.

** hit / foul / strike / ball 판정 우선순위 **
공 추적이 끊길 때(포수 미트 도달 등) 아래 순서로 판정한다.
  1순위: contact_detected(배트에 맞음)
         → 트랙 마지막 위치가 화면 가장자리 근처면 HIT(인플레이로 간주),
           아니면(화면 안에서 사라짐) FOUL
  2순위: 안 맞았지만 스윙(pitch_swing_detected)이 있었음 → STRIKE (헛스윙, 존 안/밖 상관없음)
  3순위: 스윙 안 했지만 pitch_crossed_zone(공이 스트존을 한 번이라도 지나감) → STRIKE (루킹)
  4순위: 셋 다 아니면(스윙 안 함 + 존 밖) → BALL
contact_detected는 두 가지 신호 중 하나라도 있으면 True가 된다.
  (a) 공과 "배트 끝(추정 위치)" 사이 거리가 아주 가까워짐 (핵심 신호)
  (b) 공 자신의 궤적이 급격히 꺾임 (보조 신호, 배트 끝 추정이 어긋난 경우 대비)
배트 끝 위치는 video_auto_strike_zone.py의 StrikeZoneEstimator가 손목-팔꿈치 방향을
연장해서 추정한 뒤 last_bat_tip_px로 제공한다.
pitch_swing_detected는 video_auto_strike_zone.py가 손목 이동 속도로 판단하는
estimator.is_swinging 값을, 이번 투구가 끝날 때까지 누적(한 번이라도 True면 True)해서 쓴다.
HIT/FOUL 구분은 트래커가 공을 놓치기 직전(is_lost) 마지막 좌표가 화면 테두리
(frame_edge_margin_ratio) 근처인지로 판단한다 — 프레임 밖 좌표는 애초에 찍히지
않으므로, "화면 끝에서 사라졌다"는 사실 자체를 프레임 이탈의 근거로 삼는다.

** 카메라 각도 관련 중요 참고 **
투수/중견수 뒤쪽에서 타자를 정면으로 보는 중계 카메라 각도에서는, 원근 때문에 타자와
실제 홈플레이트(포수 위치)가 화면상 다른 자리에 보인다. 그래서 기존처럼 "타자 몸에서
오프셋만큼 밀어서" 존을 그리면 실제 공이 지나가는 자리와 안 맞을 수 있다.
이 스크립트는 --plate-x 옵션(또는 실행 중 [ / ] 키)으로 존의 좌우(x) 중심을 화면
폭 비율(0~1)로 직접 고정할 수 있게 했다. 실행 중 디버그 표시를 보면서 초록 박스가
실제 포수 미트/홈플레이트 위치에 오도록 [ / ] 키로 맞추고, p 키로 현재 값을 확인해서
다음부터는 --plate-x 값으로 바로 넘기면 된다. 상하(y) 위치와 세로 크기는 기존처럼
타자 어깨/골반/키 비율로 자동 계산된다.

사용예시:
  python strike_ball_judge.py -i baseball1.mp4
  python strike_ball_judge.py -i baseball1.mp4 -o judged.mp4 --plate-x 0.62

주의: 공 추적(색상 기반)은 영상 화질/배경/조명에 따라 튜닝이 필요할 수 있다.
BallTrackConfig의 값들(반경/원형도/밝기/채도)을 조정해가며 맞추면 된다.
"""

import argparse
import math
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple, List

import cv2
import numpy as np

from video_auto_strike_zone import ZoneConfig, StrikeZoneEstimator, StrikeZone


# ----------------------------------------------------------------------
# 1. 공 추적기
# ----------------------------------------------------------------------
@dataclass
class BallTrackConfig:
    min_radius: int = 2
    max_radius: int = 16
    min_circularity: float = 0.45
    max_miss_frames: int = 4            # 이 프레임 수만큼 연속 놓치면 트랙 종료로 간주
    min_track_points: int = 5           # 이 개수 이상 잡혀야 '진짜 투구'로 인정 (노이즈 방지)
    min_total_travel_px: float = 40.0   # 총 이동거리가 이 값 미만이면 노이즈로 버림

    # ===== [수정] 배경 차분(MOG2) 대신 색상 기반 흰색 물체 탐지 설정 =====
    # 무엇: HSV 색공간에서 "밝기(V)가 min_brightness 이상" + "채도(S)가
    # max_saturation 이하"인 픽셀만 흰색 후보로 본다.
    # 왜: 손떨림 카메라에서는 배경 차분(프레임 간 차이 비교)이 화면 전체를
    # 노이즈로 잡아낸다. 색상 기준은 프레임 한 장만 보고 절대적으로 판단하므로
    # 카메라가 흔들려도 영향을 받지 않는다.
    min_brightness: int = 190   # V(밝기) 최소값 (0~255). 낮추면 더 어두운 흰색도 잡음(노이즈 늘 수 있음)
    max_saturation: int = 60    # S(채도) 최대값 (0~255). 높이면 살짝 색 있는 물체도 잡음(노이즈 늘 수 있음)

    # ===== [신규] 배트 끝-공 거리 기반 접촉(HIT) 판정 설정 =====
    # 무엇: 공과 배트 끝 사이의 거리가 "키(height_px) 대비 이 비율" 이내로
    # 가까워지면 실제로 배트에 맞았다고 본다.
    # 왜: 기존에는 "공 궤적이 급격히 꺾이는지"만 봐서, 노이즈로 오판하거나
    # 살짝 스친 타구를 놓치는 경우가 있었다. 배트 끝의 실제 위치와 공의
    # 거리를 직접 재는 게 훨씬 정확하다.
    # 예시: 키 400px, contact_distance_ratio 0.05 → 배트 끝에서 20px
    # 이내로 공이 오면 접촉으로 판정한다. 여기에 공 반지름만큼 여유를
    # 더 준다(공이 작은 원이라 중심 좌표만으로 재면 살짝 어긋날 수 있어서).
    contact_distance_ratio: float = 0.05

    # ===== [신규] 파울/인플레이(HIT) 구분을 위한 화면 가장자리 판정 설정 =====
    # 무엇: 공 트래커가 공을 놓치기 직전(is_lost) 마지막으로 잡은 좌표가
    # 화면 가로/세로 크기 대비 이 비율만큼 테두리에 가까우면 "화면 밖으로
    # 나갔다"고 본다.
    # 왜: 카메라에 찍히는 좌표는 태생적으로 화면 안(0~width, 0~height)
    # 범위에만 존재해서 "밖으로 나갔는지"를 좌표로 직접 알 수 없다. 대신
    # 트래킹이 끊기기 직전 위치가 테두리 근처였다면 실제로 화면을 벗어나서
    # 더 이상 안 보이게 됐을 가능성이 높다는 점을 이용한다.
    # 예시: 화면 폭 640px, frame_edge_margin_ratio 0.05 → 좌우 각 32px
    # 이내에서 마지막으로 잡혔으면 화면 밖으로 나간 것으로 판단한다.
    frame_edge_margin_ratio: float = 0.05


class BallTracker:
    """색상(밝기 높고 채도 낮은 흰색 영역) + 원형 컨투어로 움직이는 작은 흰색 공을 추적한다.
    [수정] 배경 차분(MOG2)은 카메라가 고정되어 있다고 가정하는데, 손으로 들고
    찍은 영상은 이 가정이 깨져서 화면 전체가 노이즈로 잡혀다. 색상 기반은 프레임
    하나만 보고 판단하므로 이 문제에서 자유롭다.
    """

    def __init__(self, config: BallTrackConfig):
        self.config = config
        self.trajectory: List[Tuple[int, float, float, float]] = []  # (frame_idx, x, y, radius)
        self._miss_count = 0
        self.last_candidates: List[Tuple[float, float, float, float]] = []  # [추가] 디버그용: 필터 통과한 후보
        self.last_raw_all: List[Tuple[float, float, float, float]] = []       # [추가] 디버그용: 필터링 전 원본 전부

    def reset(self):
        self.trajectory = []
        self._miss_count = 0

    def _predict_next(self) -> Optional[Tuple[float, float]]:
        if len(self.trajectory) < 2:
            return None
        (_, x1, y1, _), (_, x2, y2, _) = self.trajectory[-2], self.trajectory[-1]
        return (x2 + (x2 - x1), y2 + (y2 - y1))

    def update(self, frame_bgr, frame_idx: int) -> Optional[Tuple[float, float, float]]:
        """이번 프레임에서 공으로 추정되는 위치를 찾으면 (x, y, radius) 반환, 못 찾으면 None.
        [수정] 배경 차분 대신 색상(HSV) 기반 탐지로 바꿔다. 프레임을 HSV로 바꿔서
        "밝고(V 높음) 채도가 낮은(S 낮음)" 픽셀만 마스크로 남긴다 — 이게 이 영상의 흰색
        공을 잡아낸다. 프레임 하나만 보고 절대 기준으로 판단하므로 카메라 손떨림에
        영향을 받지 않는다.
        """
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        lower = np.array([0, 0, self.config.min_brightness], dtype=np.uint8)
        upper = np.array([180, self.config.max_saturation, 255], dtype=np.uint8)
        mask = cv2.inRange(hsv, lower, upper)
        # 노이즈 제거: 작은 점 지우고(OPEN), 공 내부에 낚은 작은 구멍 메우기(CLOSE)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        raw_all = []  # [추가] 필터링 전 원본 컴투어 전부 (디버그용)
        for c in contours:
            (x, y), radius = cv2.minEnclosingCircle(c)
            circle_area = math.pi * radius * radius
            circularity = (cv2.contourArea(c) / circle_area) if circle_area > 0 else 0
            raw_all.append((x, y, radius, circularity))
            if not (self.config.min_radius <= radius <= self.config.max_radius):
                continue
            if circle_area <= 0:
                continue
            if circularity < self.config.min_circularity:
                continue
            candidates.append((x, y, radius, circularity))

        self.last_candidates = candidates  # [추가] 필터 통과한 후보 (디버그 시각화용)
        self.last_raw_all = raw_all       # [추가] 필터링 전 원본 전부 (디버그 시각화용)

        if not candidates:
            self._miss_count += 1
            return None

        # 직전 궤적으로 다음 위치를 예측해서, 그 예측 위치에 가장 가까운 후보를 공으로 선택.
        # (배경 차분은 선수 움직임도 같이 잡아내므로, 예측 위치와 동떨어진 후보는 다른 물체일 확률이 높다)
        predicted = self._predict_next()
        if predicted is not None:
            px, py = predicted
            candidates.sort(key=lambda cand: (cand[0] - px) ** 2 + (cand[1] - py) ** 2)
        else:
            candidates.sort(key=lambda cand: -cand[3])  # 트랙 시작 시엔 원형도가 가장 높은 것

        x, y, radius, _ = candidates[0]
        self.trajectory.append((frame_idx, x, y, radius))
        self._miss_count = 0
        return (x, y, radius)

    def is_lost(self) -> bool:
        return self._miss_count > self.config.max_miss_frames and len(self.trajectory) > 0

    def is_valid_pitch(self) -> bool:
        """새/글러브 움직임 등 노이즈를 걸러내기 위한 최소 조건 검사."""
        if len(self.trajectory) < self.config.min_track_points:
            return False
        x0, y0 = self.trajectory[0][1], self.trajectory[0][2]
        x1, y1 = self.trajectory[-1][1], self.trajectory[-1][2]
        travel = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        return travel >= self.config.min_total_travel_px

    def crossing_point(self) -> Optional[Tuple[float, float]]:
        """트랙이 끊긴 시점(포수 미트 도달 등)의 존 통과 좌표 추정.
        마지막 두 지점의 속도만큼 한 스텝 더 외삽해서, 미트에 가려지기 직전
        위치를 근사한다."""
        if not self.trajectory:
            return None
        if len(self.trajectory) < 2:
            _, x, y, _ = self.trajectory[-1]
            return (x, y)
        (_, x1, y1, _), (_, x2, y2, _) = self.trajectory[-2], self.trajectory[-1]
        vx, vy = x2 - x1, y2 - y1
        return (x2 + vx, y2 + vy)

    def left_frame(self, frame_w: int, frame_h: int) -> bool:
        """[추가] 트랙이 끊기기 직전 마지막으로 잡힌 공 위치가 화면 가장자리에
        가까운지로 "공이 화면 밖으로 나갔는지"를 판단한다. HIT(화면 밖으로 나간
        진짜 타구)과 FOUL(화면 안에서 사라짐)을 구분하는 데 쓰인다.
        가장자리 기준(margin)은 BallTrackConfig.frame_edge_margin_ratio."""
        if not self.trajectory:
            return False
        _, x, y, _ = self.trajectory[-1]
        margin_x = frame_w * self.config.frame_edge_margin_ratio
        margin_y = frame_h * self.config.frame_edge_margin_ratio
        return (x <= margin_x or x >= frame_w - margin_x
                or y <= margin_y or y >= frame_h - margin_y)

    def direction_changed_sharply(self, angle_threshold_deg: float = 60.0) -> bool:
        """[추가] 방금 받은 최근 이동이 그 전 이동과 비교해 급격히(각도 기준
        angle_threshold_deg 이상) 꾺였는지 판단한다. 배트에 맞으면 공의 진행 방향이
        순간적으로 급격히 꾺이는 물리적 특징을 이용한 접촉(contact) 감지용.
        [주의] 이 방식은 보조 신호다. 주 신호는 강한 배트-끝 거리 기반
        판정(main()의 contact_distance_ratio 체크)이고, 이 메소드는 배트끝
        위치 추정이 부정확한 경우를 대비한 백업이다."""
        if len(self.trajectory) < 3:
            return False
        (_, x1, y1, _), (_, x2, y2, _), (_, x3, y3, _) = self.trajectory[-3], self.trajectory[-2], self.trajectory[-1]
        v1x, v1y = x2 - x1, y2 - y1
        v2x, v2y = x3 - x2, y3 - y2
        n1 = math.hypot(v1x, v1y)
        n2 = math.hypot(v2x, v2y)
        if n1 < 1.5 or n2 < 1.5:  # 거의 안 움직이는 노이즈는 제외
            return False
        cos_ang = (v1x * v2x + v1y * v2y) / (n1 * n2)
        cos_ang = max(-1.0, min(1.0, cos_ang))
        angle = math.degrees(math.acos(cos_ang))
        return angle >= angle_threshold_deg


# ----------------------------------------------------------------------
# 2. 볼/스트라이크 판정 및 카운트
# ----------------------------------------------------------------------
class PitchJudge:
    def __init__(self):
        self.balls = 0
        self.strikes = 0
        self.fouls = 0                             # [추가] 파울 누적 횟수(표시용, 카운트는 strikes에 반영)
        self.last_result: Optional[str] = None   # "STRIKE" / "BALL" / "HIT" / "FOUL"
        self.result_display_frames = 0
        self.outcome: Optional[str] = None        # "삼진 아웃" / "볼넷"

    def judge(self, point: Tuple[float, float], zone: Optional[StrikeZone]) -> str:
        x, y = point
        if zone is not None and zone.left <= x <= zone.right and zone.top <= y <= zone.bottom:
            result = "STRIKE"
        else:
            result = "BALL"
        self._apply(result)
        return result

    def force(self, result: str):
        self._apply(result)

    def mark_contact(self):
        """[수정] 배트에 맞았고, 공이 화면 밖으로 나간 경우(=인플레이 타구로 간주).
        카운트는 안 건드리고 화면에 HIT!만 표시한다 (안타/홈런 구분은 범위 밖)."""
        self.last_result = "HIT"
        self.result_display_frames = 30
        self.outcome = None

    def mark_foul(self):
        """[추가] 배트에 맞았지만 공이 화면 밖으로 나가지 않은 경우(=파울).
        실제 야구 규칙처럼, 스트라이크가 아직 2개 미만일 때만 스트라이크를 1
        올린다. 이미 2스트라이크면 파울로는 삼진이 되지 않으므로 카운트를
        건드리지 않는다."""
        self.fouls += 1
        self.last_result = "FOUL"
        self.result_display_frames = 30
        self.outcome = None
        if self.strikes < 2:
            self.strikes += 1

    def _apply(self, result: str):
        self.last_result = result
        self.result_display_frames = 30
        self.outcome = None
        if result == "STRIKE":
            self.strikes += 1
            if self.strikes >= 3:
                self.outcome = "STRIKEOUT (K)"
                self.reset_count()
        else:
            self.balls += 1
            if self.balls >= 4:
                self.outcome = "WALK (BB)"
                self.reset_count()

    def reset_count(self):
        self.balls = 0
        self.strikes = 0

    def tick(self):
        if self.result_display_frames > 0:
            self.result_display_frames -= 1


# ----------------------------------------------------------------------
# 3. 메인 루프
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Strike/Ball Judge using MediaPipe Pose + Ball Tracking")
    parser.add_argument("-i", "--input", type=str, default=None, help="입력 비디오 파일 경로 (미입력 시 웹캠 0번)")
    parser.add_argument("-o", "--output", type=str, default=None, help="결과를 저장할 동영상 경로")
    parser.add_argument("--plate-x", type=float, default=None,
                         help="존 좌우 중심을 화면 폭 비율(0~1)로 고정. 미지정 시 기존 타자 오프셋 방식 사용")
    args = parser.parse_args()

    config = ZoneConfig()
    estimator = StrikeZoneEstimator(config)
    ball_cfg = BallTrackConfig()
    tracker = BallTracker(ball_cfg)
    judge = PitchJudge()

    plate_x_ratio: Optional[float] = args.plate_x

    is_file = False
    if args.input:
        if not os.path.exists(args.input):
            print(f"오류: '{args.input}' 파일을 찾을 수 없습니다.")
            return
        cap = cv2.VideoCapture(args.input)
        is_file = True
    else:
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    writer = None
    if args.output:
        fps_in = cap.get(cv2.CAP_PROP_FPS)
        fps_out = fps_in if (fps_in and fps_in > 0) else 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, fps_out, (width, height))
        print(f"영상을 '{args.output}' 경로로 저장합니다.")

    prev_time = time.time()
    grace_period_frames = 15
    frames_since_last_hit = 0
    last_valid_zone: Optional[StrikeZone] = None
    debug_mode = True
    frame_idx = 0
    pitch_crossed_zone = False
    contact_detected = False
    pitch_swing_detected = False   # [추가] 이번 투구 동안 스윙(헛스윙 포함)이 있었는지

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file and not args.output:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    tracker.reset()
                    continue
                else:
                    break

            h, w, _ = frame.shape
            zone = estimator.estimate(frame)

            if zone is not None:
                last_valid_zone = zone
                frames_since_last_hit = 0
            else:
                frames_since_last_hit += 1

            display_zone = zone if zone is not None else (
                last_valid_zone if frames_since_last_hit <= grace_period_frames else None
            )

            # plate-x 고정: 실제 홈플레이트/포수 위치에 맞춰 좌우만 덮어쓴다 (세로는 그대로)
            if display_zone is not None and plate_x_ratio is not None:
                zone_w = display_zone.right - display_zone.left
                center_x = int(plate_x_ratio * w)
                display_zone = StrikeZone(
                    top=display_zone.top,
                    bottom=display_zone.bottom,
                    left=center_x - zone_w // 2,
                    right=center_x + zone_w // 2,
                )

            # [추가] 이번 투구 동안 스윙이 있었는지 계속 누적 체크한다(판정에 사용).
            # estimator.is_swinging은 video_auto_strike_zone.py가 손목 이동 속도로
            # 판단한 스윙 상태다. 공 추적 성공 여부와 무관하게 매 프레임 확인해서,
            # 한 번이라도 True였으면 이번 투구는 "스윙함"으로 기록해둔다.
            if estimator.is_swinging:
                pitch_swing_detected = True

            # ---------------- 공 추적 ----------------
            ball_pos = tracker.update(frame, frame_idx)

            # [수정] hit/strike 판정의 핵심: 공과 "배트 끝" 사이 거리가 아주
            # 가까워지면 접촉(HIT)으로 본다. 배트 끝 위치는
            # estimator.last_bat_tip_px (video_auto_strike_zone.py에서
            # 손목-팔꿈치 방향을 연장해서 계산한 값)를 그대로 쓴다.
            # 왜: 기존에는 공 궤적이 급격히 꺾이는지만 봤는데, 그건 노이즈로
            # 오판하기 쉽고 살짝 스친 타구는 놓칠 수 있었다. 배트 끝과 공의
            # 실제 거리를 재는 게 훨씬 직접적이고 정확하다.
            if ball_pos is not None and estimator.last_bat_tip_px is not None:
                bx, by, br = ball_pos
                tip_x, tip_y = estimator.last_bat_tip_px
                dist_to_tip = ((bx - tip_x) ** 2 + (by - tip_y) ** 2) ** 0.5
                height_ref = estimator.last_height_px if estimator.last_height_px else 400.0
                contact_threshold_px = ball_cfg.contact_distance_ratio * height_ref + br
                if dist_to_tip <= contact_threshold_px:
                    contact_detected = True

            # [유지] 배트 끝 위치 추정이 어긋나는 경우를 대비한 보조 신호:
            # 공의 진행 방향이 급격히 꺾이면 이것도 접촉으로 인정한다.
            if ball_pos is not None and tracker.direction_changed_sharply():
                contact_detected = True

            # 마지막 추정(외삽) 지점 딱 하나만 보고 판정하면, 공이 실제로는
            # 존을 지나갔어도 사라지는 순간의 좌표가 우연히 존 밖이면 무조건 BALL로
            # 잘못 판정된다. 그래서 공이 추적되는 동안 매 프레임 존 통과 여부를
            # 계속 누적 체크해서(pitch_crossed_zone), 트랙이 끊길 때 한 번이라도
            # 통과했으면 STRIKE로 인정한다. 단, 접촉 이후에는 더 이상 체크하지 않는다.
            if ball_pos is not None and display_zone is not None and not contact_detected:
                bx, by, _ = ball_pos
                if display_zone.left <= bx <= display_zone.right and display_zone.top <= by <= display_zone.bottom:
                    pitch_crossed_zone = True

            if tracker.is_lost():
                if tracker.is_valid_pitch():
                    # ---- 판정 우선순위 ----
                    # 1) 맞음(contact) → 화면 밖으로 나갔으면 HIT, 화면 안에 남았으면 FOUL
                    # 2) 안 맞았지만 스윙함(pitch_swing_detected) → STRIKE (헛스윙,
                    #    존 안/밖 상관없이 무조건 스트라이크 — 실제 야구 규칙과 동일)
                    # 3) 스윙 안 했지만 공이 존을 지나감(pitch_crossed_zone) → STRIKE (루킹)
                    # 4) 스윙도 안 하고 존도 벗어남 → BALL
                    if contact_detected:
                        if tracker.left_frame(w, h):
                            judge.mark_contact()   # 화면 밖으로 나감 → HIT(인플레이)
                        else:
                            judge.mark_foul()       # 화면 안에서 사라짐 → FOUL
                    elif pitch_swing_detected:
                        judge.force("STRIKE")       # 헛스윙
                    else:
                        point = tracker.crossing_point()
                        crossed = pitch_crossed_zone or (
                            point is not None and display_zone is not None
                            and display_zone.left <= point[0] <= display_zone.right
                            and display_zone.top <= point[1] <= display_zone.bottom
                        )
                        if point is not None:
                            cv2.circle(frame, (int(point[0]), int(point[1])), 6, (0, 0, 255), 2)
                        if crossed:
                            judge.force("STRIKE")   # 루킹 스트라이크
                        else:
                            judge.force("BALL")
                    # [추가] 판정 하나가 끝날 때마다 존 잠금을 푸는다. 이렇게 해야
                    # 다음 투구는 그시점 타자의 실제 자세로 새로 잠기고, 처음 투구 때
                    # 위치에 영원히 고정되지 않는다.
                    estimator.reset_lock()
                tracker.reset()
                pitch_crossed_zone = False
                contact_detected = False
                pitch_swing_detected = False

            # ---------------- 그리기 ----------------
            if display_zone is not None:
                estimator.draw(frame, display_zone, debug=debug_mode, landmarks_px=estimator.last_landmarks_px)
            else:
                cv2.putText(frame, "No batter detected", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            if ball_pos is not None:
                bx, by, br = ball_pos
                cv2.circle(frame, (int(bx), int(by)), max(3, int(br)), (0, 255, 255), 2)
            for (_, tx, ty, _) in tracker.trajectory[-15:]:
                cv2.circle(frame, (int(tx), int(ty)), 2, (0, 255, 255), -1)

            # [추가] 디버그: 파란색 = 필터링 전 모든 움직이는 덩어리, 파란색이 너무 많으면
            # 배경차분 자체가 노이즈를 많이 잡는다는 뜻. 주황색 = 이 중 반경/원형도 조건을
            # 통과한 진짜 후보들. 이 안에 실제 공이 없으면 min_radius/max_radius/circularity
            # 값을 조정해야 한다.
            if debug_mode:
                for (rx, ry, rr, _) in tracker.last_raw_all:
                    cv2.circle(frame, (int(rx), int(ry)), max(2, int(rr)), (255, 100, 0), 1)
                for (cx, cy, cr, ccirc) in tracker.last_candidates:
                    cv2.circle(frame, (int(cx), int(cy)), max(2, int(cr)), (0, 165, 255), 1)
                # [신규] 디버그: 배트 끝(추정) 위치를 자홍색 X로 표시한다.
                # 이걸 보면서 손목-팔꿈치 연장 방향이 실제 배트 방향과
                # 얼추 맞는지, bat_length_ratio를 늘리거나 줄여야 하는지
                # 눈으로 확인할 수 있다.
                if estimator.last_bat_tip_px is not None:
                    tip_x, tip_y = estimator.last_bat_tip_px
                    cv2.drawMarker(frame, (int(tip_x), int(tip_y)), (255, 0, 255),
                                   markerType=cv2.MARKER_TILTED_CROSS, markerSize=16, thickness=2)

            judge.tick()
            count_text = f"B: {judge.balls}  S: {judge.strikes}  F: {judge.fouls}"
            cv2.putText(frame, count_text, (w - 300, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

            if judge.result_display_frames > 0 and judge.last_result:
                if judge.last_result == "HIT":
                    color = (0, 255, 255)
                elif judge.last_result == "FOUL":
                    color = (255, 0, 255)
                else:
                    color = (0, 0, 255) if judge.last_result == "STRIKE" else (255, 200, 0)
                cv2.putText(frame, judge.last_result + "!", (w // 2 - 120, h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.6, color, 4)
            if judge.outcome:
                cv2.putText(frame, judge.outcome, (w // 2 - 160, h // 2 + 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 3)

            lock_text = "LOCKED" if estimator.is_locked else "tracking..."
            # [신규] 스윙 감지 상태도 같이 표시해서, 지금 잠금이 스윙 때문에
            # 걸린 건지 눈으로 바로 확인할 수 있게 한다.
            swing_text = "SWING" if estimator.is_swinging else "idle"
            # [추가] 이번 투구 동안 스윙이 한 번이라도 감지됐는지(판정에 실제로
            # 쓰이는 값)도 같이 표시한다. swing_text는 "지금 이 순간"이고,
            # 이건 "이번 투구 전체 동안 누적된" 값이라 다르다.
            pswing_text = "pSwing:ON" if pitch_swing_detected else "pSwing:off"
            plate_text = f"plateX:{plate_x_ratio:.2f}" if plate_x_ratio is not None else "plateX:auto"
            offset_text = f"offset:{config.body_offset_ratio:.2f}({'R' if config.offset_direction > 0 else 'L'})"
            ball_text = (f"r:{ball_cfg.min_radius}-{ball_cfg.max_radius} circ:{ball_cfg.min_circularity:.2f} "
                         f"V>{ball_cfg.min_brightness} S<{ball_cfg.max_saturation} "
                         f"edge:{ball_cfg.frame_edge_margin_ratio:.2f}")
            info = (f"[{lock_text}] [{swing_text}] [{pswing_text}] {plate_text} {offset_text} {ball_text}  "
                    f"[s strike][b ball][c reset][n discard][l unlock][u/j offset][i flip][r/f maxR][t/g minR]"
                    f"[y/h circ][v/x minV][w/e maxS][ [ / ] plateX][p print]")
            cv2.putText(frame, info, (20, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            if writer:
                writer.write(frame)

            cv2.imshow("Strike/Ball Judge", frame)
            delay = 25 if is_file else 1
            key = cv2.waitKey(delay) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):
                debug_mode = not debug_mode
            elif key == ord('l'):
                estimator.reset_lock()
            elif key == ord('u'):
                config.body_offset_ratio += 0.01
            elif key == ord('j'):
                config.body_offset_ratio = max(0.0, config.body_offset_ratio - 0.01)
            elif key == ord('i'):
                config.offset_direction *= -1
            elif key == ord('r'):
                ball_cfg.max_radius += 1
            elif key == ord('f'):
                ball_cfg.max_radius = max(ball_cfg.min_radius, ball_cfg.max_radius - 1)
            elif key == ord('t'):
                ball_cfg.min_radius = min(ball_cfg.max_radius, ball_cfg.min_radius + 1)
            elif key == ord('g'):
                ball_cfg.min_radius = max(1, ball_cfg.min_radius - 1)
            elif key == ord('y'):
                ball_cfg.min_circularity = min(1.0, ball_cfg.min_circularity + 0.05)
            elif key == ord('h'):
                ball_cfg.min_circularity = max(0.0, ball_cfg.min_circularity - 0.05)
            elif key == ord('v'):
                # [신규] 밝기(V) 기준을 올린다 → 더 힐 흰색만 공으로 인정(엄격해짐)
                ball_cfg.min_brightness = min(255, ball_cfg.min_brightness + 5)
            elif key == ord('x'):
                # [신규] 밝기(V) 기준을 낮추다 → 어두운 흰색도 후보에 포함(느슨해짐, 노이즈 늘 수)
                ball_cfg.min_brightness = max(0, ball_cfg.min_brightness - 5)
            elif key == ord('w'):
                # [신규] 채도(S) 상한을 올린다 → 살짝 색 있는 물체도 후보에 포함(느슨해짐, 노이즈 늘 수)
                ball_cfg.max_saturation = min(255, ball_cfg.max_saturation + 5)
            elif key == ord('e'):
                # [신규] 채도(S) 상한을 낮추다 → 순수한 흰색만 허용(엄격해짐)
                ball_cfg.max_saturation = max(0, ball_cfg.max_saturation - 5)
            elif key == ord('s'):
                judge.force("STRIKE")
            elif key == ord('b'):
                judge.force("BALL")
            elif key == ord('c'):
                judge.reset_count()
            elif key == ord('n'):
                tracker.reset()
                pitch_crossed_zone = False
                contact_detected = False
                pitch_swing_detected = False
            elif key == ord('['):
                base = plate_x_ratio if plate_x_ratio is not None else 0.5
                plate_x_ratio = max(0.0, base - 0.01)
            elif key == ord(']'):
                base = plate_x_ratio if plate_x_ratio is not None else 0.5
                plate_x_ratio = min(1.0, base + 0.01)
            elif key == ord('p'):
                print(f"plate_x_ratio={plate_x_ratio}, balls={judge.balls}, strikes={judge.strikes}, fouls={judge.fouls}")
                print(f"ball_cfg: min_radius={ball_cfg.min_radius}, max_radius={ball_cfg.max_radius}, "
                      f"min_circularity={ball_cfg.min_circularity:.2f}, "
                      f"min_brightness={ball_cfg.min_brightness}, max_saturation={ball_cfg.max_saturation}, "
                      f"contact_distance_ratio={ball_cfg.contact_distance_ratio:.3f}, "
                      f"frame_edge_margin_ratio={ball_cfg.frame_edge_margin_ratio:.3f}")

            frame_idx += 1
    finally:
        if writer:
            writer.release()
            print("영상 저장이 완료되었습니다.")
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
