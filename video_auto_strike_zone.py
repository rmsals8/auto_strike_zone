"""
자동 스트라이크 존 생성 (MediaPipe Pose 기반)
- 동영상 파일 또는 웹캠을 CLI 인자로 받아 실행합니다.
- -o / --output 옵션으로 결과 영상 저장 기능을 지원합니다.

사용예시:
  # 1. 화면 출력만 수행
  python auto_strike_zone.py -i baseball1.mp4

  # 2. 결과 영상 저장 (output.mp4로 저장)
  python auto_strike_zone.py -i baseball1.mp4 -o output.mp4
"""

import argparse
import cv2
import mediapipe as mp
import time
import os
from dataclasses import dataclass
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# 1. 설정값
# ----------------------------------------------------------------------
@dataclass
class ZoneConfig:
    width_ratio: float = 0.24
    top_adjust_ratio: float = 0.0
    knee_fallback_ratio: float = 0.37
    height_fallback_scale: float = 0.30
    min_detection_confidence: float = 0.4
    min_tracking_confidence: float = 0.4
    smoothing_alpha: float = 0.35
    body_offset_ratio: float = 0.4  # 수정: 0으로 낮추면 좌/우 타자 구분 없이 몸에 그대로 붙어버려서 다시 반영
    offset_direction: int = 1

    # [추가] 스윙 중 좌/우 랜드마크 선택이 순간적으로 뒤바뀌면서 존이
    # 몸 반대쪽으로 튀는 것을 막기 위한 여유값. 현재 선택된 쪽보다
    # 반대쪽 점수가 이 값 이상 높아야만 실제로 갈아탄다.
    side_switch_margin: float = 0.3

    # [주의] 이 두 필드는 더 이상 "잠금 트리거"로 쓰이지 않는다. 잠금은
    # 이제 스윙 감지(swing_* 필드) 기반으로 결정된다. 다른 코드에서
    # 참조할 수 있어 필드명은 그대로 남겨둔다.
    lock_enabled: bool = True
    lock_after_frames: int = 10

    # [추가] 이 프레임 수 이상 타자가 인식되지 않으면(새 타자로 간주)
    # 잠금을 풀고 다음 안정 구간에서 다시 잠근다.
    relock_after_miss_frames: int = 45

    # [추가] 잠긴 후, 새로 감지된 위치가 잠금 위치에서 키(H) 대비 이
    # 비율보다 멀면 다른 사람(투수/포수 등)으로 보고 무시한다.
    outlier_jump_ratio: float = 0.35

    # [추가] 잠긴 상태에서 다른 위치(투수/포수 등)가 이 프레임 수만큼
    # 계속 잡히면 타자가 자리를 옮긴 것으로 보고 잠금을 풀고 다시
    # 추적을 시작한다.
    relock_after_outlier_frames: int = 60

    # ===== [신규] 스윙 감지 기반 잠금/해제 설정 =====
    # 무엇: 손목이 "키(H) 대비 이 비율" 이상으로 한 프레임 만에 움직이면
    # "빠르게 움직인다(=스윙 중)"고 본다.
    # 왜: 존 생성 직후엔 계속 타자를 따라가다가, 실제로 배트를 휘두르려고
    # 할 때만 그 순간의 존을 고정하고, 스윙이 끝나면 다시 타자를 따라가게
    # 만들기 위해서다.
    # 예시: 키(height_px)가 400px인 사람 손목이 한 프레임에 20px
    # 움직이면 20/400=0.05 이므로 기본값 0.05보다 커서 "빠르게 움직였다"
    # 고 판단한다.
    #
    # [원복] 한때 0.08/3으로 올렸었는데, 이 값은 judge_pitches_from_csv.py의
    # had_swing()에서 detect_swing_pose.py의 오프라인 판정과 OR로 묶여
    # "둘 중 하나만 스윙으로 잡아도 인정"하는 안전판 역할을 한다. 여기까지
    # 같이 올리면 실제로 배트에 맞은 스윙마저 두 판정 모두에서 놓쳐서
    # (스윙 없음 판정 -> 접촉 검사 자체를 안 함 -> 단순 존 이탈로 BALL 오판)
    # 하는 경우가 생겨서(baseball10/11에서 실제 관찰됨) 원래 값으로 되돌렸다.
    # 준비 동작 오탐 방지는 detect_swing_pose.py 쪽(adaptive-k 등)에서 처리한다.
    swing_speed_ratio_threshold: float = 0.05

    # [신규] "빠르게 움직인다"는 판정이 이 프레임 수만큼 연속으로 나와야
    # 진짜 스윙 시작으로 확정한다 (손이 잠깐 튄 것과 진짜 스윙 구분용).
    swing_confirm_frames: int = 2

    # [신규] 스윙이 끝났다고 확정하려면 "느리게 움직인다"는 판정이 이
    # 프레임 수만큼 연속으로 나와야 한다 (스윙 도중 순간적으로 느려지는
    # 구간 때문에 존이 너무 빨리 풀리는 것을 막기 위함).
    swing_end_confirm_frames: int = 4

    # [신규] 배트 끝(타격점) 위치를 손목-팔꿈치 방향으로 연장해서 추정할 때,
    # 얼마나 멀리 연장할지를 키(H) 대비 비율로 정한다. hit/strike 판정과
    # strike_ball_judge.py의 접촉(contact) 감지에서 사용한다.
    # 예시: 키 400px, bat_length_ratio 0.5 → 손목에서 200px 더 나간 곳을
    # 배트 끝으로 본다.
    bat_length_ratio: float = 0.5


@dataclass
class StrikeZone:
    top: int
    bottom: int
    left: int
    right: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return (self.left, self.top, self.right, self.bottom)


# ----------------------------------------------------------------------
# 2. 스트라이크 존 계산기
# ----------------------------------------------------------------------
class StrikeZoneEstimator:
    def __init__(self, config: ZoneConfig):
        self.config = config
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            model_complexity=0,
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._smoothed_zone: Optional[StrikeZone] = None
        self.last_landmarks_px: Optional[dict] = None
        self._current_side: Optional[str] = None
        self._valid_streak: int = 0
        self._miss_streak: int = 0
        self._outlier_streak: int = 0
        self._locked_zone: Optional[StrikeZone] = None
        self._locked_center: Optional[Tuple[float, float]] = None

        # ===== [신규] 배트/스윙 추적용 상태 =====
        # 무엇: 손목·팔꿈치·배트끝 좌표와, 이번 계산에 쓴 키(height_px)를
        # 항상 최신값으로 저장해둔다.
        # 왜: strike_ball_judge.py가 공-배트 거리를 계산해서 HIT을
        # 판정하려면 이 좌표들이 필요하다. 또한 스윙 중엔 어깨/골반이
        # 가려져서 zone 계산 자체가 실패(required_ok=False)하는 경우가
        # 많으므로, 이 좌표들은 zone 계산 성공 여부와 무관하게 갱신한다.
        self.last_wrist_px: Optional[Tuple[float, float]] = None
        self.last_elbow_px: Optional[Tuple[float, float]] = None
        self.last_bat_tip_px: Optional[Tuple[float, float]] = None
        self.last_height_px: Optional[float] = None

        # [신규] 스윙 감지 상태
        self._prev_wrist_for_swing: Optional[Tuple[float, float]] = None
        self._swing_fast_streak: int = 0
        self._swing_slow_streak: int = 0
        self._is_swinging: bool = False

    @property
    def is_locked(self) -> bool:
        return self._locked_zone is not None

    @property
    def is_swinging(self) -> bool:
        # [신규] main()이나 다른 스크립트(strike_ball_judge.py)에서
        # 지금 스윙 중인지 화면에 표시하거나 로직에 쓸 때 사용한다.
        return self._is_swinging

    def reset_lock(self):
        """존 잠금을 해제하고 다음 안정 구간에서 다시 잠김. 새 타자가 들어오거나 수동으로 재설정할 때 사용."""
        self._locked_zone = None
        self._locked_center = None
        self._valid_streak = 0
        self._outlier_streak = 0
        self._current_side = None
        # [신규] 잠금을 강제로 풀 때는 스윙 판정 상태도 초기화해서
        # 다음 스윙을 처음부터 새로 감지하도록 한다.
        self._prev_wrist_for_swing = None
        self._swing_fast_streak = 0
        self._swing_slow_streak = 0
        self._is_swinging = False

    def _smooth(self, new_zone: StrikeZone) -> StrikeZone:
        if self._smoothed_zone is None:
            self._smoothed_zone = new_zone
            return new_zone

        a = self.config.smoothing_alpha
        prev = self._smoothed_zone
        smoothed = StrikeZone(
            top=int(prev.top * (1 - a) + new_zone.top * a),
            bottom=int(prev.bottom * (1 - a) + new_zone.bottom * a),
            left=int(prev.left * (1 - a) + new_zone.left * a),
            right=int(prev.right * (1 - a) + new_zone.right * a),
        )
        self._smoothed_zone = smoothed
        return smoothed

    def _update_swing_state(self, wrist_px: Tuple[float, float]) -> bool:
        """
        [신규 메소드]
        무엇을 하는가: 손목이 이전 프레임보다 얼마나 멀리 이동했는지를
        (마지막으로 알던 키 last_height_px 기준 비율로) 계산해서, 지금이
        "스윙 중"인지 판단한다.

        왜 필요한가: 존을 "일정 시간 지나면 무조건 고정"하는 대신, "실제로
        배트를 휘두르려고 할 때만" 고정하고, 그게 아니면 항상 최신 위치를
        따라가게 하기 위해서다.

        예시: 키가 400px인 사람의 손목이 한 프레임 사이에 24px
        움직였다면 24/400=0.06 이므로 기본값(0.05)보다 커서 "빠르게
        움직였다"고 판단한다. 이 판정이 swing_confirm_frames(기본 2)
        프레임 이상 연속되면 "스윙 시작"으로 확정한다.
        """
        height_ref = self.last_height_px
        speed_ratio = 0.0

        if self._prev_wrist_for_swing is not None and height_ref and height_ref > 0:
            dx = wrist_px[0] - self._prev_wrist_for_swing[0]
            dy = wrist_px[1] - self._prev_wrist_for_swing[1]
            dist_px = (dx * dx + dy * dy) ** 0.5
            speed_ratio = dist_px / height_ref

        self._prev_wrist_for_swing = wrist_px

        if speed_ratio >= self.config.swing_speed_ratio_threshold:
            self._swing_fast_streak += 1
            self._swing_slow_streak = 0
        else:
            self._swing_slow_streak += 1
            self._swing_fast_streak = 0

        if not self._is_swinging and self._swing_fast_streak >= self.config.swing_confirm_frames:
            self._is_swinging = True
        elif self._is_swinging and self._swing_slow_streak >= self.config.swing_end_confirm_frames:
            self._is_swinging = False

        return self._is_swinging

    def _compute_bat_tip(self, wrist: Tuple[float, float], elbow: Tuple[float, float],
                          height_ref: Optional[float]) -> Optional[Tuple[float, float]]:
        """
        [신규 메소드]
        무엇을 하는가: 팔꿈치→손목 방향을 그대로 연장해서 "배트 끝"
        위치를 추정한다.

        왜 필요한가: hit인지 strike인지 정확히 구분하려면 "공과 배트가
        실제로 닿았는지"를 봐야 하는데, MediaPipe는 배트 좌표를 직접
        주지 않는다. 대신 손목과 팔꿈치 좌표는 주므로, 그 방향을
        배트가 뻗어나가는 방향으로 근사해서 끝점을 계산한다.

        예시: 팔꿈치가 (100, 200), 손목이 (130, 180)이면 방향은
        오른쪽 위(+30, -20)다. 이 방향을 정규화해서 키(height_ref)의
        bat_length_ratio(기본 0.5)배 만큼 손목에서 더 나간 지점을
        배트 끝으로 본다.
        """
        if height_ref is None or height_ref <= 0 or wrist is None or elbow is None:
            return None
        dx = wrist[0] - elbow[0]
        dy = wrist[1] - elbow[1]
        norm = (dx * dx + dy * dy) ** 0.5
        # [수정] 팔꿈치-손목 간 거리가 너무 짧으면(예: 준비자세처럼 손을 몸 앞으로
        # 모은 자세) 방향 벡터 자체가 노이즈에 매우 민감해져서, 조금만 좌표가 흔들려도
        # 배트 끝이 엉됱한 방향(화면 밖 등)으로 튀어나간다. 이를 막기 위해 팔꿈치-손목
        # 거리가 키(height_ref) 대비 최소 비율 이상일 때만 연장을 시도한다. 이 기준 미만이면
        # 방향을 신뢰할 수 없다고 보고 None을 반환한다(이전 프레임의 배트끝을 그대로 유지).
        min_arm_ratio = 0.06  # 키의 6% 미만이면 방향이 불안정하다고 본다
        if norm < height_ref * min_arm_ratio:
            return None
        ux, uy = dx / norm, dy / norm
        bat_len = height_ref * self.config.bat_length_ratio
        return (wrist[0] + ux * bat_len, wrist[1] + uy * bat_len)

    def estimate(self, frame_bgr) -> Optional[StrikeZone]:
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            self._miss_streak += 1
            # [신규] 사람이 안 보이면 스윙 속도 계산의 기준점(직전 손목
            # 좌표)도 같이 지워서, 다시 사람이 잡혔을 때 엉뚱하게 큰
            # 이동거리로 오인하지 않게 한다.
            self._prev_wrist_for_swing = None
            if self.config.lock_enabled and self._miss_streak > self.config.relock_after_miss_frames:
                self.reset_lock()
            return None

        self._miss_streak = 0

        lm = result.pose_landmarks.landmark
        L = self.mp_pose.PoseLandmark

        def y_px(landmark_enum) -> float:
            return lm[landmark_enum].y * h

        def x_px(landmark_enum) -> float:
            return lm[landmark_enum].x * w

        min_visibility = 0.5

        left_score = lm[L.LEFT_SHOULDER].visibility + lm[L.LEFT_HIP].visibility
        right_score = lm[L.RIGHT_SHOULDER].visibility + lm[L.RIGHT_HIP].visibility

        # [수정] 매 프레임 점수만 보고 즉시 갈아타면, 점수가 순간적으로
        # 역전될 때마다 존이 반대쪽으로 튄다. 이미 선택된 쪽이 있으면
        # 반대쪽이 margin 이상 확실히 높을 때만 갈아탄다(히스테리시스).
        if self._current_side is None:
            chosen_side = "left" if left_score >= right_score else "right"
        else:
            chosen_side = self._current_side
            margin = self.config.side_switch_margin
            if chosen_side == "left" and right_score > left_score + margin:
                chosen_side = "right"
            elif chosen_side == "right" and left_score > right_score + margin:
                chosen_side = "left"
        self._current_side = chosen_side

        if chosen_side == "left":
            shoulder_idx, hip_idx, knee_idx, ankle_idx = L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
            wrist_idx, elbow_idx = L.LEFT_WRIST, L.LEFT_ELBOW
            stance_sign = 1
        else:
            shoulder_idx, hip_idx, knee_idx, ankle_idx = L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE
            wrist_idx, elbow_idx = L.RIGHT_WRIST, L.RIGHT_ELBOW
            stance_sign = -1

        # ===== [신규] 손목/팔꿈치/배트끝/스윙 상태 갱신 =====
        # required_ok(어깨·골반 신뢰도) 검사보다 먼저 둔다. 스윙 도중엔
        # 팔이 어깨나 몸통을 가려서 required_ok가 실패하는 경우가 많은데,
        # 그런 프레임에서도 손목 추적과 스윙 감지는 끊기지 않아야 하기
        # 때문이다.
        #
        # [수정] 손목/팔꿈치 랜드마크 자체의 visibility는 그동안 전혀 검사하지
        # 않고 좌표를 그대로 썼다. MediaPipe는 손목이 몸에 가려지거나(스윙 중
        # 흔함) 프레임을 살짝 벗어나도 낮은 visibility로 추정(외삽)된 좌표를
        # 계속 내놓는데, 이걸 그대로 쓰면 (a) 화면에 그려지는 손목 점이 엉뚱한
        # 곳에 찍히고, (b) 그 좌표로 연장 계산하는 배트 끝(last_bat_tip_px)도
        # 같이 어긋나서 strike_ball_judge.py의 접촉(HIT) 판정이 실제로 맞았는데도
        # 놓치는 원인이 된다. 이제 visibility가 낮으면 이번 프레임은 마지막으로
        # 신뢰할 수 있었던 위치를 그대로 유지하고, 스윙 속도 갱신도 건너뛴다
        # (신뢰 못 할 좌표로 가짜 이동거리를 만들지 않기 위함).
        wrist_conf_ok = lm[wrist_idx].visibility >= min_visibility
        elbow_conf_ok = lm[elbow_idx].visibility >= min_visibility

        if wrist_conf_ok:
            self.last_wrist_px = (x_px(wrist_idx), y_px(wrist_idx))
        if elbow_conf_ok:
            self.last_elbow_px = (x_px(elbow_idx), y_px(elbow_idx))

        if wrist_conf_ok:
            is_swinging_now = self._update_swing_state(self.last_wrist_px)
        else:
            is_swinging_now = self._is_swinging
        # 아직 이번 프레임의 height_px를 못 구했으므로, 일단 마지막으로
        # 알던 키(last_height_px)로 배트 끝을 근사해둔다. required_ok가
        # 통과하면 아래에서 새 height_px로 다시 정확하게 갱신한다.
        self.last_bat_tip_px = self._compute_bat_tip(self.last_wrist_px, self.last_elbow_px, self.last_height_px)

        required_ok = (
            lm[shoulder_idx].visibility >= min_visibility
            and lm[hip_idx].visibility >= min_visibility
        )
        if not required_ok:
            return None

        shoulder_x = x_px(shoulder_idx)
        shoulder_y = y_px(shoulder_idx)
        hip_x = x_px(hip_idx)
        hip_y = y_px(hip_idx)

        center_x = (shoulder_x + hip_x) / 2
        center_y = (shoulder_y + hip_y) / 2

        torso_length = ((shoulder_x - hip_x) ** 2 + (shoulder_y - hip_y) ** 2) ** 0.5

        nose_ok = lm[L.NOSE].visibility >= min_visibility
        ankle_ok = lm[ankle_idx].visibility >= min_visibility
        if nose_ok and ankle_ok:
            ankle_y = y_px(ankle_idx)
            nose_y = y_px(L.NOSE)
            height_px = (ankle_y - nose_y) * 1.15
        else:
            height_px = torso_length / self.config.height_fallback_scale

        if height_px <= 0:
            return None

        # [신규] 이번 프레임에 구한 정확한 키를 저장해두고, 배트끝 위치도
        # 이 키로 다시 정확하게 계산한다(위에서는 이전 프레임 키로 근사만
        # 했었다).
        self.last_height_px = height_px
        self.last_bat_tip_px = self._compute_bat_tip(self.last_wrist_px, self.last_elbow_px, height_px)

        # ===== [신규] 좌우 오프셋 방향(face_sign) 계산 =====
        # 무엇: 코(nose)가 몸통 중심(center_x)보다 어느 쪽에 있는지로
        # "몸이 지금 어느 쪽을 보고 있는지"를 판단한다.
        # 왜: stance_sign은 "카메라에 어느 쪽 몸이 더 잘 보이는지"일 뿐이라
        # 타자가 실제로 보는 방향(투수 쪽, 홈플레이트 앞쪽)과 다를 수
        # 있다. 좌타자든 우타자든, 카메라가 어느 쪽에서 찍든 상관없이
        # 항상 타자 앞쪽으로만 존이 이동하고 등 뒤로 넘어가지 않도록
        # 하려면 코의 좌우 위치를 기준으로 삼는 게 가장 정확하다.
        # 예시: center_x=300, nose_x=320이면 코가 오른쪽에 있으므로
        # face_sign=1(오른쪽으로 존 이동). center_x=300, nose_x=280이면
        # face_sign=-1(왼쪽으로 존 이동)이다.
        if nose_ok:
            nose_x = x_px(L.NOSE)
            face_sign = 1 if (nose_x - center_x) >= 0 else -1
        else:
            face_sign = stance_sign

        # ===== [수정] 실제 야구 규칙의 스트라이크존 정의로 상/하단을 다시 계산 =====
        # 공식 규칙: 상단 = "어깨 윗선과 벨트(유니폼 바지 윗단) 사이의 중간
        # 지점"을 지나는 수평선, 하단 = "무릎뼈 바로 아래(오금)"을 지나는 수평선이다.
        # [버그] 기존 코드는 상단을 어깨 자체로, 하단을 골반(hip)으로 잡아서 존이
        # 실제보다 훨씬 짧고(가슴~골반) 높은 위치에 그려졌다. 무릎(knee_idx)이 보이면
        # 그대로 쓰고, 가려져서 안 보이면 기존에 만들어두고 안 쓰이던
        # knee_fallback_ratio로 골반에서 키 비율만큼 내려간 위치로 근사한다.
        mid_shoulder_hip_y = (shoulder_y + hip_y) / 2
        zone_top = mid_shoulder_hip_y + height_px * self.config.top_adjust_ratio

        knee_ok = lm[knee_idx].visibility >= min_visibility
        if knee_ok:
            zone_bottom = y_px(knee_idx)
        else:
            zone_bottom = hip_y + height_px * self.config.knee_fallback_ratio

        if zone_top >= zone_bottom:
            return None

        zone_w = height_px * self.config.width_ratio
        # [수정] stance_sign 대신 face_sign을 사용해서, 좌타자/우타자
        # 어느 쪽이든 존이 타자 앞쪽(투수 쪽)으로만 밀리도록 한다.
        zone_center_x = center_x + height_px * self.config.body_offset_ratio * self.config.offset_direction * face_sign
        zone_center_y = (zone_top + zone_bottom) / 2

        # [추가] 카메라 각도/거리에 따라 offset이 실제보다 너무 크게 계산되면 존이
        # 화면 밖으로 난가서 그 상태로 잠김(lock)될 수 있다. 화면 안에 강제로
        # 가두는다(clamp). 이렇게 해도 offset 값 자체가 부적절하면 존 위치가
        # 여전히 이상할 수 있으니, 근본적으로는 body_offset_ratio나
        # --plate-x 로 캐리브레이션이 필요하다.
        half_w = zone_w / 2
        zone_center_x = max(half_w, min(w - half_w, zone_center_x))

        left = int(zone_center_x - zone_w / 2)
        right = int(zone_center_x + zone_w / 2)
        top = int(max(0, zone_top))
        bottom = int(min(h, zone_bottom))

        self.last_landmarks_px = {
            "shoulder": (shoulder_x, shoulder_y),
            "hip": (hip_x, hip_y),
            "center": (center_x, center_y),
            "zone_center": (zone_center_x, zone_center_y),
        }

        raw_zone = StrikeZone(
            top=top,
            bottom=bottom,
            left=left,
            right=right,
        )
        raw_center = (zone_center_x, zone_center_y)

        smoothed = self._smooth(raw_zone)

        # ---------------- [수정] 잠금(lock) / 아웃라이어(투수·포수) 거부 ----------------
        # 무엇: 기존에는 "일정 프레임 이상 안정되면 무조건 잠금"이었는데,
        # 이제는 "스윙 중일 때만 잠그고, 스윙이 아니면 항상 최신 위치를
        # 따라간다"로 바꿨다.
        # 왜: 존이 생성된 뒤에는 계속 타자를 따라가다가, 배트를 휘두르려고
        # 할 때만 그 순간 위치에 고정되고, 스윙이 끝나면 다시 타자를
        # 따라가야 한다고 요청했기 때문이다.
        if self.config.lock_enabled:
            if is_swinging_now:
                if self._locked_zone is None:
                    # [신규] 스윙이 막 시작된 순간 -> 지금 위치로 존을 고정한다.
                    self._locked_zone = smoothed
                    self._locked_center = raw_center
                    self._outlier_streak = 0
                    return self._locked_zone

                # 이미 잠긴 상태에서 스윙이 계속되는 중 -> 다른 사람
                # (투수/포수 등)을 잘못 잡은 건 아닌지만 확인한다.
                dist = ((raw_center[0] - self._locked_center[0]) ** 2
                        + (raw_center[1] - self._locked_center[1]) ** 2) ** 0.5
                if dist > self.config.outlier_jump_ratio * height_px:
                    self._outlier_streak += 1
                    if self._outlier_streak > self.config.relock_after_outlier_frames:
                        # 계속 다른 위치가 잡히면 다른 사람으로 보고 이
                        # 위치로 다시 잠금을 건다.
                        self._locked_zone = smoothed
                        self._locked_center = raw_center
                        self._outlier_streak = 0
                    else:
                        return self._locked_zone
                else:
                    self._outlier_streak = 0
                return self._locked_zone
            else:
                # [신규] 스윙 중이 아니면 잠금을 즉시 해제하고 최신 위치를
                # 그대로 따라간다.
                self._locked_zone = None
                self._locked_center = None
                self._outlier_streak = 0
                self._valid_streak = 0
                return smoothed
        else:
            return smoothed

    def draw(self, frame_bgr, zone: StrikeZone, debug: bool = False, landmarks_px: Optional[dict] = None):
        cv2.rectangle(
            frame_bgr,
            (zone.left, zone.top),
            (zone.right, zone.bottom),
            color=(0, 255, 0),
            thickness=2,
        )
        cv2.putText(
            frame_bgr, "STRIKE ZONE", (zone.left, zone.top - 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2,
        )
        if debug and landmarks_px:
            def dot(pt, color, label):
                cv2.circle(frame_bgr, (int(pt[0]), int(pt[1])), 6, color, -1)
                cv2.putText(frame_bgr, label, (int(pt[0]) + 8, int(pt[1]) + 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            dot(landmarks_px["shoulder"], (0, 255, 255), "shoulder")
            dot(landmarks_px["hip"], (255, 255, 0), "hip")
            dot(landmarks_px["center"], (255, 255, 255), "C")
            dot(landmarks_px["zone_center"], (255, 0, 255), "zone_c")

    def close(self):
        self.pose.close()


# ----------------------------------------------------------------------
# 3. 메인 루프 (인자 처리 및 영상 저장 기능 포함)
# ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="Auto Strike Zone Generator using MediaPipe Pose")
    parser.add_argument(
        "-i", "--input",
        type=str,
        default=None,
        help="입력 비디오 파일 경로 (미입력 시 기본 웹캠 0번 사용)"
    )
    parser.add_argument(
        "-o", "--output",
        type=str,
        default=None,
        help="결과를 저장할 동영상 파일 경로 (예: output.mp4)"
    )
    args = parser.parse_args()

    config = ZoneConfig()
    estimator = StrikeZoneEstimator(config)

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

    # 영상 저장을 위한 VideoWriter 설정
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

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                if is_file and not args.output:
                    # 저장 모드가 아닐 때만 무한 반복 재생
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                else:
                    break

            zone = estimator.estimate(frame)

            if zone is not None:
                last_valid_zone = zone
                frames_since_last_hit = 0
            else:
                frames_since_last_hit += 1

            display_zone = zone if zone is not None else (
                last_valid_zone if frames_since_last_hit <= grace_period_frames else None
            )

            if display_zone is not None:
                estimator.draw(frame, display_zone, debug=debug_mode, landmarks_px=estimator.last_landmarks_px)
            else:
                cv2.putText(
                    frame, "No batter detected", (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2,
                )

            lock_text = "LOCKED" if estimator.is_locked else "tracking..."
            # [신규] 스윙 감지 상태도 화면에 같이 표시한다.
            swing_text = "SWING" if estimator.is_swinging else "idle"
            info = (f"W:{config.width_ratio:.2f} TopAdj:{config.top_adjust_ratio:.2f} "
                    f"Offset:{config.body_offset_ratio:.2f}({'R' if config.offset_direction > 0 else 'L'})  [{lock_text}] [{swing_text}]  "
                    f"[r/f width][y/h top][u/j offset][i flip][l unlock][space debug]")
            cv2.putText(frame, info, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2,
            )

            # 프레임 저장
            if writer:
                writer.write(frame)

            cv2.imshow("Auto Strike Zone", frame)

            delay = 25 if is_file else 1
            key = cv2.waitKey(delay) & 0xFF

            if key == ord('q'):
                break
            elif key == ord(' '):
                debug_mode = not debug_mode
            elif key == ord('r'):
                config.width_ratio += 0.01
            elif key == ord('f'):
                config.width_ratio = max(0.05, config.width_ratio - 0.01)
            elif key == ord('y'):
                config.top_adjust_ratio += 0.01
            elif key == ord('h'):
                config.top_adjust_ratio -= 0.01
            elif key == ord('u'):
                config.body_offset_ratio += 0.01
            elif key == ord('j'):
                config.body_offset_ratio = max(0.0, config.body_offset_ratio - 0.01)
            elif key == ord('i'):
                config.offset_direction *= -1
            elif key == ord('l'):
                estimator.reset_lock()
    finally:
        if writer:
            writer.release()
            print("영상 저장이 완료되었습니다.")
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
