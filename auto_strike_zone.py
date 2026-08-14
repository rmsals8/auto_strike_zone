"""
자동 스트라이크 존 생성 (MediaPipe Pose 기반)
- 타자가 카메라 앞에 서면 관절(어깨/골반/무릎)을 인식해
  키 높낮이와 무관하게 실시간으로 스트라이크 존 박스를 계산/시각화한다.

가슴~무릎 기준 (원래 야구 규정과 비슷하게, 키 비율로 자동 스케일링):
  - Zone 상단 = 어깨중심과 골반중심의 중간점 (가슴/명치 높이) + top_adjust_ratio로 미세 조정
  - Zone 하단 = 무릎(knee) 중심 y좌표 (안 보이면 상단 + H*knee_fallback_ratio 로 근사)
  - Zone 가로 = H * width_ratio(기본 0.24), 어깨-골반 중간 x좌표에 중앙 정렬
  - 키 H는 코~발목 거리로 추정 (안 보이면 몸통길이/0.30 으로 근사)
  * H로 사이즈가 스케일링되므로 120cm 아이든 180cm 성인이든 같은 비율로 적용됩니다.

실행 환경: Windows / Raspberry Pi 5, Python 3.9+, mediapipe, opencv-python
설치: pip install -r requirements.txt
실행: python auto_strike_zone.py
"""

import cv2
import mediapipe as mp
import time
from dataclasses import dataclass
from typing import Optional, Tuple


# ----------------------------------------------------------------------
# 1. 설정값 (설치 환경에 맞게 캘리브레이션 필요)
# ----------------------------------------------------------------------
@dataclass
class ZoneConfig:
    # 키(H) 대비 Zone 가로 비율. 실측하며 0.20~0.28 범위에서 조정 가능.
    width_ratio: float = 0.24

    # 상단(가슴/명치) 위치를 위아래로 미세 조정 (키 대비 비율). +면 아래로, -면 위로.
    top_adjust_ratio: float = 0.0

    # 무릎 랜드마크가 안 보일 때 쓰는 대체 계산: 하단 = 상단 + H * knee_fallback_ratio
    knee_fallback_ratio: float = 0.37

    # 코~발목 랜드마크가 안 보일 때 쓰는 대체 계산: 키 ≈ 몸통길이(T) / height_fallback_scale
    height_fallback_scale: float = 0.30

    # 관절 인식 신뢰도 임계값
    # [수정] 0.6은 스윙 중 블러/팔이 몸을 가리는 상황에서 너무 엄격해서
    # 아예 포즈 자체를 못 찾는 경우가 많았다. 문턱을 낮춰서 애매해도
    # 일단 좌표를 내놓게 한다.
    min_detection_confidence: float = 0.4
    min_tracking_confidence: float = 0.4

    # 박스가 급격히 흔들리는 것을 막기 위한 스무딩 계수 (0~1, 클수록 반응 빠름)
    smoothing_alpha: float = 0.35

    # [추가] 실제 스트라이크 존은 홈플레이트 위 공간이지 타자 몸통이 아니다.
    # 그래서 몸 중심(center_x)에서 이 비율(키 H 대비)만큼 옷으로
    # 밀어서 박스를 그린다. 값이 클수록 몸에서 더 멀리 떨어진다.
    # [수정] 0.15는 너무 가까워서 몸에 거의 붙어 보였다. 기본값을 0.5로 놓을.
    body_offset_ratio: float = 0.4

    # 밀어내는 방향. +1이면 오른쪽, -1이면 왼쪽. 카메라 각도(타자가
    # 이대 서는 방향)에 따라 'i' 키로 토글해서 맞추면 된다.
    offset_direction: int = 1

    # [추가] 좌/우 어느 쪽 랜드마크를 쓸지 정할 때, 반대쪽 점수가 이
    # margin만큼 확실히 높아야만 전환한다(히스테리시스). 너무 작으면
    # 스윙 중 미세한 점수 역전에도 존이 몸 반대편으로 순간이동한다.
    side_hysteresis_margin: float = 0.15

    # [추가] 이 프레임 수만큼 연속으로 거의 안 움직이면 그 위치에 존을
    # 잠근다(lock). 실제 스트라이크 존은 타석에 설 때 정해지고 스윙
    # 중엔 고정이어야 하므로, 일단 잠기면 스윙 중 재계산하지 않는다.
    # [주의] 이 필드는 더 이상 잠금 트리거로 쓰이지 않는다(스윙 감지
    # 기반으로 교체됨). 다른 코드에서 참조할 수 있어 필드명은 남겨둔다.
    lock_after_stable_frames: int = 12

    # [추가] 프레임 간 중심 이동량이 키(H) 대비 이 비율 이하면 '안정'으로
    # 간주해 lock_after_stable_frames 카운트를 올린다.
    # [주의] 위와 같은 이유로 더 이상 잠금 판단에 직접 쓰이지 않는다.
    lock_move_threshold_ratio: float = 0.04

    # [추가] 잠긴 후, 새로 감지된 위치가 잠금 위치에서 키(H) 대비 이
    # 비율보다 멀면 다른 사람(주로 포수)으로 보고 무시한다.
    outlier_jump_ratio: float = 0.35

    # [추가] 잠긴 상태에서 이 프레임 수만큼 연속으로 사람 자체가 안 잡히면
    # 타자가 나간 것으로 보고 잠금을 해제한다.
    unlock_after_miss_frames: int = 20

    # [추가] 잠긴 상태에서 다른 위치(포수 등)가 이 프레임 수만큼 계속
    # 잡히면, 타자가 자리를 옮긴 것으로 보고 잠금을 풀고 그 위치로
    # 다시 추적을 시작한다.
    unlock_after_outlier_frames: int = 45

    # [추가] 화면에서 "타자가 서는 자리"로 인정할 가로 범위(반폭, 픽셀).
    # 카메라 앞에 포수/관중이 같이 잡히는 환경이면, 실제 타자만 서 있을 때
    # 'k' 키로 현재 위치를 이 범위의 중심으로 저장해두면, 그 범위 밖 사람은
    # 처음부터 무시한다(ROI 미설정 시에는 제한 없이 동작).
    roi_half_width_px: float = 180.0

    # ===== [신규] 스윙 감지 기반 잠금/해제 설정 =====
    # 무엇: 손목이 "키(H) 대비 이 비율" 이상으로 한 프레임 만에 움직이면
    # "빠르게 움직인다(=스윙 중)"고 본다.
    # 왜: 배트를 실제로 휘두르려고 할 때만 존을 고정하고, 그 외에는
    # 존이 타자를 계속 따라다니게 하기 위함이다.
    # 예시: 키가 500px인 사람 손목이 한 프레임에 40px 움직이면
    # 40/500=0.08 이므로 기본값 0.05보다 커서 "빠르게 움직였다"로 본다.
    swing_speed_ratio_threshold: float = 0.05

    # [신규] "빠르게 움직인다"는 판정이 이 프레임 수만큼 연속으로 나와야
    # 진짜 스윙 시작으로 확정한다(손이 잠깐 튄 것과 구분하기 위한 여유값).
    swing_confirm_frames: int = 2

    # [신규] 스윙이 끝났다고 확정하려면 "느리게 움직인다"는 판정이 이
    # 프레임 수만큼 연속으로 나와야 한다(스윙 도중 순간적으로 느려지는
    # 구간 때문에 존이 너무 빨리 풀리는 것을 막기 위함).
    swing_end_confirm_frames: int = 4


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
            model_complexity=0,  # 저사양 CPU 최적화: 가장 가벼운 모델
            min_detection_confidence=config.min_detection_confidence,
            min_tracking_confidence=config.min_tracking_confidence,
        )
        self._smoothed_zone: Optional[StrikeZone] = None
        self.last_landmarks_px: Optional[dict] = None

        # [추가] 손목(wrist) 좌표. 스잉(허스잉 포함) 감지는 pitch_judge.py에서
        # 이 값의 프레임간 이동 속도로 판단한다. zone 계산 성공 여부와
        # 무관하게 항상 최신값으로 갱신한다 (스잉 중엔 어깨/골반이 가려져
        # zone 계산 자체는 실패하는 경우가 많기 때문이다).
        self.last_wrist_px: Optional[Tuple[float, float]] = None

        # [추가] 잠금/히스테리시스 상태
        self._locked: bool = False
        self._lock_zone: Optional[StrikeZone] = None
        self._lock_center: Optional[Tuple[float, float]] = None
        self._stance_sign: Optional[int] = None
        self._stable_count: int = 0
        self._miss_streak: int = 0
        self._outlier_streak: int = 0
        self._prev_raw_center: Optional[Tuple[float, float]] = None

        # [추가] 타자 자리(ROI) 중심 x좌표. None이면 제한 없음.
        self._roi_center_x: Optional[float] = None

        # ===== [신규] 스윙 감지용 상태 =====
        # 직전 프레임의 손목 좌표. 다음 프레임과 비교해서 손목이 얼마나
        # 빨리 움직였는지 계산하는 데 쓴다.
        self._prev_wrist_for_swing: Optional[Tuple[float, float]] = None
        # 손목 이동 속도를 픽셀->비율로 환산할 때 쓸 "가장 최근에 계산에
        # 성공한 키(height_px)". 스윙 중엔 어깨/골반이 가려져 height_px
        # 자체를 못 구하는 경우가 많아서, 마지막으로 알던 값을 이어 쓴다.
        self._last_known_height_px: Optional[float] = None
        # "빠르게 움직인다"/"느리게 움직인다"가 몇 프레임 연속인지 세는 카운터
        self._swing_fast_streak: int = 0
        self._swing_slow_streak: int = 0
        # 지금 스윙 중인지 여부. True일 때만 존을 고정한다.
        self._is_swinging: bool = False

    @property
    def is_locked(self) -> bool:
        return self._locked

    @property
    def is_swinging(self) -> bool:
        # [신규] main()에서 화면에 스윙 상태를 표시할 때 사용한다.
        return self._is_swinging

    @property
    def has_roi(self) -> bool:
        return self._roi_center_x is not None

    def set_roi_center(self, center_x: float):
        """현재 위치를 '타자가 서는 자리'의 중심으로 저장한다 ('k' 키).
        이후 이 중심에서 roi_half_width_px 밖에 있는 사람은 아예 무시해서,
        포수 등 다른 사람이 존을 만드는 것을 막는다."""
        self._roi_center_x = center_x

    def clear_roi(self):
        """ROI 제한 해제 ('o' 키)."""
        self._roi_center_x = None

    def force_unlock(self):
        """수동으로 잠금 해제 (타자 교체 시 디버그용, 'l' 키)."""
        self._unlock()

    def _unlock(self):
        self._locked = False
        self._lock_zone = None
        self._lock_center = None
        self._stance_sign = None
        self._stable_count = 0
        self._outlier_streak = 0
        self._smoothed_zone = None
        self._prev_raw_center = None
        # [신규] 잠금을 강제로 풀 때는 스윙 판정 상태도 같이 초기화해서
        # 다음 스윙을 처음부터 새로 감지하도록 한다.
        self._prev_wrist_for_swing = None
        self._swing_fast_streak = 0
        self._swing_slow_streak = 0
        self._is_swinging = False

    def _miss(self) -> None:
        """이번 프레임에 유효한 타자를 못 찾았을 때 호출. miss가 오래
        지속되면(=타자가 프레임을 벗어남) 잠금을 해제한다."""
        self._miss_streak += 1
        if self._locked and self._miss_streak > self.config.unlock_after_miss_frames:
            self._unlock()
        return None

    def _smooth(self, new_zone: StrikeZone) -> StrikeZone:
        """급격한 박스 흔들림 방지를 위한 지수 이동 평균(EMA) 스무딩."""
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
        (마지막으로 알던 키 height_px 기준 비율로) 계산해서, 지금이
        "스윙 중"인지 판단한다.

        왜 필요한가: 스트라이크 존을 "일정 시간 안 움직이면 무조건 고정"
        하는 대신, "실제로 배트를 휘두르려고 할 때만" 고정하기 위해서다.
        타자가 준비 자세에서 몸을 살짝씩 움직이는 것과, 진짜 배트를
        휘두르는 동작을 구분하려면 손목이 얼마나 빨리 움직였는가를 보는
        게 가장 직접적이다.

        예시: 키(height_px)가 500px인 사람의 손목이 한 프레임 사이에
        30px 움직였다면 30/500=0.06 이므로 기본값(0.05)보다 커서
        "빠르게 움직였다"고 판단한다. 이게 swing_confirm_frames(기본 2)
        프레임 이상 연속되면 "스윙 시작"으로 확정한다.
        """
        height_ref = self._last_known_height_px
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

    def estimate(self, frame_bgr) -> Optional[StrikeZone]:
        """프레임 1장을 받아 스트라이크 존을 계산. 사람이 없으면 None 반환."""
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return self._miss()

        lm = result.pose_landmarks.landmark
        L = self.mp_pose.PoseLandmark

        def y_px(landmark_enum) -> float:
            return lm[landmark_enum].y * h

        def x_px(landmark_enum) -> float:
            return lm[landmark_enum].x * w

        min_visibility = 0.5

        # ------------------------------------------------------------------
        # [수정] 옆모습(프로필) 카메라에서는 몸에 가려진 반대쪽 어깨/골반의
        # visibility가 낮게 나오는 게 정상이다. "왼쪽+오른쪽 둘 다 보여야
        # 인식 성공"으로 하면 옆모습에서는 거의 항상 실패해서 "No batter
        # detected"가 뜬다. 그래서 왼쪽/오른쪽 중 카메라 쪽으로 더 잘
        # 보이는(visibility 합이 높은) 한쪽만 골라서 그 쪽 좌표로 계산한다.
        # ------------------------------------------------------------------
        left_score = lm[L.LEFT_SHOULDER].visibility + lm[L.LEFT_HIP].visibility
        right_score = lm[L.RIGHT_SHOULDER].visibility + lm[L.RIGHT_HIP].visibility

        # [수정] 매 프레임 단순히 점수 높은 쪽을 고르면, 스윙 중 반대쪽이
        # 살짝만 더 잘 보여도 즉시 반대쪽 랜드마크로 튀어서 존이 "몸 뒤로
        # 순간이동"하는 버그가 생긴다. 이미 잠긴 타자가 있으면 stance_sign을
        # 그대로 유지하고, 안 잠겼을 때도 margin 이상 확실히 이길 때만
        # side를 바꾼다(히스테리시스).
        if self._locked and self._stance_sign is not None:
            stance_sign = self._stance_sign
            if stance_sign == 1:
                shoulder_idx, hip_idx, knee_idx, ankle_idx = L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
            else:
                shoulder_idx, hip_idx, knee_idx, ankle_idx = L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE
        else:
            prev_sign = self._stance_sign
            margin = self.config.side_hysteresis_margin
            if prev_sign == 1 and right_score < left_score + margin:
                use_left = True
            elif prev_sign == -1 and left_score < right_score + margin:
                use_left = False
            else:
                use_left = left_score >= right_score

            if use_left:
                shoulder_idx, hip_idx, knee_idx, ankle_idx = L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
                stance_sign = 1
            else:
                shoulder_idx, hip_idx, knee_idx, ankle_idx = L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE
                stance_sign = -1
            self._stance_sign = stance_sign

        # [추가] 손목(wrist) 좌표는 required_ok 검사 전에, 즉 zone 계산 성공
        # 여부와 무관하게 먼저 기록해둔다. 스잉할 때 어깨/골반이 가려져서
        # 이 아래 required_ok가 실패해도, 손목은 따로 계속 추적되게 하기 위함이다.
        wrist_idx = L.LEFT_WRIST if stance_sign == 1 else L.RIGHT_WRIST
        self.last_wrist_px = (x_px(wrist_idx), y_px(wrist_idx))

        # [신규] 손목 좌표를 얻은 즉시 스윙 상태를 갱신한다. required_ok
        # 검사보다 먼저 두는 이유는, 스윙 도중 어깨/골반이 팔에 가려
        # required_ok가 실패하는 프레임에서도 스윙 감지는 끊기지 않게
        # 하기 위해서다.
        is_swinging_now = self._update_swing_state(self.last_wrist_px)

        # 선택된 쪽(더 잘 보이는 쪽)의 어깨/골반 신뢰도만 체크한다.
        required_ok = (
            lm[shoulder_idx].visibility >= min_visibility
            and lm[hip_idx].visibility >= min_visibility
        )
        if not required_ok:
            return self._miss()

        self._miss_streak = 0

        # 어깨/골반 (양쪽 평균 대신, 더 잘 보이는 한쪽 좌표를 그대로 사용)
        shoulder_x = x_px(shoulder_idx)
        shoulder_y = y_px(shoulder_idx)
        hip_x = x_px(hip_idx)
        hip_y = y_px(hip_idx)

        center_x = (shoulder_x + hip_x) / 2
        center_y = (shoulder_y + hip_y) / 2  # 가슴/명치 높이 (Zone 상단 기준점)

        # [추가] ROI(타자 자리)가 설정돼 있으면, 그 범위 밖 사람은 여기서 바로
        # 무시한다. 잠금(lock) 로직보다 먼저 걸러야 포수 등이 애초에 lock
        # 후보조차 되지 못한다.
        if self._roi_center_x is not None and abs(center_x - self._roi_center_x) > self.config.roi_half_width_px:
            return self._miss()

        # 몸통 길이 T (어깨-골반 거리) - 키 추정 fallback용
        torso_length = ((shoulder_x - hip_x) ** 2 + (shoulder_y - hip_y) ** 2) ** 0.5

        # 키(H) 추정: 코~발목 랜드마크가 잘 보이면 그걸로, 아니면 몸통길이로 근사
        nose_ok = lm[L.NOSE].visibility >= min_visibility
        ankle_ok = lm[ankle_idx].visibility >= min_visibility
        if nose_ok and ankle_ok:
            ankle_y = y_px(ankle_idx)
            nose_y = y_px(L.NOSE)
            height_px = (ankle_y - nose_y) * 1.15
        else:
            height_px = torso_length / self.config.height_fallback_scale

        if height_px <= 0:  # 이상치 방어
            return self._miss()

        # [신규] 이번 프레임에 구한 키를 "마지막으로 알던 키"로 저장한다.
        # 다음 프레임에서 어깨/골반이 안 보여 height_px를 못 구해도
        # 스윙 감지(_update_swing_state)는 이 값을 계속 이어 쓴다.
        self._last_known_height_px = height_px

        # ===== [신규] 좌우 오프셋 방향(face_sign) 계산 =====
        # 무엇: 코(nose)가 몸통 중심(center_x)보다 어느 쪽에 있는지로
        # "몸이 지금 어느 쪽을 보고 있는지"를 판단한다.
        # 왜: stance_sign은 "카메라에 어느 쪽 몸이 더 잘 보이는지"일 뿐,
        # "타자가 보는 방향(투수 쪽, 홈플레이트 앞쪽)"과 항상 같지는
        # 않다. 좌타자든 우타자든, 카메라가 어느 쪽에서 찍든 상관없이
        # 항상 타자 앞쪽으로만 존이 이동하고 등 뒤로 넘어가지 않게
        # 하려면 코의 좌우 위치를 기준으로 삼는 게 가장 정확하다.
        # 예시: center_x=300, nose_x=320이면 코가 오른쪽에 있으므로
        # 몸이 오른쪽을 보고 있다고 보고 face_sign=1(오른쪽으로 존
        # 이동). center_x=300, nose_x=280이면 face_sign=-1이다.
        if nose_ok:
            nose_x = x_px(L.NOSE)
            face_sign = 1 if (nose_x - center_x) >= 0 else -1
        else:
            # 코가 안 보이면 기존처럼 stance_sign으로 대체한다.
            face_sign = stance_sign

        # 상단(top): 어깨 높이에서 top_adjust_ratio만큼 미세 이동
        # [수정] 기존에는 어깨/골반 중간점(가슴/명치)을 상단으로 쓨는데,
        # 그러면 실제 어깨보다 널낮은(아래쪽) 위치에서 존이 시작해서 너무 낮았다.
        # 요청대로 어깨 높이 그대로를 상단으로 쓔다.
        zone_top = shoulder_y + height_px * self.config.top_adjust_ratio

        # 하단(bottom): 골반(hip) 높이
        # [수정] 기존에는 무릎(knee)을 쓨는데, 요청대로 골반을 하단으로 쓔다.
        zone_bottom = hip_y

        if zone_top >= zone_bottom:  # 이상치 방어
            return self._miss()

        zone_w = height_px * self.config.width_ratio
        # [수정] 몸 중심에 그대로 겹치게 하지 않고, 실제 홈플레이트처럼
        # 몸통에서 body_offset_ratio*H 만큼 옷(지정된 방향)으로 떨어뜨린
        # 위치에 박스를 둔다. 상/하(top/bottom)는 가슴~무릎 그대로다.
        # [수정] 방향 계산에 stance_sign 대신 face_sign을 써서, 좌타자/
        # 우타자 어느 쪽이든 존이 타자 앞쪽(투수 쪽)으로만 밀리도록 한다.
        zone_center_x = center_x + height_px * self.config.body_offset_ratio * self.config.offset_direction * face_sign
        zone_center_y = (zone_top + zone_bottom) / 2

        left = int(zone_center_x - zone_w / 2)
        right = int(zone_center_x + zone_w / 2)
        top = int(zone_top)
        bottom = int(zone_bottom)

        # 디버그용: 산출에 쓴 관절 좌표를 보관 (main에서 점으로 시각화)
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

        # ---------------- [수정] 잠금(lock) / 아웃라이어 거부 ----------------
        # 무엇: 기존에는 "N프레임 이상 안 움직이면 자동 잠금"이었는데,
        # 이제는 "스윙 중일 때만 잠그고, 스윙이 아니면 항상 최신 위치를
        # 따라간다"로 바꿨다.
        # 왜: 배트를 휘두르려고 할 때만 존이 고정되고, 그 외에는 존이
        # 타자를 계속 따라다니게 하고 싶다고 했기 때문이다.
        if is_swinging_now:
            if not self._locked:
                # [신규] 스윙이 막 시작된 순간 -> 지금 위치로 존을 고정한다.
                self._locked = True
                self._lock_zone = smoothed
                self._lock_center = raw_center
                self._outlier_streak = 0
                return self._lock_zone

            # 이미 잠긴 상태에서 스윙이 계속되는 중 -> 다른 사람(포수 등)을
            # 잘못 잡은 건 아닌지만 확인한다.
            dist = ((raw_center[0] - self._lock_center[0]) ** 2
                    + (raw_center[1] - self._lock_center[1]) ** 2) ** 0.5
            if dist > self.config.outlier_jump_ratio * height_px:
                self._outlier_streak += 1
                if self._outlier_streak > self.config.unlock_after_outlier_frames:
                    self._unlock()
                    # 잠금을 풀자마자 다시 스윙 중이면 바로 이 위치로 재잠금한다.
                    self._locked = True
                    self._lock_zone = smoothed
                    self._lock_center = raw_center
                    self._outlier_streak = 0
                    self._is_swinging = True
                else:
                    return self._lock_zone
            else:
                self._outlier_streak = 0
            return self._lock_zone
        else:
            # [신규] 스윙 중이 아니면 잠금을 즉시 해제하고 최신 위치를
            # 그대로 따라간다.
            if self._locked:
                self._locked = False
                self._lock_zone = None
                self._lock_center = None
                self._outlier_streak = 0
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
            # 어깨중심(노랑), 골반중심(청), 몸통중심 C(하늘), zone중심(분홍) 점을 찍어서 왜 이 위치인지 눈으로 확인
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
# 3. 메인 루프 (카메라 입력 → 실시간 시각화)
# ----------------------------------------------------------------------
def main():
    config = ZoneConfig()
    estimator = StrikeZoneEstimator(config)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()

    # 스윈중 잠깐 인식을 놓쳐도 바로 사라지게 안 하고 마지막 존을 잠시 유지 (가막 느까임 방지)
    grace_period_frames = 15  # 약 0.5~0.7초 (FPS 기준)
    frames_since_last_hit = 0
    last_valid_zone: Optional[StrikeZone] = None

    debug_mode = True  # d 키로 토글, 관절점/수치 표시 여부

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("카메라 프레임을 읽을 수 없습니다.")
                break

            zone = estimator.estimate(frame)

            if zone is not None:
                last_valid_zone = zone
                frames_since_last_hit = 0
            else:
                frames_since_last_hit += 1

            # 감지를 못해도 가이스프레임 이내면 마지막 존을 계속 보여준다 (스윈 모션블러 대책)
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

            # 현재 비율 값 화면에 표시 (튜닝용)
            lock_text = "LOCKED" if estimator.is_locked else "tracking..."
            roi_text = "ROI:ON" if estimator.has_roi else "ROI:off"
            # [신규] 스윙 감지 상태도 같이 표시한다.
            swing_text = "SWING" if estimator.is_swinging else "idle"
            info = (f"W:{config.width_ratio:.2f} KneeFallback:{config.knee_fallback_ratio:.2f} "
                    f"TopAdj:{config.top_adjust_ratio:.2f} Offset:{config.body_offset_ratio:.2f}"
                    f"({'R' if config.offset_direction > 0 else 'L'})  [{lock_text}] [{roi_text}] [{swing_text}]  "
                    f"[r/f width][t/g knee-fallback][y/h top][u/j offset][i flip][l unlock]"
                    f"[k set-roi][o clear-roi][space debug]")
            cv2.putText(frame, info, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

            # FPS 표시 (성능 확인용)
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            cv2.putText(
                frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2,
            )

            cv2.imshow("Auto Strike Zone", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                debug_mode = not debug_mode
            # width_ratio 조절: r / f
            elif key == ord('r'):
                config.width_ratio += 0.01
            elif key == ord('f'):
                config.width_ratio = max(0.05, config.width_ratio - 0.01)
            # height(knee fallback) 조절: t / g
            elif key == ord('t'):
                config.knee_fallback_ratio += 0.01
            elif key == ord('g'):
                config.knee_fallback_ratio = max(0.05, config.knee_fallback_ratio - 0.01)
            # top_adjust_ratio 조절: y / h
            elif key == ord('y'):
                config.top_adjust_ratio += 0.01
            elif key == ord('h'):
                config.top_adjust_ratio -= 0.01
            # 몸에서 얼마나 떨어뜨릴지(body_offset_ratio) 조절: u / j
            elif key == ord('u'):
                config.body_offset_ratio += 0.01
            elif key == ord('j'):
                config.body_offset_ratio = max(0.0, config.body_offset_ratio - 0.01)
            # 떨어뜨리는 방향(왼쪽/오른쪽) 반전: i
            elif key == ord('i'):
                config.offset_direction *= -1
            elif key == ord('l'):
                estimator.force_unlock()
            # 타자 자리(ROI) 설정/해제: k / o
            elif key == ord('k'):
                if estimator.last_landmarks_px:
                    estimator.set_roi_center(estimator.last_landmarks_px["center"][0])
            elif key == ord('o'):
                estimator.clear_roi()
            elif key == ord('p'):
                print(f"width_ratio={config.width_ratio:.3f}, "
                      f"knee_fallback_ratio={config.knee_fallback_ratio:.3f}, "
                      f"top_adjust_ratio={config.top_adjust_ratio:.3f}, "
                      f"body_offset_ratio={config.body_offset_ratio:.3f}, "
                      f"offset_direction={config.offset_direction}")
    finally:
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
