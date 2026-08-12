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

    def estimate(self, frame_bgr) -> Optional[StrikeZone]:
        """프레임 1장을 받아 스트라이크 존을 계산. 사람이 없으면 None 반환."""
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            return None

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

        if left_score >= right_score:
            shoulder_idx, hip_idx, knee_idx, ankle_idx = L.LEFT_SHOULDER, L.LEFT_HIP, L.LEFT_KNEE, L.LEFT_ANKLE
        else:
            shoulder_idx, hip_idx, knee_idx, ankle_idx = L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE

        # 선택된 쪽(더 잘 보이는 쪽)의 어깨/골반 신뢰도만 체크한다.
        required_ok = (
            lm[shoulder_idx].visibility >= min_visibility
            and lm[hip_idx].visibility >= min_visibility
        )
        if not required_ok:
            return None

        # 어깨/골반 (양쪽 평균 대신, 더 잘 보이는 한쪽 좌표를 그대로 사용)
        shoulder_x = x_px(shoulder_idx)
        shoulder_y = y_px(shoulder_idx)
        hip_x = x_px(hip_idx)
        hip_y = y_px(hip_idx)

        center_x = (shoulder_x + hip_x) / 2
        center_y = (shoulder_y + hip_y) / 2  # 가슴/명치 높이 (Zone 상단 기준점)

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
            return None

        # 상단(top): 어깨 높이에서 top_adjust_ratio만큼 미세 이동
        # [수정] 기존에는 어깨/골반 중간점(가슴/명치)을 상단으로 쓨는데,
        # 그러면 실제 어깨보다 널낮은(아래쪽) 위치에서 존이 시작해서 너무 낮았다.
        # 요청대로 어깨 높이 그대로를 상단으로 쓔다.
        zone_top = shoulder_y + height_px * self.config.top_adjust_ratio

        # 하단(bottom): 골반(hip) 높이
        # [수정] 기존에는 무릎(knee)을 쓨는데, 요청대로 골반을 하단으로 쓔다.
        zone_bottom = hip_y

        if zone_top >= zone_bottom:  # 이상치 방어
            return None

        zone_w = height_px * self.config.width_ratio
        # [수정] 몸 중심에 그대로 겹치게 하지 않고, 실제 홈플레이트처럼
        # 몸통에서 body_offset_ratio*H 만큼 옷(지정된 방향)으로 떨어뜨린
        # 위치에 박스를 둔다. 상/하(top/bottom)는 가슴~무릎 그대로다.
        zone_center_x = center_x + height_px * self.config.body_offset_ratio * self.config.offset_direction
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
        return self._smooth(raw_zone)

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
            info = (f"W:{config.width_ratio:.2f} KneeFallback:{config.knee_fallback_ratio:.2f} "
                    f"TopAdj:{config.top_adjust_ratio:.2f} Offset:{config.body_offset_ratio:.2f}"
                    f"({'R' if config.offset_direction > 0 else 'L'})  "
                    f"[r/f width][t/g knee-fallback][y/h top][u/j offset][i flip][space debug]")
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
