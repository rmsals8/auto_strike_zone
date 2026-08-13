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
    body_offset_ratio: float = 0.4
    offset_direction: int = 1

    # [추가] 스윙 중 좌/우 랜드마크 선택이 순간적으로 뒤바뀌면서 존이
    # 몸 반대쪽으로 튀는 것을 막기 위한 여유값. 현재 선택된 쪽보다
    # 반대쪽 점수가 이 값 이상 높아야만 실제로 갈아탄다.
    side_switch_margin: float = 0.3

    # [추가] 타자가 일정 프레임 이상 안정적으로 잡히면 그 시점의 존
    # 위치를 고정(lock)한다. 스윙 중에는 존이 몸을 따라다니지 않고
    # 고정된 채로 유지된다.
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

    @property
    def is_locked(self) -> bool:
        return self._locked_zone is not None

    def reset_lock(self):
        """존 잠금을 해제하고 다음 안정 구간에서 다시 잠김. 새 타자가 들어오거나 수동으로 재설정할 때 사용."""
        self._locked_zone = None
        self._locked_center = None
        self._valid_streak = 0
        self._outlier_streak = 0
        self._current_side = None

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

    def estimate(self, frame_bgr) -> Optional[StrikeZone]:
        h, w, _ = frame_bgr.shape
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(rgb)

        if not result.pose_landmarks:
            self._miss_streak += 1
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
            stance_sign = 1
        else:
            shoulder_idx, hip_idx, knee_idx, ankle_idx = L.RIGHT_SHOULDER, L.RIGHT_HIP, L.RIGHT_KNEE, L.RIGHT_ANKLE
            stance_sign = -1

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

        zone_top = shoulder_y + height_px * self.config.top_adjust_ratio
        zone_bottom = hip_y

        if zone_top >= zone_bottom:
            return None

        zone_w = height_px * self.config.width_ratio
        zone_center_x = center_x + height_px * self.config.body_offset_ratio * self.config.offset_direction * stance_sign
        zone_center_y = (zone_top + zone_bottom) / 2

        left = int(zone_center_x - zone_w / 2)
        right = int(zone_center_x + zone_w / 2)
        top = int(zone_top)
        bottom = int(zone_bottom)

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

        # ---------------- 잠금(lock) / 아웃라이어(투수·포수) 거부 ----------------
        if self.config.lock_enabled and self._locked_zone is not None and self._locked_center is not None:
            dist = ((raw_center[0] - self._locked_center[0]) ** 2
                    + (raw_center[1] - self._locked_center[1]) ** 2) ** 0.5
            if dist > self.config.outlier_jump_ratio * height_px:
                # 잠긴 타자 위치와 너무 다름 -> 투수/포수 등 다른 사람을
                # 잘못 잡았을 가능성이 높다. 무시하고 잠긴 존을 유지한다.
                self._outlier_streak += 1
                if self._outlier_streak > self.config.relock_after_outlier_frames:
                    self.reset_lock()
                else:
                    return self._locked_zone
            else:
                self._outlier_streak = 0
                return self._locked_zone

        smoothed = self._smooth(raw_zone)

        if self.config.lock_enabled and self._locked_zone is None:
            self._valid_streak += 1
            if self._valid_streak >= self.config.lock_after_frames:
                # 안정된 스무딩 결과를 그대로 고정(lock)해서 이후 프레임에서는
                # 몸이 움직여도 존이 따라가지 않도록 한다.
                self._locked_zone = smoothed
                self._locked_center = raw_center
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
            info = (f"W:{config.width_ratio:.2f} TopAdj:{config.top_adjust_ratio:.2f} "
                    f"Offset:{config.body_offset_ratio:.2f}({'R' if config.offset_direction > 0 else 'L'})  [{lock_text}]  "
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