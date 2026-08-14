"""
pitch_judge.py
- auto_strike_zone.py의 StrikeZoneEstimator(관절 인식으로 존 계산) 와
  ball_tracker.py의 BallTracker(모션+원형도로 공 추적) 를 합쳐서,
  공이 존을 통과했는지 + 배트를 휘둘렀는지(스윙) + 공을 맞혔는지(contact)를
  함께 보고 볼/스트라이크를 판정하고 3스트라이크(삼진)/4볼(볼넷) 카운트를 관리한다.

판정 우선순위 (한 번의 "투구"가 끝났을 때):
  1. 공을 맞혔다(contact) -> 스트라이크 아님. "HIT!"만 표시, 카운트 변화 없음.
     (파울인지 안타인지 홈런인지는 이 프로그램 범위 밖 -> "맞았는지"만 판단)
  2. 안 맞았는데 스윙(헛스윙)했다 -> 스트라이크
  3. 스윙 안 했는데 공이 존을 통과했다(루킹) -> 스트라이크
  4. 그 외 -> 볼

[수정] 공 트래커(ball_tracker)가 색상 없이 모션+원형도만으로 돌아가다 보니,
  실제 던진 공을 놓치는 경우가 흔하다. 기존 코드는 "공이 트래킹되고 있을 때만"
  스윙을 인정했는데, 그러면 공 트래커가 실패할 때마다 스윙을 해도 전부 볼로
  잡히는 문제가 있었다. 그래서 이제는 스윙 자체를 독립적으로도 감지한다:
  손목이 빠르게 움직이기 시작했다가(스윙 시작) 멈출 때까지(스윙 끝) 동안
  공 트래킹이 단 한 번도 없었다면, 공 유무와 상관없이 그 스윙 자체를
  "헛스윙 스트라이크"로 바로 처리한다. 공 트래킹이 있었을 때는 기존처럼
  맞음(contact)/헛스윙/루킹 판정을 그대로 따른다.

각 감지 방법:
  - 스윙: 손목(wrist) 좌표가 프레임 사이에 급격히 움직이면 스윙으로 본다.
  - contact(맞음): 공의 진행 방향이 프레임 사이에 급격히(설정값 이상) 꺾이고,
    그 지점이 손목과 가까우면 "배트에 맞았다"로 판단한다. 방향 전환만 보면
    벽에 튕기거나 노이즈로 오탐할 수 있어서, 손목 근접 조건을 같이 건다.

이 파일은 웹캠(카메라 index 0)으로 바로 실행하는 용도다.
영상 파일로 테스트하려면 strike_ball_judge.py -i 파일명.mp4 를 쓰면 된다.
(두 파일 다 이 파일의 run() 함수를 그대로 공유한다.)

실행: python pitch_judge.py
종료: q
"""

import cv2
import math
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from auto_strike_zone import ZoneConfig, StrikeZoneEstimator, StrikeZone
from ball_tracker import BallTrackerConfig, BallTracker


# ----------------------------------------------------------------------
# 스윙 감지 설정
# ----------------------------------------------------------------------
@dataclass
class SwingConfig:
    # 손목이 한 프레임 사이에 이 픽셀 이상 움직이면 "스윙 중"으로 본다.
    # 카메라 해상도/거리에 따라 v(감소)/b(증가) 키로 조절.
    min_speed_px_per_frame: float = 35.0


# ----------------------------------------------------------------------
# 공 맞음(contact) 감지 설정
# ----------------------------------------------------------------------
@dataclass
class ContactConfig:
    # 공의 진행 방향이 프레임 사이에 이 각도(도) 이상 꺾이면 "튕겨나갔다(맞았을 수도)"로 의심.
    # a(감소, 더 민감)/s(증가, 더 둔감) 키로 조절.
    min_angle_change_deg: float = 55.0

    # 방향이 꺾인 그 지점이 손목과 이 픽셀 이내로 가까워야 "배트에 맞았다"로 확정한다.
    # (그냥 벽/바닥에 튕긴 것과 구분하기 위한 조건) j(감소)/u(증가) 키로 조절.
    contact_proximity_px: float = 70.0

    # 이 속도(픽셀/프레임)보다 느린 움직임은 노이즈로 보고 각도 계산 자체를 건너뛴다.
    min_speed_for_angle_px: float = 4.0


# ----------------------------------------------------------------------
# 카운트 상태 (스트라이크/볼/삼진/볼넷)
# ----------------------------------------------------------------------
@dataclass
class GameState:
    strikes: int = 0
    balls: int = 0
    outs: int = 0          # 삼진 누적 횟수
    walks: int = 0         # 볼넷 누적 횟수
    hits: int = 0          # 공을 맞힌(contact) 누적 횟수 (파울/안타 구분 없음)
    last_call: str = ""    # 화면 중앙에 크게 보여줄 마지막 판정 문구
    last_call_until: float = 0.0  # 이 시각까지 last_call을 화면에 유지
    last_call_color: tuple = (0, 255, 0)

    def call_strike(self, swung: bool):
        self.strikes += 1
        self.last_call = "SWING STRIKE!" if swung else "STRIKE! (looking)"
        self.last_call_color = (0, 165, 255)  # 주황
        self.last_call_until = time.time() + 1.2
        if self.strikes >= 3:
            self.outs += 1
            self.last_call = "STRIKE OUT!"
            self.last_call_color = (0, 0, 255)  # 빨강
            self.last_call_until = time.time() + 2.0
            self.strikes = 0
            self.balls = 0

    def call_ball(self):
        self.balls += 1
        self.last_call = "BALL!"
        self.last_call_color = (255, 255, 0)  # 하늘
        self.last_call_until = time.time() + 1.2
        if self.balls >= 4:
            self.walks += 1
            self.last_call = "WALK! (4B)"
            self.last_call_color = (255, 0, 255)  # 분홍
            self.last_call_until = time.time() + 2.0
            self.strikes = 0
            self.balls = 0

    def call_hit(self):
        """공을 맞혔을 때. 파울/안타/홈런 구분은 안 하므로 카운트(볼/스트라이크)는
        건드리지 않고, 화면에 HIT!만 표시한다."""
        self.hits += 1
        self.last_call = "HIT! (contact)"
        self.last_call_color = (0, 255, 0)  # 초록
        self.last_call_until = time.time() + 1.5

    def reset_count(self):
        self.strikes = 0
        self.balls = 0
        self.last_call = "COUNT RESET"
        self.last_call_color = (200, 200, 200)
        self.last_call_until = time.time() + 1.0


def _dist(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def _angle_between(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    """두 벡터 사이 각도(도, 0~180)를 계산. 방향이 급격히 바뀔수록 값이 커진다."""
    m1 = math.hypot(*v1)
    m2 = math.hypot(*v2)
    if m1 == 0 or m2 == 0:
        return 0.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    cos_a = max(-1.0, min(1.0, dot / (m1 * m2)))
    return math.degrees(math.acos(cos_a))


# ----------------------------------------------------------------------
# 메인 루프 (video_source: 0이면 웹캠, 문자열이면 영상 파일 경로)
# ----------------------------------------------------------------------
def run(video_source=0, window_title: str = "Pitch Judge"):
    zone_config = ZoneConfig()
    estimator = StrikeZoneEstimator(zone_config)

    ball_config = BallTrackerConfig()
    ball_tracker = BallTracker(ball_config)

    swing_config = SwingConfig()
    contact_config = ContactConfig()

    game = GameState()

    cap = cv2.VideoCapture(video_source)
    if isinstance(video_source, int):
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()

    # 스트라이크 존: 스윙 중 잠깐 인식을 놓쳐도 마지막 존을 잠시 유지
    grace_period_frames = 15
    frames_since_last_hit = 0
    last_valid_zone: Optional[StrikeZone] = None

    # 투구(공 1개) 상태 추적용
    pitch_active = False          # 지금 공이 날아오는 중인지
    pitch_crossed_zone = False    # 이번 투구에서 공이 존을 스쳤는지
    pitch_swing_detected = False  # 이번 투구 중 스윙(헛스윙 포함)이 있었는지
    pitch_contact_detected = False  # 이번 투구 중 공을 맞혔는지

    # 스윙 감지용 (손목 이동 속도)
    prev_wrist_pos: Optional[Tuple[float, float]] = None
    last_wrist_speed: float = 0.0
    was_swinging = False           # 직전 프레임에 스윙 중이었는지
    swing_had_pitch_data = False   # 이번 스윙이 진행되는 동안 공 트래킹이 한 번이라도 있었는지

    # contact(맞음) 감지용 (공 이동 방향 변화)
    prev_ball_pos: Optional[Tuple[float, float]] = None
    prev_ball_velocity: Optional[Tuple[float, float]] = None

    debug_mode = True

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("입력이 끝났습니다 (카메라 오류 또는 영상 종료).")
                break

            # 1) 스트라이크 존 계산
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
                cv2.putText(frame, "No batter detected", (20, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            # 2) 스윙 감지 (손목 이동 속도)
            # zone 계산 성공 여부와 무관하게 estimator.last_wrist_px는 계속 갱신된다.
            wrist_pos = estimator.last_wrist_px
            is_swinging_now = False
            if wrist_pos is not None and prev_wrist_pos is not None:
                last_wrist_speed = _dist(wrist_pos, prev_wrist_pos)
                is_swinging_now = last_wrist_speed >= swing_config.min_speed_px_per_frame
            prev_wrist_pos = wrist_pos

            if is_swinging_now:
                if pitch_active:
                    pitch_swing_detected = True
                swing_had_pitch_data = swing_had_pitch_data or pitch_active

            if was_swinging and not is_swinging_now:
                # 스윙 동작이 방금 끝났다.
                # [수정] 이번 스윙 동안 공 트래커가 공을 한 번도 못 봤다면(트래커 실패로
                # 자주 벌어짐), 볼로 잘못 잡히지 않도록 공 유무와 상관없이 바로
                # "헛스윙 스트라이크"로 확정한다. 공 트래킹이 있었으면 아래 3)번
                # 투구 종료 로직에서 맞음/헛스윙/루킹을 정상적으로 가린다.
                if not swing_had_pitch_data:
                    game.call_strike(swung=True)
                swing_had_pitch_data = False
            was_swinging = is_swinging_now

            # 3) 공 추적
            ball = ball_tracker.detect(frame)
            ball_tracker.draw(frame)

            if ball is not None:
                bx, by, br = ball
                curr_ball_pos = (float(bx), float(by))

                if not pitch_active:
                    # 새 투구 시작 -> 이전 투구 상태 전부 초기화
                    pitch_active = True
                    pitch_crossed_zone = False
                    pitch_swing_detected = False
                    pitch_contact_detected = False
                    prev_ball_pos = None
                    prev_ball_velocity = None

                if display_zone is not None:
                    if (display_zone.left <= bx <= display_zone.right
                            and display_zone.top <= by <= display_zone.bottom):
                        pitch_crossed_zone = True

                # ---- contact(맞음) 감지: 공 진행 방향이 급격히 꺾이는지 ----
                if prev_ball_pos is not None:
                    curr_v = (curr_ball_pos[0] - prev_ball_pos[0], curr_ball_pos[1] - prev_ball_pos[1])
                    curr_speed = math.hypot(*curr_v)
                    if (prev_ball_velocity is not None
                            and curr_speed >= contact_config.min_speed_for_angle_px):
                        prev_speed = math.hypot(*prev_ball_velocity)
                        if prev_speed >= contact_config.min_speed_for_angle_px:
                            angle = _angle_between(prev_ball_velocity, curr_v)
                            if angle >= contact_config.min_angle_change_deg:
                                if (wrist_pos is not None
                                        and _dist(curr_ball_pos, wrist_pos) <= contact_config.contact_proximity_px):
                                    pitch_contact_detected = True
                    prev_ball_velocity = curr_v
                prev_ball_pos = curr_ball_pos
            else:
                if pitch_active and ball_tracker.is_lost():
                    # 투구 종료 → 최종 판정 (우선순위: 맞음 > 헛스윙 > 루킹 스트라이크 > 볼)
                    if pitch_contact_detected:
                        game.call_hit()
                    elif pitch_swing_detected:
                        game.call_strike(swung=True)
                    elif pitch_crossed_zone:
                        game.call_strike(swung=False)
                    else:
                        game.call_ball()

                    pitch_active = False
                    pitch_crossed_zone = False
                    pitch_swing_detected = False
                    pitch_contact_detected = False
                    prev_ball_pos = None
                    prev_ball_velocity = None
                    ball_tracker.reset_trail()

            if is_swinging_now:
                cv2.putText(frame, "SWING!", (frame.shape[1] - 150, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 140, 255), 2)
            if pitch_contact_detected:
                cv2.putText(frame, "CONTACT!", (frame.shape[1] - 150, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

            # 4) 카운트 / 상태 표시
            count_text = f"S:{game.strikes}  B:{game.balls}   OUT:{game.outs}  WALK:{game.walks}  HIT:{game.hits}"
            cv2.putText(frame, count_text, (20, frame.shape[0] - 45),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

            if game.last_call and time.time() < game.last_call_until:
                text_size = cv2.getTextSize(game.last_call, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)[0]
                tx = (frame.shape[1] - text_size[0]) // 2
                ty = frame.shape[0] // 2
                cv2.putText(frame, game.last_call, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.1, game.last_call_color, 3)

            roi_text = "ROI:ON" if estimator.has_roi else "ROI:off"
            info = (f"BallR:{ball_config.min_radius_px}-{ball_config.max_radius_px} "
                    f"Circ:{ball_config.min_circularity:.2f}  "
                    f"SwingSpd:{swing_config.min_speed_px_per_frame:.0f}(now {last_wrist_speed:.0f})  "
                    f"Angle:{contact_config.min_angle_change_deg:.0f} Prox:{contact_config.contact_proximity_px:.0f}  "
                    f"[{roi_text}]")
            info2 = ("[z/x minR][,/. maxR][n/m circularity][v/b swing-speed]"
                     "[a/s contact-angle][j/u contact-proximity][r set-roi][t clear-roi]"
                     "[c count-reset][space debug][o print]")
            cv2.putText(frame, info, (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
            cv2.putText(frame, info2, (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

            # FPS
            now = time.time()
            fps = 1.0 / (now - prev_time) if now != prev_time else 0.0
            prev_time = now
            cv2.putText(frame, f"FPS: {fps:.1f}", (20, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            cv2.imshow(window_title, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord(' '):
                debug_mode = not debug_mode
            elif key == ord('c'):
                game.reset_count()
            # 공 최소 반지름 조절: z(감소) / x(증가)
            elif key == ord('z'):
                ball_config.min_radius_px = max(1, ball_config.min_radius_px - 1)
            elif key == ord('x'):
                ball_config.min_radius_px += 1
            # 공 최대 반지름 조절: ,(감소) / .(증가)
            elif key == ord(','):
                ball_config.max_radius_px = max(ball_config.min_radius_px + 1, ball_config.max_radius_px - 2)
            elif key == ord('.'):
                ball_config.max_radius_px += 2
            # 원형도 임계값 조절: n(감소) / m(증가)
            elif key == ord('n'):
                ball_config.min_circularity = max(0.1, ball_config.min_circularity - 0.05)
            elif key == ord('m'):
                ball_config.min_circularity = min(1.0, ball_config.min_circularity + 0.05)
            # 스윙 판정 속도 임계값 조절: v(감소, 더 민감) / b(증가, 더 둔감)
            elif key == ord('v'):
                swing_config.min_speed_px_per_frame = max(5.0, swing_config.min_speed_px_per_frame - 5.0)
            elif key == ord('b'):
                swing_config.min_speed_px_per_frame += 5.0
            # contact 각도 임계값 조절: a(감소, 더 민감) / s(증가, 더 둔감)
            elif key == ord('a'):
                contact_config.min_angle_change_deg = max(5.0, contact_config.min_angle_change_deg - 5.0)
            elif key == ord('s'):
                contact_config.min_angle_change_deg = min(175.0, contact_config.min_angle_change_deg + 5.0)
            # contact 손목 근접 거리 조절: j(감소, 더 엄격) / u(증가, 더 관대)
            elif key == ord('j'):
                contact_config.contact_proximity_px = max(10.0, contact_config.contact_proximity_px - 10.0)
            elif key == ord('u'):
                contact_config.contact_proximity_px += 10.0
            # 타자 자리(ROI) 설정/해제: r / t
            # (포수 등 다른 사람이 존을 만드는 걸 막고 싶으면, 실제 타자만 서
            #  있을 때 r을 눌러서 현재 위치를 타자 자리로 저장해두면 된다.)
            elif key == ord('r'):
                if estimator.last_landmarks_px:
                    estimator.set_roi_center(estimator.last_landmarks_px["center"][0])
            elif key == ord('t'):
                estimator.clear_roi()
            elif key == ord('o'):
                print(f"min_radius_px={ball_config.min_radius_px}, "
                      f"max_radius_px={ball_config.max_radius_px}, "
                      f"min_circularity={ball_config.min_circularity:.2f}, "
                      f"swing_min_speed_px_per_frame={swing_config.min_speed_px_per_frame:.1f}, "
                      f"contact_min_angle_change_deg={contact_config.min_angle_change_deg:.1f}, "
                      f"contact_proximity_px={contact_config.contact_proximity_px:.1f}")
    finally:
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()

    return game


def main():
    # 웹캠(카메라 index 0)으로 바로 실행
    run(video_source=0, window_title="Pitch Judge")


if __name__ == "__main__":
    main()
