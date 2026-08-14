"""
ball_tracker.py
- 색상 필터를 쓰지 않는다. 대신 "배경 차분(모션)"으로 화면에서 움직이는
  부분을 찾고, 그 중에서 "동그란 모양(원형도)"인 것만 공으로 인정한다.
- 그래서 공이 흰색이든 노란색이든 상관없이 색 캘리브레이션 없이 바로 쓸 수 있다.

[정지 물체 오탐 방지 - exclusion zone]
- 손떨림/카메라 흔들림이 있으면 배경차분이 "안 움직이는 물체"(의자 위 물건 등)를
  계속 전경으로 잘못 인식하고, 그게 마침 원형도 조건도 통과하면 공으로 오탐한다.
- 그래서 같은 위치(±static_lock_tolerance_px 이내)에서 static_lock_frames 프레임
  이상 연속으로 "검출"되면 그건 진짜 날아가는 공이 아니라 정지 물체로 판단하고,
  그 좌표 주변을 exclusion zone(제외 구역)으로 등록해 이후 프레임에서는 후보에서
  아예 제외한다. 진짜 공은 계속 위치가 바뀌므로 이 필터에 걸리지 않는다.
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, List


@dataclass
class BallTrackerConfig:
    # 공으로 인정할 반지름 범위 (픽셀). 카메라와 공 사이 거리에 맞게 조정.
    min_radius_px: int = 4
    max_radius_px: int = 40

    # 원형도(circularity) 최소값. 1.0이 완벽한 원. 0.65 이상이면 꽤 둥근 모양만 통과.
    min_circularity: float = 0.65

    # 배경 차분 민감도. 낮을수록 민감(작은 움직임도 잡아냄), 높을수록 둔감.
    var_threshold: float = 25.0

    # 공이 몇 프레임 연속으로 안 잡히면 "이번 투구가 끝났다"로 볼지
    lost_frames_threshold: int = 5

    # --- 정지 물체 오탐 방지 ---
    # 검출된 위치가 이전 프레임과 이 거리(px) 이내면 "안 움직였다"로 간주
    static_lock_tolerance_px: int = 8
    # "안 움직임"이 이 프레임 수만큼 연속되면 정지 물체로 확정하고 제외 구역 등록
    static_lock_frames: int = 6
    # 제외 구역 반경에 더할 여유(px). 실제 반지름 + 이 값만큼 여유를 둬서 제외.
    exclusion_margin_px: int = 15


class BallTracker:
    def __init__(self, config: BallTrackerConfig):
        self.config = config
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=200, varThreshold=config.var_threshold, detectShadows=False
        )
        self.trail: List[Tuple[int, int]] = []  # 최근 공 궤적 (화면 표시용)
        self.max_trail_len = 20
        self.frames_since_seen = 0
        self.last_center: Optional[Tuple[int, int]] = None
        self.last_radius: int = 0

        # 정지 물체 판정용 상태
        self.static_streak = 0
        self.static_streak_center: Optional[Tuple[int, int]] = None
        self.exclusion_zones: List[Tuple[int, int, int]] = []  # (x, y, radius)

    def _in_exclusion_zone(self, x: int, y: int) -> bool:
        for (ex, ey, er) in self.exclusion_zones:
            if (x - ex) ** 2 + (y - ey) ** 2 <= er * er:
                return True
        return False

    def detect(self, frame_bgr) -> Optional[Tuple[int, int, int]]:
        """프레임 1장에서 공 후보를 찾아 (x, y, radius) 반환. 없으면 None."""
        fg_mask = self.bg_subtractor.apply(frame_bgr)
        # 노이즈 제거: 작은 점 지우고(OPEN), 뚫린 구멍 메우기(CLOSE)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        # 이미 정지 물체로 확정된 구역은 마스크에서 지워서 아예 후보에서 배제
        for (ex, ey, er) in self.exclusion_zones:
            cv2.circle(fg_mask, (ex, ey), er, 0, -1)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best = None
        best_circularity = 0.0

        for c in contours:
            area = cv2.contourArea(c)
            if area <= 0:
                continue
            perimeter = cv2.arcLength(c, True)
            if perimeter <= 0:
                continue

            # 원형도 공식: 4*pi*면적 / 둘레^2 → 완벽한 원이면 1.0
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            (x, y), radius = cv2.minEnclosingCircle(c)
            radius = int(radius)
            x, y = int(x), int(y)

            if radius < self.config.min_radius_px or radius > self.config.max_radius_px:
                continue
            if circularity < self.config.min_circularity:
                continue
            if self._in_exclusion_zone(x, y):
                continue

            # 후보가 여럿이면 가장 원형에 가까운 것을 공으로 선택
            if circularity > best_circularity:
                best_circularity = circularity
                best = (x, y, radius)

        if best is None:
            self.frames_since_seen += 1
            self.static_streak = 0
            self.static_streak_center = None
            return None

        bx, by, br = best

        # --- 정지 물체 판정 ---
        if self.static_streak_center is not None:
            dist = ((bx - self.static_streak_center[0]) ** 2 + (by - self.static_streak_center[1]) ** 2) ** 0.5
        else:
            dist = None

        if dist is not None and dist <= self.config.static_lock_tolerance_px:
            self.static_streak += 1
        else:
            self.static_streak = 1
            self.static_streak_center = (bx, by)

        if self.static_streak >= self.config.static_lock_frames:
            # 정지 물체로 확정 → 제외 구역 등록, 이번 검출은 버리고 트레일 리셋
            ex_radius = br + self.config.exclusion_margin_px
            self.exclusion_zones.append((bx, by, ex_radius))
            self.static_streak = 0
            self.static_streak_center = None
            self.reset_trail()
            self.frames_since_seen += 1
            return None

        # 정상 검출 처리
        self.last_center = (bx, by)
        self.last_radius = br
        self.frames_since_seen = 0
        self.trail.append(self.last_center)
        if len(self.trail) > self.max_trail_len:
            self.trail.pop(0)
        return best

    def is_lost(self) -> bool:
        """공이 일정 프레임 이상 연속으로 안 보이면 '이번 투구가 끝났다'로 판단."""
        return self.frames_since_seen >= self.config.lost_frames_threshold

    def reset_trail(self):
        """다음 투구를 위해 궤적/상태를 초기화한다."""
        self.trail = []
        self.frames_since_seen = 0
        self.last_center = None
        self.last_radius = 0

    def draw(self, frame_bgr):
        """공의 최근 궤적(주황 선)과 현재 위치(주황 원)를 그린다."""
        for i in range(1, len(self.trail)):
            cv2.line(frame_bgr, self.trail[i - 1], self.trail[i], (0, 165, 255), 2)
        if self.last_center is not None and self.frames_since_seen == 0:
            cv2.circle(frame_bgr, self.last_center, self.last_radius, (0, 165, 255), 2)
            cv2.circle(frame_bgr, self.last_center, 3, (0, 165, 255), -1)

        # 디버그용: 제외 구역(정지 물체로 판정된 곳)을 회색 점선 원으로 표시
        for (ex, ey, er) in self.exclusion_zones:
            cv2.circle(frame_bgr, (ex, ey), er, (128, 128, 128), 1)
