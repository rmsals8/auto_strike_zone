# Auto Strike Zone

MediaPipe Pose로 타자의 관절(어깨/골반/무릎)을 인식해 키에 상관없이
실시간으로 스트라이크 존 박스를 자동 생성/시각화하는 프로젝트입니다.

## 설치 및 실행 (Windows)

```powershell
cd C:\projects\auto_strike_zone

REM 가상환경 생성 (최초 1회)
python -m venv venv

REM 가상환경 활성화
venv\Scripts\activate

REM 패키지 설치
pip install -r requirements.txt

REM 실행
python auto_strike_zone.py
```

## 설치 및 실행 (Raspberry Pi / Linux)

```bash
cd ~/projects/auto_strike_zone

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt

python3 auto_strike_zone.py
```

## 조작

- 카메라 앞에 사람이 서면 자동으로 스트라이크 존 박스가 그려집니다.
- 종료: 영상 창에서 `q` 키

## 캘리브레이션 (필수)

`auto_strike_zone.py`의 `ZoneConfig` 클래스에서 홈베이스 좌우 경계를
현재 카메라 설치 위치에 맞게 픽셀 좌표로 조정하세요.

```python
home_plate_left_px: int = 220
home_plate_right_px: int = 420
```

카메라를 고정 설치했다면 이 값은 한 번만 측정해서 넣으면 됩니다.

## 다음 단계 (TODO)

- 공(볼) 트래킹 로직 추가 → 스트라이크/볼 판정
- 홈베이스 좌우 경계 자동 인식 (색상/마커 기반)
