# SW Pilot 2026 – ADAS 운전자 안전 통합 시스템

카메라 기반 **차선 인식(OpenCV)**, **운전자 모니터링(졸음·휴대폰 사용, YOLO11 + MediaPipe)**,
**Arduino 초음파 거리 센서**를 하나로 묶어 운전자의 위험 상태를 판단하는 Python 프로젝트입니다.
차선 인식은 Gazebo 시뮬레이터(ROS2) 위의 주행 화면에서 동작합니다.

## 팀원

| 이름 |
|---|
| 김하민 |
| 문상우 |

![낮 차선 인식](demo/screenshots/낮%20차선%20인식.png)

---

## 시스템 구성

```
[Gazebo / ROS2]                     [Windows / Python 3.12]                  [Arduino]
lane_binary_sender.py  ──UDP 5005──▶ final_arduino_fusion.py  ◀──Serial──▶ driver_safety_integrated_v2.ino
 (차선 검출 → 0/1 전송)              (YOLO11 휴대폰 감지,                   (초음파 거리, LED/부저 출력)
                                      MediaPipe 졸음·시선 감지,
                                      차선·거리 통합 판단)
```

| 구분 | 내용 |
|---|---|
| 차선 인식 | Canny 엣지 → ROI(fillPoly) → HoughLinesP, 낮/밤 모드 |
| 휴대폰 사용 | YOLO11 (`yolo11n.pt`, `best.pt`) + MediaPipe 손 랜드마크 |
| 졸음 감지 | MediaPipe 얼굴 랜드마크, 눈 감김 시간·PERCLOS·깜빡임 빈도 |
| 거리 감지 | Arduino 초음파 센서 → Serial 통신 |
| 색상 위험 | 빨강·노랑(RED / YELLOW) 색상 감지 시 위험 판단 |
| 경고 출력 | Arduino 노랑 LED(D2), 빨강 LED(D3), 부저(D4) |

## 통합 판단 기준

| 조건 | 판정 |
|---|---|
| 휴대폰 사용 단독 | DANGER |
| 졸음 단독 | DANGER |
| 차선 1 (DANGER / LANE LOST) 단독 | WARNING |
| 거리 < 20 cm | DANGER |
| 20 cm ≤ 거리 < 50 cm | WARNING |
| 주요 위험 2개 이상 동시 | CRITICAL |

차선 신호: `DANGER`, `LANE LOST` → **1** / `WARNING`, `NORMAL` → **0**

## 폴더 구조

| 경로 | 설명 |
|---|---|
| `final_arduino_fusion.py` | **최종 통합 실행 파일** (Windows) |
| `lane_binary_sender.py` | **차선 검출 + UDP 전송** (Gazebo/ROS2 쪽) |
| `차선검출.py` | 차선 검출 최종 버전 (UDP, WSL 환경 수정판) |
| `레인검출(연습).py` | 낮/밤 차선 검출 연습 버전 |
| `monitering.py`, `아다이노.py` | 운전자 모니터링 UI / Arduino(COM4) 연동 버전 |
| `final_integrated.py`, `integrated_decision_v2.py`, `safety_fusion.py` | 통합 판단 로직 이전 버전·모듈 |
| `safety_config.py` | 임계값, COM 포트, 모델 경로 등 설정 |
| `driver_safety_integrated_v2.ino` | Arduino 스케치 |
| `yolo11n.pt`, `best.pt` | YOLO 모델 가중치 |
| `face_landmarker.task`, `hand_landmarker.task` | MediaPipe 모델 |
| `gazebo/` | Gazebo 시뮬레이션 월드 (낮 / 밤) |
| `demo/` | 시연 영상(Case1~4, 방향지시등, 색상 인식) 및 스크린샷 |
| `practice/` | 초기 차선 검출 연습 코드 |
| `history/` | 개발 과정의 중간 버전들 (차선 검출 v1~v7, 모니터링 UI·YOLO·COM4 연동 수정판 등) |
| `README_실행순서.txt` | 원본 실행 메모 |

## 실행 방법

### 1. Windows (Python 3.12)

```bash
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install -r requirements_windows.txt

# 설치 확인
py -3.12 -c "import cv2, mediapipe, serial; from ultralytics import YOLO; print('ALL OK')"

python final_arduino_fusion.py
```

Arduino가 연결된 COM 포트는 `safety_config.py`의 `COM_PORT`(기본 `COM4`)에서 바꿉니다.

### 2. Gazebo / ROS2

```bash
gz sim gazebo/adas_world.sdf        # 밤: gazebo/adas_world_night.sdf
python3 lane_binary_sender.py       # 차선 검출 결과를 UDP 5005로 전송
```

ROS2(`rclpy`, `cv_bridge`) 환경이 필요합니다. 결과를 받을 Windows PC의 IP는
`lane_binary_sender.py`의 `UDP_TARGET_IP`(기본 `172.19.240.1`, WSL 호스트 주소)에서 바꿉니다.

### 3. Arduino

`driver_safety_integrated_v2.ino`를 Arduino IDE로 업로드합니다. (Baud rate 9600)

## 시연 영상

| 파일 | 상황 |
|---|---|
| `demo/Case1 낮 전방 장애물.mp4` | 전방 장애물 거리 감지 |
| `demo/Case2 차선이탈 + 폰 사용.mp4` | 차선 이탈 + 휴대폰 사용 |
| `demo/Case3 차선 이탈 + 폰 사용+ 졸음.mp4` | 차선 이탈 + 휴대폰 + 졸음 |
| `demo/Case4 차선이탈 +  폰 사용 + 졸음.mp4` | 차선 이탈 + 휴대폰 + 졸음 |
| `demo/방향지시등.mp4` | 방향지시등 동작 |
| `demo/노랑이1.mp4`, `demo/빨강이1.mp4` | 빨강·노랑 위험 색상 인식 |
