최종 통합 실행 구성

[Windows / Python 3.12]
final_arduino_fusion.py
yolo11n.pt
face_landmarker.task
hand_landmarker.task

[Gazebo / ROS2]
lane_binary_sender.py

[Arduino]
driver_safety_integrated_v2.ino


차선 0/1 기준
DANGER    -> 1
LANE LOST -> 1
WARNING   -> 0
NORMAL    -> 0


통합 판단
PHONE USE 단독 -> DANGER
DROWSY 단독 -> DANGER
LANE 1 단독 -> WARNING
DIST < 20 cm -> DANGER
20 <= DIST < 50 cm -> WARNING
주요 위험 2개 이상 동시 -> CRITICAL


Windows 설치
py -3.12 -m pip install --upgrade pip
py -3.12 -m pip install ultralytics mediapipe opencv-python pyserial

설치 확인
py -3.12 -c "import cv2, mediapipe, serial; from ultralytics import YOLO; print('ALL OK')"

Windows 실행
python final_arduino_fusion.py

Gazebo/ROS2 실행
python3 lane_binary_sender.py
