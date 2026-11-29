from ultralytics import YOLO
import mediapipe as mp
import cv2
import math
import time
import statistics
import serial
import socket
import re

from safety_config import (
    ARDUINO_STATE_SEND_INTERVAL,
    BAUD_RATE,
    CALIBRATION_TIME,
    COM_PORT,
    DEBUG_MODE,
    DISTANCE_DANGER_CM,
    DISTANCE_WARNING_CM,
    DROWSY_MEASURE_TIME,
    EYE_CLOSED_DROWSY_SEC,
    FACE_MODEL_PATH,
    GAZE_TIME_THRESHOLD,
    HAND_DISTANCE_RATIO,
    HAND_MODEL_PATH,
    HOLD_TIME_THRESHOLD,
    LANE_UDP_PORT,
    PHONE_CLASS_ID,
    YOLO_CONFIDENCE_THRESHOLD,
    YOLO_MODEL_PATH,
)
from safety_fusion import (
    ColorAnalyzer,
    DebugStateLogger,
    DrowsinessMonitor,
    RiskFusion,
    TemporalBinarySmoother,
    build_serial_packet,
)

# =====================================================
# 1. 기본 설정
# =====================================================

YOLO_MODEL_PATH = YOLO_MODEL_PATH
FACE_MODEL_PATH = FACE_MODEL_PATH
HAND_MODEL_PATH = HAND_MODEL_PATH

# YOLO 휴대폰 confidence
CONF_THRESHOLD = YOLO_CONFIDENCE_THRESHOLD

# COCO cell phone class
PHONE_CLASS_ID = PHONE_CLASS_ID

# 손-휴대폰 거리 기준
HAND_DISTANCE_RATIO = HAND_DISTANCE_RATIO

# 휴대폰을 손에 들고 있어야 하는 시간
HOLD_TIME_THRESHOLD = HOLD_TIME_THRESHOLD

# 휴대폰 방향을 응시해야 하는 시간
GAZE_TIME_THRESHOLD = GAZE_TIME_THRESHOLD

# 시선 개인화 측정 시간
CALIBRATION_TIME = CALIBRATION_TIME

COM_PORT = COM_PORT
BAUD_RATE = BAUD_RATE
DROWSY_MEASURE_TIME = DROWSY_MEASURE_TIME
DROWSY_TIME = EYE_CLOSED_DROWSY_SEC
DROWSY_LEFT_EYE = [33, 160, 158, 133, 153, 144]
DROWSY_RIGHT_EYE = [362, 385, 387, 263, 373, 380]
DROWSY_CAL_ITEMS = {
    ord("1"): "CENTER_OPEN",
    ord("2"): "CENTER_CLOSED",
    ord("3"): "LEFT_OPEN",
    ord("4"): "LEFT_CLOSED",
    ord("5"): "RIGHT_OPEN",
    ord("6"): "RIGHT_CLOSED",
}
DROWSY_REQUIRED = list(DROWSY_CAL_ITEMS.values())

# =====================================================
# 2. 얼굴 Landmark
# =====================================================

LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]

LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]

# =====================================================
# 3. 손 Landmark
# =====================================================

# 0  : 손목
# 4  : 엄지 끝
# 8  : 검지 끝
# 12 : 중지 끝
# 16 : 약지 끝
# 20 : 새끼손가락 끝

IMPORTANT_HAND_POINTS = [
    0,
    4,
    8,
    12,
    16,
    20
]

# =====================================================
# 4. 두 점 사이 거리
# =====================================================

def point_distance(x1, y1, x2, y2):

    return math.sqrt(
        (x2 - x1) ** 2
        +
        (y2 - y1) ** 2
    )

# =====================================================
# 5. 홍채 중심
# =====================================================

def get_iris_center(face, indices):

    x = sum(
        face[i].x
        for i in indices
    ) / len(indices)

    y = sum(
        face[i].y
        for i in indices
    ) / len(indices)

    return x, y

# =====================================================
# 6. 눈 내부에서 홍채 위치 비율
# =====================================================

def get_eye_ratio(
    face,
    iris_indices,
    corner_indices
):

    iris_x, _ = get_iris_center(
        face,
        iris_indices
    )

    x1 = face[
        corner_indices[0]
    ].x

    x2 = face[
        corner_indices[1]
    ].x

    eye_left = min(x1, x2)
    eye_right = max(x1, x2)

    eye_width = (
        eye_right - eye_left
    )

    if eye_width < 0.001:
        return None

    return (
        iris_x - eye_left
    ) / eye_width


def calculate_ear(points):
    v1 = point_distance(*points[1], *points[5])
    v2 = point_distance(*points[2], *points[4])
    h = point_distance(*points[0], *points[3])
    return 0.0 if h == 0 else (v1 + v2) / (2.0 * h)


# =====================================================
# 외부 입력/출력 통합
#
# Gazebo lane_binary_sender.py:
#   LANE:1 = DANGER / LANE LOST
#   LANE:0 = WARNING / NORMAL
#
# Arduino:
#   Arduino -> Python : DIST:xx.xx
#   Python -> Arduino :
#       DROWSY:0/1
#       PHONE:0/1
#       LANE:0/1
#
# Arduino가 이 3개 상태 + HC-SR04 거리값을 이용해
# LED / 부저 / 팬의 최종 출력 판단을 수행한다.
# =====================================================

LANE_UDP_PORT = LANE_UDP_PORT
DISTANCE_DANGER_CM = DISTANCE_DANGER_CM
DISTANCE_WARNING_CM = DISTANCE_WARNING_CM
ARDUINO_STATE_SEND_INTERVAL = ARDUINO_STATE_SEND_INTERVAL

# -----------------------------
# Arduino 연결
# -----------------------------
try:
    arduino = serial.Serial(
        COM_PORT,
        BAUD_RATE,
        timeout=0.02
    )
    time.sleep(2)
    ARDUINO_CONNECTED = True
    print(f"Arduino {COM_PORT} Connected")
except Exception as e:
    arduino = None
    ARDUINO_CONNECTED = False
    print("Arduino 미연결 -> Python Only Mode")
    print(f"연결 정보: {e}")

# -----------------------------
# Gazebo Lane UDP 수신
# -----------------------------
lane_socket = socket.socket(
    socket.AF_INET,
    socket.SOCK_DGRAM
)
lane_socket.bind(
    ("0.0.0.0", LANE_UDP_PORT)
)
lane_socket.setblocking(False)

lane_flag = 0
distance_cm = 999.0

last_arduino_state_send = 0.0
last_sent_packet = None


def receive_external_data():
    """Gazebo LANE 0/1 + Arduino DIST 값을 최신 상태로 갱신."""
    global lane_flag, distance_cm

    # Gazebo lane UDP
    while True:
        try:
            data, _ = lane_socket.recvfrom(1024)
        except BlockingIOError:
            break
        except Exception:
            break

        text = data.decode(
            "utf-8",
            errors="ignore"
        ).strip()

        if text == "LANE:1":
            lane_flag = 1
        elif text == "LANE:0":
            lane_flag = 0

    # Arduino distance serial
    if ARDUINO_CONNECTED:
        try:
            while arduino.in_waiting > 0:
                line = arduino.readline().decode(
                    "utf-8",
                    errors="ignore"
                ).strip()

                match = re.search(
                    r"(?:DIST:|Distance:\s*)"
                    r"([0-9]+(?:\.[0-9]+)?)",
                    line
                )

                if match:
                    distance_cm = float(
                        match.group(1)
                    )
        except Exception:
            pass


def send_arduino_states(
    drowsiness_report,
    yolo_report,
    color_report,
    risk_report,
    lane_state,
    distance_value,
    force=False
):
    """
    Python에서 인식한 상태를 Arduino로 각각 전송한다.

    DROWSY:0/1
    PHONE:0/1
    LANE:0/1

    상태 변화 시 즉시 전송하고,
    0.25초마다 heartbeat도 보낸다.
    """
    global last_arduino_state_send
    global last_sent_packet

    now = time.time()

    packet = build_serial_packet(
        drowsiness=drowsiness_report,
        yolo=yolo_report,
        color=color_report,
        risk=risk_report,
        lane_flag=lane_state,
        distance_cm=distance_value,
    )

    changed = (
        packet != last_sent_packet
    )

    heartbeat_due = (
        now - last_arduino_state_send
        >= ARDUINO_STATE_SEND_INTERVAL
    )

    if not (force or changed or heartbeat_due):
        return

    last_arduino_state_send = now
    last_sent_packet = packet

    if ARDUINO_CONNECTED:
        try:
            arduino.write(
                packet.encode("utf-8")
            )

            if changed or force:
                print(
                    "Python -> Arduino : "
                    f"{packet.strip()}"
                )

        except Exception as e:
            print(
                f"Arduino 전송 오류: {e}"
            )
    else:
        if changed or force:
            print(
                "Python Only -> "
                f"{packet.strip()}"
            )


def integrated_judgement(
    phone_use,
    drowsy,
    lane_flag,
    distance_cm
):
    """
    화면 표시용 통합 상태/행동요령 계산.
    실제 LED/부저/팬의 최종 출력 판단은 Arduino가 수행한다.

    즉시 경고:
    - PHONE USE -> DANGER
    - DROWSY -> DANGER
    - LANE:1 -> WARNING
    - DIST < 20cm -> DANGER

    복수의 major 위험이 동시에 발생하면 CRITICAL.
    """

    lane_departure = (
        lane_flag == 1
    )

    distance_danger = (
        distance_cm
        <
        DISTANCE_DANGER_CM
    )

    distance_warning = (
        DISTANCE_DANGER_CM
        <= distance_cm
        <
        DISTANCE_WARNING_CM
    )

    major_count = sum([
        bool(phone_use),
        bool(drowsy),
        bool(lane_departure),
        bool(distance_danger)
    ])

    # -----------------------------
    # 복합 위험
    # -----------------------------
    if major_count >= 2:

        status = "CRITICAL"
        output = "CRITICAL"

        reasons = []

        if phone_use:
            reasons.append("PHONE USE")

        if drowsy:
            reasons.append("DROWSINESS")

        if lane_departure:
            reasons.append("LANE DEPARTURE")

        if distance_danger:
            reasons.append("COLLISION RISK")

        reason = " + ".join(reasons)

        if lane_departure and distance_danger:
            action = "BRAKE NOW AND RETURN TO LANE"
        elif drowsy and lane_departure:
            action = "SLOW DOWN AND STOP SAFELY"
        elif phone_use and lane_departure:
            action = "PUT PHONE DOWN AND RETURN TO LANE"
        elif drowsy and distance_danger:
            action = "BRAKE AND STOP SAFELY"
        elif phone_use and distance_danger:
            action = "PUT PHONE DOWN AND BRAKE NOW"
        elif phone_use and drowsy:
            action = "PUT PHONE DOWN AND STOP SAFELY"
        else:
            action = "REDUCE SPEED AND STOP SAFELY"

    # -----------------------------
    # 휴대폰: 바로 경고
    # -----------------------------
    elif phone_use:

        status = "DANGER"
        reason = "PHONE USE"
        action = "PUT PHONE DOWN"
        output = "DANGER"

    # -----------------------------
    # 졸음: 바로 경고
    # -----------------------------
    elif drowsy:

        status = "DANGER"
        reason = "DROWSINESS"
        action = "TAKE A BREAK"
        output = "DANGER"

    # -----------------------------
    # 거리 위험
    # -----------------------------
    elif distance_danger:

        status = "DANGER"
        reason = "COLLISION RISK"
        action = "BRAKE NOW"
        output = "DANGER"

    # -----------------------------
    # 차선 1
    # DANGER / LANE LOST
    # -----------------------------
    elif lane_departure:

        status = "WARNING"
        reason = "LANE DEPARTURE"
        action = "RETURN TO LANE"
        output = "WARNING"

    # -----------------------------
    # 거리 주의
    # -----------------------------
    elif distance_warning:

        status = "WARNING"
        reason = "LOW SAFE DISTANCE"
        action = "KEEP SAFE DISTANCE"
        output = "WARNING"

    else:

        status = "SAFE"
        reason = "NORMAL"
        action = "NORMAL DRIVING"
        output = "SAFE"

    return (
        status,
        reason,
        action,
        output
    )


# =====================================================
# 7. YOLO 로드
# =====================================================

print("YOLO Loading...")

model = YOLO(
    YOLO_MODEL_PATH
)

print("YOLO Loaded")

# =====================================================
# 8. MediaPipe 기본 설정
# =====================================================

BaseOptions = mp.tasks.BaseOptions

# =====================================================
# 9. Face Landmarker
# =====================================================

FaceLandmarker = (
    mp.tasks.vision.FaceLandmarker
)

FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)

face_options = FaceLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=FACE_MODEL_PATH
    ),

    num_faces=1
)

face_detector = (
    FaceLandmarker.create_from_options(
        face_options
    )
)

print("Face Landmarker Loaded")

# =====================================================
# 10. Hand Landmarker
# =====================================================

HandLandmarker = (
    mp.tasks.vision.HandLandmarker
)

HandLandmarkerOptions = (
    mp.tasks.vision.HandLandmarkerOptions
)

hand_options = HandLandmarkerOptions(

    base_options=BaseOptions(
        model_asset_path=HAND_MODEL_PATH
    ),

    num_hands=2,

    min_hand_detection_confidence=0.5,

    min_hand_presence_confidence=0.5,

    min_tracking_confidence=0.5
)

hand_detector = (
    HandLandmarker.create_from_options(
        hand_options
    )
)

print("Hand Landmarker Loaded")

# =====================================================
# 11. 카메라
# =====================================================

cap = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW
)

if not cap.isOpened():

    print("Camera Error")

    face_detector.close()
    hand_detector.close()

    exit()

print("Camera Connected")

# =====================================================
# 12. 개인화 변수
# =====================================================

calibration_values = {

    "CENTER": None,
    "LEFT": None,
    "RIGHT": None
}

# 현재 측정 중인 방향
calibration_mode = None

# 측정 시작 시간
calibration_start = None

# 측정 중 얻은 gaze ratio
calibration_samples = []

# 개인화 완료 여부
calibration_complete = False

# 개인 임계값
low_boundary = None
high_boundary = None

# =====================================================
# 13. 휴대폰 관련 시간 변수
# =====================================================

# 휴대폰 보유 시작
phone_hold_start = None

# 휴대폰 보유 시간
phone_hold_time = 0.0

# 휴대폰 응시 시작
gaze_phone_start = None

# 휴대폰 응시 시간
gaze_phone_time = 0.0

# 이벤트
phone_event_active = False
phone_event_count = 0

drowsy_measurement_name = None
drowsy_measurement_start = None
drowsy_left_samples, drowsy_right_samples = [], []
drowsy_results = {}
personal_ear_threshold = None
drowsy_closed_start = None
drowsy = False
ear = None

yolo_smoother = TemporalBinarySmoother()
drowsiness_monitor = DrowsinessMonitor()
color_analyzer = ColorAnalyzer()
risk_fusion = RiskFusion()
debug_logger = DebugStateLogger(debug=DEBUG_MODE)
drowsiness_report = drowsiness_monitor.last_report
yolo_report = {
    "raw_detected": False,
    "detected": False,
    "confidence": 0.0,
    "max_confidence": 0.0,
    "avg_confidence": 0.0,
    "hits": 0,
    "total": 0,
    "inference_ms": 0.0,
    "fps": 0.0,
}
color_report = {
    "color": "COLOR_UNKNOWN",
    "confidence": 0.0,
    "mask_ratio": 0.0,
    "brightness": 0.0,
    "mean_bgr": (0.0, 0.0, 0.0),
    "mean_hsv": (0.0, 0.0, 0.0),
    "low_light": False,
    "risk": False,
}
risk_report = {
    "state": "NORMAL",
    "raw_state": "NORMAL",
    "risk_score": 0,
    "reason": "NORMAL",
    "action": "NORMAL DRIVING",
    "lane_departure": False,
    "distance_warning": False,
    "distance_danger": False,
    "yolo_risk": False,
    "color_risk": False,
    "phone_use": False,
    "repeated_risk_count": 0,
}

# =====================================================
# 14. 안내
# =====================================================

print()
print("========================================")
print(" DRIVER PHONE MONITORING")
print("========================================")
print()
print("UNIFIED PERSONALIZATION")
print("----------------------------------------")
print("1 : CENTER OPEN")
print("2 : CENTER CLOSED")
print("3 : LEFT OPEN")
print("4 : LEFT CLOSED")
print("5 : RIGHT OPEN")
print("6 : RIGHT CLOSED")
print()
print("각 번호를 누른 뒤 5초간 자세를 유지하세요.")
print("OPEN 측정값은 EAR + GAZE 개인화에 함께 사용합니다.")
print("CLOSED 측정값은 EAR 졸음 개인화에 사용합니다.")
print()
print("q : quit")
print("========================================")
print()

# =====================================================
# 15. MAIN LOOP
# =====================================================

while True:

    loop_time = time.time()

    ret, frame = cap.read()

    if not ret:

        print("Frame Error")

        break

    # 화면 좌우반전
    frame = cv2.flip(
        frame,
        1
    )

    h, w, _ = frame.shape

    analysis_frame = frame.copy()

    # =================================================
    # 16. YOLO 휴대폰 검출
    # =================================================

    yolo_start = time.perf_counter()

    results = model.predict(

        analysis_frame,

        classes=[PHONE_CLASS_ID],

        conf=CONF_THRESHOLD,

        verbose=False
    )

    phone_detected = False
    phone_confidence = 0.0
    phone_box = None

    for result in results:

        if result.boxes is None:
            continue

        for box in result.boxes:

            confidence = float(
                box.conf[0]
            )

            x1, y1, x2, y2 = map(
                int,
                box.xyxy[0].tolist()
            )

            # 가장 confidence 높은 휴대폰 선택
            if confidence > phone_confidence:

                phone_detected = True

                phone_confidence = confidence

                phone_box = (
                    x1,
                    y1,
                    x2,
                    y2
                )

    yolo_inference_ms = (
        time.perf_counter()
        -
        yolo_start
    ) * 1000.0

    yolo_report = yolo_smoother.update(
        detected=phone_detected,
        confidence=phone_confidence,
        inference_ms=yolo_inference_ms,
        now=loop_time,
    )

    raw_phone_detected = phone_detected
    phone_detected = yolo_report["detected"]

    # =================================================
    # 17. MediaPipe 입력
    # =================================================

    rgb = cv2.cvtColor(
        analysis_frame,
        cv2.COLOR_BGR2RGB
    )

    mp_image = mp.Image(

        image_format=
        mp.ImageFormat.SRGB,

        data=rgb
    )

    # =================================================
    # 18. 얼굴 / 눈 검출
    # =================================================

    face_result = face_detector.detect(
        mp_image
    )

    gaze_ratio = None
    gaze_direction = "UNKNOWN"

    left_iris_px = None
    left_iris_py = None

    right_iris_px = None
    right_iris_py = None

    face_center_x = None

    if face_result.face_landmarks:

        face = (
            face_result.face_landmarks[0]
        )

        dleft, dright = [], []
        for idx in DROWSY_LEFT_EYE:
            lm = face[idx]
            pnt = (int(lm.x*w), int(lm.y*h))
            dleft.append(pnt)
        for idx in DROWSY_RIGHT_EYE:
            lm = face[idx]
            pnt = (int(lm.x*w), int(lm.y*h))
            dright.append(pnt)

        left_ear = calculate_ear(dleft)
        right_ear = calculate_ear(dright)
        ear = (left_ear + right_ear) / 2.0

        if drowsy_measurement_name is not None:
            drowsy_left_samples.append(left_ear)
            drowsy_right_samples.append(right_ear)
            elapsed_d = time.time() - drowsy_measurement_start
            if elapsed_d >= DROWSY_MEASURE_TIME and len(drowsy_left_samples) > 5:
                drowsy_results[drowsy_measurement_name] = {
                    "left": statistics.mean(drowsy_left_samples),
                    "right": statistics.mean(drowsy_right_samples)
                }
                print("DROWSY CAL SAVED:", drowsy_measurement_name)
                drowsy_measurement_name = None
                drowsy_measurement_start = None
                drowsy_left_samples, drowsy_right_samples = [], []

                if all(name in drowsy_results for name in DROWSY_REQUIRED):
                    opens, closes = [], []
                    for name, vals in drowsy_results.items():
                        value = (vals["left"] + vals["right"]) / 2.0
                        (opens if name.endswith("_OPEN") else closes).append(value)
                    open_mean = statistics.mean(opens)
                    closed_mean = statistics.mean(closes)
                    personal_ear_threshold = (open_mean + closed_mean) / 2.0
                    print(f"DROWSY CAL COMPLETE | threshold={personal_ear_threshold:.4f}")

        if personal_ear_threshold is not None and drowsy_measurement_name is None:
            eye_closed = (
                ear
                <
                personal_ear_threshold
            )

            drowsiness_report = drowsiness_monitor.update(
                eye_closed=eye_closed,
                valid=True,
                now=loop_time,
            )

            drowsy = (
                drowsiness_report["state"]
                in
                ("DROWSY", "CRITICAL")
            )

        # =============================================
        # 얼굴 중심
        # =============================================

        face_left = face[234]
        face_right = face[454]

        face_center_x = int(

            (
                face_left.x
                +
                face_right.x
            )

            / 2

            * w
        )

        # =============================================
        # 홍채가 있는 경우
        # =============================================

        if len(face) >= 478:

            # =========================================
            # 왼쪽 눈 ratio
            # =========================================

            left_ratio = get_eye_ratio(

                face,

                LEFT_IRIS,

                LEFT_EYE_CORNERS
            )

            # =========================================
            # 오른쪽 눈 ratio
            # =========================================

            right_ratio = get_eye_ratio(

                face,

                RIGHT_IRIS,

                RIGHT_EYE_CORNERS
            )

            # =========================================
            # 양쪽 평균
            # =========================================

            if (
                left_ratio is not None
                and
                right_ratio is not None
            ):

                gaze_ratio = (

                    left_ratio
                    +
                    right_ratio

                ) / 2.0

            # =========================================
            # 홍채 중심 좌표
            # =========================================

            left_x, left_y = (
                get_iris_center(
                    face,
                    LEFT_IRIS
                )
            )

            right_x, right_y = (
                get_iris_center(
                    face,
                    RIGHT_IRIS
                )
            )

            left_iris_px = int(
                left_x * w
            )

            left_iris_py = int(
                left_y * h
            )

            right_iris_px = int(
                right_x * w
            )

            right_iris_py = int(
                right_y * h
            )


    if not face_result.face_landmarks:
        ear = None
        drowsy_closed_start = None
        drowsy = False
        drowsiness_report = drowsiness_monitor.update(
            eye_closed=False,
            valid=False,
            now=loop_time,
        )
    elif personal_ear_threshold is None or drowsy_measurement_name is not None:
        drowsiness_report = drowsiness_monitor.update(
            eye_closed=False,
            valid=False,
            now=loop_time,
        )
        drowsy = False

    # =================================================
    # 19. 키보드 개인화 측정 중
    # =================================================

    if calibration_mode is not None:

        if gaze_ratio is not None:

            # 현재 gaze 값 저장
            calibration_samples.append(
                gaze_ratio
            )

            elapsed = (

                time.time()

                -

                calibration_start
            )

            remaining = max(

                0,

                CALIBRATION_TIME
                -
                elapsed
            )


            # =========================================
            # 2초 측정 완료
            # =========================================

            if (
                elapsed >= CALIBRATION_TIME

                and

                len(calibration_samples) > 5
            ):

                average_ratio = (

                    sum(calibration_samples)

                    /

                    len(calibration_samples)
                )

                calibration_values[
                    calibration_mode
                ] = average_ratio

                print()
                print(
                    "=============================="
                )

                print(
                    f"{calibration_mode} SAVED"
                )

                print(
                    f"VALUE = {average_ratio:.4f}"
                )

                print(
                    "=============================="
                )
                print()

                calibration_mode = None

                calibration_start = None

                calibration_samples = []

    # =================================================
    # 20. 1 / 2 / 3 모두 저장됐는지 확인
    # =================================================

    if (
        calibration_values["CENTER"]
        is not None

        and

        calibration_values["LEFT"]
        is not None

        and

        calibration_values["RIGHT"]
        is not None

        and

        not calibration_complete
    ):

        center_value = (
            calibration_values[
                "CENTER"
            ]
        )

        left_value = (
            calibration_values[
                "LEFT"
            ]
        )

        right_value = (
            calibration_values[
                "RIGHT"
            ]
        )

        # CENTER ↔ LEFT 중간
        boundary_left_center = (

            left_value
            +
            center_value

        ) / 2.0

        # CENTER ↔ RIGHT 중간
        boundary_center_right = (

            center_value
            +
            right_value

        ) / 2.0

        low_boundary = min(

            boundary_left_center,

            boundary_center_right
        )

        high_boundary = max(

            boundary_left_center,

            boundary_center_right
        )

        calibration_complete = True

        print()
        print("================================")
        print("CALIBRATION COMPLETE")
        print("================================")

        print(
            f"LEFT   = {left_value:.4f}"
        )

        print(
            f"CENTER = {center_value:.4f}"
        )

        print(
            f"RIGHT  = {right_value:.4f}"
        )

        print("--------------------------------")

        print(
            f"LOW BOUNDARY  = "
            f"{low_boundary:.4f}"
        )

        print(
            f"HIGH BOUNDARY = "
            f"{high_boundary:.4f}"
        )

        print("================================")
        print()

    # =================================================
    # 21. 개인화 시선 방향 판단
    # =================================================

    if (
        calibration_complete
        and
        gaze_ratio is not None
    ):

        left_value = (
            calibration_values["LEFT"]
        )

        right_value = (
            calibration_values["RIGHT"]
        )

        # =============================================
        # LEFT를 볼 때 ratio가 더 작은 경우
        # =============================================

        if left_value < right_value:

            if gaze_ratio < low_boundary:

                gaze_direction = "LEFT"

            elif gaze_ratio > high_boundary:

                gaze_direction = "RIGHT"

            else:

                gaze_direction = "CENTER"

        # =============================================
        # 반대 방향으로 값이 나오는 카메라
        # =============================================

        else:

            if gaze_ratio > high_boundary:

                gaze_direction = "LEFT"

            elif gaze_ratio < low_boundary:

                gaze_direction = "RIGHT"

            else:

                gaze_direction = "CENTER"

    # =================================================
    # 22. 손 검출
    # =================================================

    hand_result = hand_detector.detect(
        mp_image
    )

    hand_detected = False

    hand_near_phone = False

    min_hand_phone_distance = None

    closest_hand_point = None

    # =================================================
    # 23. 휴대폰 중심/크기
    # =================================================

    phone_center_x = None
    phone_center_y = None

    hand_distance_threshold = None

    if phone_box is not None:

        x1, y1, x2, y2 = phone_box

        phone_center_x = (
            x1 + x2
        ) // 2

        phone_center_y = (
            y1 + y2
        ) // 2

        phone_width = (
            x2 - x1
        )

        phone_height = (
            y2 - y1
        )

        phone_size = max(

            phone_width,

            phone_height
        )

        # 휴대폰 크기에 따라 손 거리 기준 자동 조정
        hand_distance_threshold = (

            phone_size

            *

            HAND_DISTANCE_RATIO
        )

    # =================================================
    # 24. 손 좌표 처리
    # =================================================

    if hand_result.hand_landmarks:

        hand_detected = True

        for hand_index, hand in enumerate(
            hand_result.hand_landmarks
        ):

            # =========================================
            # 손 21개 랜드마크
            # =========================================

            for landmark_id, lm in enumerate(
                hand
            ):

                hx = int(
                    lm.x * w
                )

                hy = int(
                    lm.y * h
                )

            # =========================================
            # 주요 손 좌표
            # =========================================

            for landmark_id in (
                IMPORTANT_HAND_POINTS
            ):

                lm = hand[
                    landmark_id
                ]

                hx = int(
                    lm.x * w
                )

                hy = int(
                    lm.y * h
                )

                # =====================================
                # 손 ↔ 휴대폰 거리
                # =====================================

                if (
                    phone_center_x is not None

                    and

                    phone_center_y is not None
                ):

                    distance = point_distance(

                        hx,
                        hy,

                        phone_center_x,
                        phone_center_y
                    )

                    # 최소 거리 저장
                    if (
                        min_hand_phone_distance
                        is None

                        or

                        distance
                        <
                        min_hand_phone_distance
                    ):

                        min_hand_phone_distance = (
                            distance
                        )

                        closest_hand_point = (
                            hx,
                            hy
                        )

                    # 휴대폰 근처 손
                    if (
                        distance
                        <
                        hand_distance_threshold
                    ):

                        hand_near_phone = True


    # =================================================
    # 26. 휴대폰을 손에 들고 있는지
    # =================================================

    phone_in_hand = (

        phone_detected

        and

        hand_detected

        and

        hand_near_phone
    )

    # =================================================
    # 27. 휴대폰 보유시간
    # =================================================

    if phone_in_hand:

        if phone_hold_start is None:

            phone_hold_start = (
                time.time()
            )

        phone_hold_time = (

            time.time()

            -

            phone_hold_start
        )

    else:

        phone_hold_start = None

        phone_hold_time = 0.0

    # =================================================
    # 28. 휴대폰 방향
    # =================================================

    phone_direction = "UNKNOWN"

    if (
        phone_center_x is not None

        and

        face_center_x is not None
    ):

        # 얼굴 중심 기준 ±10%
        center_margin = (
            w * 0.10
        )

        if (
            phone_center_x

            <

            face_center_x
            -
            center_margin
        ):

            phone_direction = "LEFT"

        elif (
            phone_center_x

            >

            face_center_x
            +
            center_margin
        ):

            phone_direction = "RIGHT"

        else:

            phone_direction = "CENTER"

    # =================================================
    # 29. 휴대폰 방향을 보고 있는가?
    # =================================================

    looking_at_phone = False

    if (
        calibration_complete

        and

        phone_detected

        and

        gaze_direction != "UNKNOWN"

        and

        phone_direction != "UNKNOWN"
    ):

        if (
            gaze_direction
            ==
            phone_direction
        ):

            looking_at_phone = True

    # =================================================
    # 30. 휴대폰 응시 시간
    # =================================================

    if looking_at_phone:

        if gaze_phone_start is None:

            gaze_phone_start = (
                time.time()
            )

        gaze_phone_time = (

            time.time()

            -

            gaze_phone_start
        )

    else:

        gaze_phone_start = None

        gaze_phone_time = 0.0

    # =================================================
    # 31. 각각의 조건
    # =================================================

    hold_condition = (

        phone_hold_time

        >=

        HOLD_TIME_THRESHOLD
    )

    gaze_condition = (

        gaze_phone_time

        >=

        GAZE_TIME_THRESHOLD
    )

    # =================================================
    # 32. 점수
    # =================================================

    phone_score = 0

    # YOLO 휴대폰
    if phone_detected:

        phone_score += 2

    # 손이 휴대폰 근처
    if hand_near_phone:

        phone_score += 2

    # 1.5초 이상 들고 있음
    if hold_condition:

        phone_score += 2

    # 1초 이상 휴대폰 방향 응시
    if gaze_condition:

        phone_score += 1

    # =================================================
    # 33. 최종 PHONE USE
    # =====================================================
    #
    # 핵심 조건:
    #
    # 1. 개인화 완료
    # 2. YOLO 휴대폰 검출
    # 3. 손이 휴대폰 근처
    # 4. 1.5초 이상 보유
    # 5. 1초 이상 휴대폰 방향 응시
    #
    # 전부 만족해야 PHONE USE
    # =================================================

    phone_use = (

        calibration_complete

        and

        phone_detected

        and

        hand_near_phone

        and

        hold_condition

        and

        gaze_condition
    )

    color_report = color_analyzer.analyze(
        analysis_frame,
        phone_box
    )

    # =================================================
    # 34. 이벤트 카운트
    # =================================================

    if phone_use:

        if not phone_event_active:

            phone_event_count += 1

            phone_event_active = True

            print()
            print("================================")

            print(
                f"PHONE USE EVENT "
                f"#{phone_event_count}"
            )

            print(
                f"YOLO Confidence : "
                f"{phone_confidence:.2f}"
            )

            print(
                f"Hold Time : "
                f"{phone_hold_time:.1f}s"
            )

            print(
                f"Gaze Time : "
                f"{gaze_phone_time:.1f}s"
            )

            print(
                f"Gaze : "
                f"{gaze_direction}"
            )

            print(
                f"Phone Direction : "
                f"{phone_direction}"
            )

            print(
                f"Score : "
                f"{phone_score}/7"
            )

            print("================================")
            print()

    else:

        # 휴대폰을 놓았을 때
        # 새로운 이벤트 허용
        if not phone_in_hand:

            phone_event_active = False


    # =================================================
    # Gazebo + Arduino + 졸음 + 휴대폰 통합 판단
    # =================================================

    receive_external_data()

    risk_report = risk_fusion.update(
        drowsiness=drowsiness_report,
        yolo=yolo_report,
        color=color_report,
        phone_use=phone_use,
        lane_flag=lane_flag,
        distance_cm=distance_cm,
        now=loop_time,
    )

    driver_status = risk_report["state"]
    driver_reason = risk_report["reason"]
    driver_action = risk_report["action"]
    driver_message = driver_action

    debug_logger.log(
        drowsiness=drowsiness_report,
        yolo=yolo_report,
        color=color_report,
        risk=risk_report,
        now=loop_time,
    )

    # Arduino가 DROWSY/PHONE/LANE + 자체 거리센서로
    # LED/부저/팬 최종 판단을 수행한다.
    send_arduino_states(
        drowsiness_report=drowsiness_report,
        yolo_report=yolo_report,
        color_report=color_report,
        risk_report=risk_report,
        lane_state=lane_flag,
        distance_value=distance_cm,
    )

    # =================================================
    # 35. 휴대폰 Bounding Box
    # =================================================

    if phone_box is not None:

        x1, y1, x2, y2 = phone_box

        cv2.rectangle(

            frame,

            (
                x1,
                y1
            ),

            (
                x2,
                y2
            ),

            (0, 0, 255),

            3
        )

        cv2.putText(

            frame,

            f"PHONE {phone_confidence:.2f}",

            (
                x1,
                max(
                    25,
                    y1 - 10
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 0, 255),

            2
        )

    # =================================================
    # 36. 상태
    # =================================================

    if phone_use:

        status = "PHONE USE"

        status_color = (
            0,
            0,
            255
        )

    elif phone_in_hand:

        status = "PHONE IN HAND"

        status_color = (
            0,
            165,
            255
        )

    elif phone_detected:

        status = "PHONE DETECTED"

        status_color = (
            0,
            255,
            255
        )

    else:

        status = "NORMAL"

        status_color = (
            0,
            255,
            0
        )

    # =================================================
    # FINAL V2 - 최소 UI (왼쪽 정렬 / 배경 없음)
    # =================================================
    ui_x = 20
    ui_y = 35

    main_color = (0, 255, 0) if driver_status == "NORMAL" else (0, 0, 255)

    cv2.putText(
        frame, f"DRIVER STATUS: {driver_status}",
        (ui_x, ui_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.62, main_color, 2
    )

    cv2.putText(
        frame, f"DROWSY: {drowsiness_report['state']} ({drowsiness_report['score']})",
        (ui_x, ui_y + 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
    )

    cv2.putText(
        frame, f"YOLO: {yolo_report['hits']}/{yolo_report['total']} {yolo_report['confidence']:.2f}",
        (ui_x, ui_y + 57),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
    )

    cv2.putText(
        frame, f"PERCLOS: {drowsiness_report['perclos']:.2f}  GAZE: {gaze_phone_time:.1f}s",
        (ui_x, ui_y + 84),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
    )


    cv2.putText(
        frame, f"COLOR: {color_report['color']} {color_report['confidence']:.2f}",
        (ui_x, ui_y + 111),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48,
        (0, 255, 255) if lane_flag else (255, 255, 255), 1
    )

    cv2.putText(
        frame, f"LANE: {lane_flag}  DIST: {distance_cm:.1f} cm",
        (ui_x, ui_y + 138),
        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
    )

    cv2.putText(
        frame, f"ACTION: {driver_action}",
        (ui_x, ui_y + 165),
        cv2.FONT_HERSHEY_SIMPLEX, 0.46,
        (0, 255, 255) if driver_status != "NORMAL" else (255, 255, 255), 1
    )

    # 1~6 개인화 전체 목록
    cal_order = [
        ("CENTER_OPEN",   "1. CENTER - EYES OPEN"),
        ("CENTER_CLOSED", "2. CENTER - EYES CLOSED"),
        ("LEFT_OPEN",     "3. LEFT - EYES OPEN"),
        ("LEFT_CLOSED",   "4. LEFT - EYES CLOSED"),
        ("RIGHT_OPEN",    "5. RIGHT - EYES OPEN"),
        ("RIGHT_CLOSED",  "6. RIGHT - EYES CLOSED"),
    ]

    completed_count = sum(
        1 for name, _ in cal_order if name in drowsy_results
    )

    next_index = None
    for i, (name, _) in enumerate(cal_order):
        if name not in drowsy_results:
            next_index = i
            break

    cal_y = ui_y + 205

    cv2.putText(
        frame, "PERSONALIZATION",
        (ui_x, cal_y),
        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2
    )

    for i, (name, label) in enumerate(cal_order):
        row_y = cal_y + 27 + i * 23

        if name in drowsy_results:
            prefix = "[OK] "
            color = (0, 255, 0)
        elif drowsy_measurement_name == name:
            prefix = "[NOW] "
            color = (0, 255, 255)
        elif next_index == i:
            prefix = ">> "
            color = (0, 255, 255)
        else:
            prefix = "   "
            color = (230, 230, 230)

        cv2.putText(
            frame, prefix + label,
            (ui_x, row_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, color, 1
        )

    info_y = cal_y + 27 + 6 * 23 + 12

    if completed_count == 6:
        info_text = "PERSONALIZATION COMPLETE"
        info_color = (0, 255, 0)
    elif drowsy_measurement_name is not None:
        elapsed_ui = time.time() - drowsy_measurement_start
        remain_ui = max(0.0, DROWSY_MEASURE_TIME - elapsed_ui)
        info_text = f"MEASURING... {remain_ui:.1f}s"
        info_color = (0, 255, 255)
    else:
        info_text = f"NEXT: PRESS {next_index + 1}" if next_index is not None else ""
        info_color = (0, 255, 255)

    if info_text:
        cv2.putText(
            frame, info_text,
            (ui_x, info_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.47, info_color, 2
        )

    # =================================================
    # 통합 행동요령 큰 경고
    # =================================================

    if driver_status in (
        "DROWSY",
        "CRITICAL"
    ) and not phone_use:

        cv2.putText(
            frame,
            driver_action,
            (30, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (0, 0, 255),
            2
        )

    elif (
        driver_status == "CAUTION"
        and lane_flag == 1
    ):

        cv2.putText(
            frame,
            "LANE WARNING - RETURN TO LANE",
            (30, h - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.68,
            (0, 255, 255),
            2
        )

    # =================================================
    # 43. PHONE USE 경고
    # =================================================

    if phone_use:

        cv2.putText(

            frame,

            "WARNING!",

            (
                30,
                h - 100
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            1.3,

            (0, 0, 255),

            4
        )

        cv2.putText(

            frame,

            "PHONE USE DETECTED!",

            (
                30,
                h - 60
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (0, 0, 255),

            3
        )

        cv2.putText(

            frame,

            "PUT PHONE DOWN!",

            (
                30,
                h - 25
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.9,

            (0, 255, 255),

            3
        )

    # =================================================
    # 44. 화면 출력
    # =================================================

    cv2.imshow(

        "Personalized Phone Monitoring",

        frame
    )

    # =================================================
    # 45. 키보드 입력
    # =================================================

    key = cv2.waitKey(1) & 0xFF

    # =============================================
    # 1 = CENTER
    # =============================================

    if False and key == ord("1"):

        calibration_mode = "CENTER"

        calibration_start = (
            time.time()
        )

        calibration_samples = []

        # 다시 측정할 수도 있으므로
        calibration_complete = False

        print()
        print("==============================")
        print("CENTER CALIBRATION")
        print("==============================")
        print("정면을 보세요.")
        print("2초간 측정합니다.")
        print("==============================")
        print()

    # =============================================
    # 2 = LEFT
    # =============================================

    elif False and key == ord("2"):

        calibration_mode = "LEFT"

        calibration_start = (
            time.time()
        )

        calibration_samples = []

        calibration_complete = False

        print()
        print("==============================")
        print("LEFT CALIBRATION")
        print("==============================")
        print("고개 고정!")
        print("눈만 왼쪽을 보세요.")
        print("2초간 측정합니다.")
        print("==============================")
        print()

    # =============================================
    # 3 = RIGHT
    # =============================================

    elif False and key == ord("3"):

        calibration_mode = "RIGHT"

        calibration_start = (
            time.time()
        )

        calibration_samples = []

        calibration_complete = False

        print()
        print("==============================")
        print("RIGHT CALIBRATION")
        print("==============================")
        print("고개 고정!")
        print("눈만 오른쪽을 보세요.")
        print("2초간 측정합니다.")
        print("==============================")
        print()

    # 1~6 = 통합 개인화
    elif key in DROWSY_CAL_ITEMS:
        drowsy_measurement_name = DROWSY_CAL_ITEMS[key]
        drowsy_measurement_start = time.time()
        drowsy_left_samples, drowsy_right_samples = [], []

        # 눈 뜬 자세(1,3,5)는 같은 측정 동안 gaze ratio도 저장한다.
        if drowsy_measurement_name.endswith("_OPEN"):
            calibration_mode = drowsy_measurement_name.split("_")[0]
            calibration_start = drowsy_measurement_start
            calibration_samples = []
        else:
            calibration_mode = None
            calibration_start = None
            calibration_samples = []

        print(f"CAL START: {drowsy_measurement_name} (5 sec)")

    # q = 종료
    elif key == ord("q"):
        break

# =====================================================
# 46. 종료
# =====================================================

try:
    send_arduino_states(
        drowsiness_report=drowsiness_monitor.update(
            eye_closed=False,
            valid=False,
            now=time.time(),
        ),
        yolo_report={
            **yolo_report,
            "detected": False,
            "raw_detected": False,
            "confidence": 0.0,
        },
        color_report={
            **color_report,
            "risk": False,
        },
        risk_report={
            **risk_report,
            "state": "NORMAL",
            "risk_score": 0,
            "phone_use": False,
        },
        lane_state=0,
        distance_value=distance_cm,
        force=True
    )
except Exception:
    pass

try:
    lane_socket.close()
except Exception:
    pass

try:
    if ARDUINO_CONNECTED and arduino is not None:
        arduino.close()
except Exception:
    pass

cap.release()

face_detector.close()

hand_detector.close()

cv2.destroyAllWindows()

print()
print("================================")
print("FINAL RESULT")
print("================================")

print(
    f"Total Phone Events : "
    f"{phone_event_count}"
)

print("================================")
