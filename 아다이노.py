"""
Driver Monitoring System (v2)
- Drowsiness: EAR + continuous eye-closed time + closure frequency
- Gaze: iris position -> LEFT/CENTER/RIGHT
- Phone: fine-tuned YOLO primary + YOLO11 auxiliary + hand proximity + wrist angle + hold time
- No PERCLOS
- With Arduino/Gazebo integration
"""
import cv2
import math
import time
import statistics
import socket
import os
import threading
from collections import deque

import mediapipe as mp
from ultralytics import YOLO

try:
    import serial
except Exception:
    serial = None

# ============================================================
# Settings
# ============================================================
CAMERA_INDEX = 0

# YOLO dual-model phone detection
# Primary: fine-tuned best.pt phone class
# Auxiliary: original YOLO11n COCO phone class
PRIMARY_YOLO_MODEL = "best.pt"
PRIMARY_PHONE_CLASS_ID = 0

AUX_YOLO_MODEL = "yolo11n.pt"
AUX_PHONE_CLASS_ID = 67

YOLO_CONFIDENCE = 0.35

# Dual-model rescue settings
BEST_MEMORY_SEC = 0.8
YOLO11_RESCUE_IOU = 0.30

if not os.path.exists(PRIMARY_YOLO_MODEL):
    raise SystemExit(
        "Missing yolo11n.pt. Put yolo11n.pt in the same folder as this script."
    )

if not os.path.exists(AUX_YOLO_MODEL):
    raise SystemExit(
        "Missing best.pt. Put best.pt in the same folder as this script."
    )

print(f"✓ Primary YOLO model: {PRIMARY_YOLO_MODEL}")
print(f"✓ Auxiliary YOLO model: {AUX_YOLO_MODEL}")

# Phone usage
HAND_DISTANCE_RATIO = 0.90
PHONE_HOLD_SEC = 1.5

# Hand orientation angle used as phone-holding posture
PHONE_WRIST_ANGLE_MIN = 45.0
PHONE_WRIST_ANGLE_MAX = 135.0

# Drowsiness
CALIBRATION_SEC = 2.0
EYE_CLOSED_CAUTION_SEC = 1.0
EYE_CLOSED_DROWSY_SEC = 2.0
EYE_CLOSED_CRITICAL_SEC = 4.0

BLINK_WINDOW_SEC = 30.0
BLINK_CAUTION_COUNT = 12
BLINK_MIN_CLOSED_SEC = 0.08

# MediaPipe landmarks
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]
LEFT_EYE_CORNERS = [33, 133]
RIGHT_EYE_CORNERS = [362, 263]
IMPORTANT_HAND_POINTS = [0, 4, 8, 12, 16, 20]

# Calibration
CAL_ITEMS = {
    ord("1"): "CENTER_OPEN",
    ord("2"): "CENTER_CLOSED",
    ord("3"): "LEFT_OPEN",
    ord("4"): "LEFT_CLOSED",
    ord("5"): "RIGHT_OPEN",
    ord("6"): "RIGHT_CLOSED",
}
CAL_REQUIRED = list(CAL_ITEMS.values())

# Arduino
try:
    from safety_config import COM_PORT, BAUD_RATE, ARDUINO_STATE_SEND_INTERVAL
except:
    COM_PORT = "COM4"
    BAUD_RATE = 115200
    ARDUINO_STATE_SEND_INTERVAL = 0.25

# Force actual Arduino serial settings for this setup.
# Overrides old safety_config values if they exist.
COM_PORT = "COM4"
BAUD_RATE = 115200

# Gazebo
try:
    from safety_config import LANE_UDP_PORT, DISTANCE_DANGER_CM, DISTANCE_WARNING_CM
except:
    LANE_UDP_PORT = 5005
    DISTANCE_DANGER_CM = 20.0
    DISTANCE_WARNING_CM = 60.0

# ============================================================
# Utility Functions
# ============================================================
def point_distance(x1, y1, x2, y2):
    return math.hypot(x2 - x1, y2 - y1)


def box_iou(box_a, box_b):
    """IoU for (x1, y1, x2, y2) boxes."""
    if box_a is None or box_b is None:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter

    if union <= 0:
        return 0.0

    return inter / union


def calculate_wrist_angle(hand, w, h):
    """Estimate hand orientation from wrist(0) to middle-finger MCP(9)."""
    wrist = hand[0]
    middle_mcp = hand[9]

    wx, wy = wrist.x * w, wrist.y * h
    mx, my = middle_mcp.x * w, middle_mcp.y * h

    dx = mx - wx
    dy = wy - my

    if abs(dx) < 1e-6 and abs(dy) < 1e-6:
        return None

    angle = abs(math.degrees(math.atan2(dy, dx)))
    if angle > 180:
        angle = 360 - angle

    return angle


def calculate_ear(face, indices, w, h):
    """Calculate Eye Aspect Ratio"""
    pts = []
    for idx in indices:
        lm = face[idx]
        pts.append((int(lm.x * w), int(lm.y * h)))

    v1 = point_distance(*pts[1], *pts[5])
    v2 = point_distance(*pts[2], *pts[4])
    horizontal = point_distance(*pts[0], *pts[3])

    if horizontal <= 1e-6:
        return 0.0, pts

    ear = (v1 + v2) / (2.0 * horizontal)
    return ear, pts


def get_iris_center(face, indices):
    """Get iris center from landmarks"""
    x = sum(face[i].x for i in indices) / len(indices)
    y = sum(face[i].y for i in indices) / len(indices)
    return x, y


def get_eye_ratio(face, iris_indices, corner_indices):
    """Get gaze ratio (0=left, 0.5=center, 1=right)"""
    iris_x, _ = get_iris_center(face, iris_indices)

    x1 = face[corner_indices[0]].x
    x2 = face[corner_indices[1]].x

    eye_left = min(x1, x2)
    eye_right = max(x1, x2)
    eye_width = eye_right - eye_left

    if eye_width < 0.001:
        return None

    return (iris_x - eye_left) / eye_width


def put_text(frame, text, y, color=(255, 255, 255), scale=0.55, thickness=1):
    """Standardized text rendering"""
    cv2.putText(
        frame, text, (20, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale, color, thickness,
        cv2.LINE_AA,
    )


def state_color(state):
    """Color code for status"""
    if state in (
        "DROWSY",
        "CRITICAL",
        "PHONE USE",
        "LANE WARNING",
        "WARNING",
    ):
        return (0, 0, 255)
    if "CAUTION" in state or state == "PHONE IN HAND":
        return (0, 255, 255)
    return (0, 255, 0)


def put_flat_text(frame, text, x, y, color=(255, 255, 255), scale=0.55, thickness=1):
    """Flat, high-readability text: no 3D shadow."""
    cv2.putText(
        frame,
        text,
        (x, y),
        cv2.FONT_HERSHEY_DUPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


# ============================================================
# Arduino Serial Handler
# ============================================================
class ArduinoHandler:
    """
    Clean serial transport.

    Python -> Arduino:
        $drowsy,phone,lane,0

    Arduino -> Python:
        @D,0   safe
        @D,1   distance warning
        @D,2   distance danger

    A dedicated RX thread continuously reads Arduino messages so
    camera/YOLO frame timing cannot starve serial reception.
    """

    def __init__(self, port=COM_PORT, baud=BAUD_RATE):
        self.port = port
        self.baud = baud
        self.ser = None
        self.last_send = 0.0

        self.distance_risk_level = 0
        self.last_printed_distance_risk = None

        self._running = False
        self._rx_thread = None

        self.try_connect()

    def try_connect(self):
        if serial is None:
            print("⚠ pyserial is not available")
            return

        try:
            self.ser = serial.Serial(
                self.port,
                self.baud,
                timeout=0.2,
                write_timeout=0.2,
            )

            # UNO resets when the COM port opens.
            time.sleep(2.0)

            # Do not flush after Arduino starts transmitting.
            # Just begin the reader thread immediately.
            self._running = True
            self._rx_thread = threading.Thread(
                target=self._rx_loop,
                daemon=True,
            )
            self._rx_thread.start()

            print(
                f"✓ Arduino connected: {self.port} @ {self.baud}"
            )

        except Exception as e:
            print(f"⚠ Arduino connection failed: {e}")
            self.ser = None

    def _rx_loop(self):
        while self._running:
            if self.ser is None or not self.ser.is_open:
                time.sleep(0.05)
                continue

            try:
                raw = self.ser.readline()

                if not raw:
                    continue

                line = raw.decode(
                    "utf-8",
                    errors="ignore",
                ).strip()

                if not line:
                    continue

                # New clean ultrasonic protocol:
                # @D,0 / @D,1 / @D,2
                if line.startswith("@D,"):
                    parts = line.split(",")

                    if len(parts) == 2:
                        try:
                            level = int(parts[1])
                        except ValueError:
                            continue

                        if level in (0, 1, 2):
                            self.distance_risk_level = level

                            if level != self.last_printed_distance_risk:
                                print(f"[DIST RX] {level}")
                                self.last_printed_distance_risk = level

            except Exception as e:
                if self._running:
                    print(f"[ARDUINO RX ERROR] {e}")
                time.sleep(0.1)

    def send_state(self, drowsy, phone, lane, distance_cm):
        if self.ser is None or not self.ser.is_open:
            return

        now = time.monotonic()

        if now - self.last_send < ARDUINO_STATE_SEND_INTERVAL:
            return

        drowsy_flag = 1 if drowsy else 0
        phone_flag = 1 if phone else 0
        lane_flag = 1 if lane else 0

        # Distance is measured on Arduino itself.
        packet = (
            f"${drowsy_flag},"
            f"{phone_flag},"
            f"{lane_flag},0\n"
        )

        try:
            self.ser.write(packet.encode("utf-8"))
            self.last_send = now
        except Exception as e:
            print(f"Arduino send error: {e}")

    def get_distance_risk_level(self):
        return self.distance_risk_level

    def close(self):
        self._running = False

        if self._rx_thread is not None:
            self._rx_thread.join(timeout=0.5)

        if self.ser is not None and self.ser.is_open:
            self.ser.close()


# ============================================================
# Gazebo UDP Handler
# ============================================================
class GazeboHandler:
    """
    Receive binary lane state from WSL lane detector.

    LANE:1 = DANGER or LANE LOST
    LANE:0 = WARNING or NORMAL
    """
    def __init__(self, port=LANE_UDP_PORT):
        self.port = port
        self.current_lane = 0
        self.last_received = 0.0

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)

        try:
            self.sock.bind(("0.0.0.0", port))
            self.sock.setblocking(False)
            print(f"✓ Gazebo UDP listening: 0.0.0.0:{port}")
        except Exception as e:
            print(f"⚠ Gazebo UDP failed: {e}")
            self.sock = None

    def receive_lane(self):
        if self.sock is None:
            return self.current_lane

        while True:
            try:
                data, _ = self.sock.recvfrom(1024)
            except BlockingIOError:
                break
            except Exception:
                break

            msg = data.decode("utf-8", errors="ignore").strip()

            if msg == "LANE:1":
                self.current_lane = 1
                self.last_received = time.monotonic()
            elif msg == "LANE:0":
                self.current_lane = 0
                self.last_received = time.monotonic()

        # If sender disappears, clear stale lane risk after 1.5 s
        if self.last_received and time.monotonic() - self.last_received > 1.5:
            self.current_lane = 0

        return self.current_lane

    def get_rx_age(self):
        if not self.last_received:
            return None
        return max(0.0, time.monotonic() - self.last_received)

    def close(self):
        if self.sock:
            self.sock.close()


# ============================================================
# Main
# ============================================================
def main():
    print("Loading YOLO models...")
    primary_model = YOLO(PRIMARY_YOLO_MODEL)
    aux_model = YOLO(AUX_YOLO_MODEL)
    print("YOLO models loaded")

    # MediaPipe Tasks API (Python 3.12 compatible)
    # Uses the .task model files already present in the project folder.
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python import vision

    FACE_TASK_MODEL = "face_landmarker.task"
    HAND_TASK_MODEL = "hand_landmarker.task"

    if not os.path.exists(FACE_TASK_MODEL):
        raise SystemExit(
            f"Missing {FACE_TASK_MODEL}. Put it in the same folder as this script."
        )

    if not os.path.exists(HAND_TASK_MODEL):
        raise SystemExit(
            f"Missing {HAND_TASK_MODEL}. Put it in the same folder as this script."
        )

    face_options = vision.FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=FACE_TASK_MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
        min_tracking_confidence=0.5,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False,
    )
    face_mesh = vision.FaceLandmarker.create_from_options(face_options)

    hand_options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_TASK_MODEL),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    hands = vision.HandLandmarker.create_from_options(hand_options)

    use_tasks_api = True
    print("✓ Using MediaPipe Tasks API (Python 3.12)")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise SystemExit(f"Camera {CAMERA_INDEX} open failed. Try CAMERA_INDEX = 1 or 2.")

    # Initialize handlers
    arduino = ArduinoHandler()
    gazebo = GazeboHandler()

    # Calibration state
    cal_name = None
    cal_started = None
    cal_ear_samples = []
    cal_gaze_samples = []
    cal_results = {}
    gaze_calibration = {"CENTER": None, "LEFT": None, "RIGHT": None}
    personal_ear_threshold = None
    low_boundary = None
    high_boundary = None
    gaze_calibration_complete = False

    # Drowsiness state
    blink_events = deque()

    # Simple eye-state rule:
    # CLOSED only when EAR is very close to the calibrated fully-closed value.
    # Anything above that threshold is treated as OPEN.
    eye_was_closed = False
    closed_started = None
    eye_closed_threshold = None

    # YOLO fusion memory
    last_best_phone_box = None
    last_best_phone_time = None

    # Phone state
    phone_hold_started = None
    phone_hold_time = 0.0
    wrist_angle = None
    wrist_angle_ok = False

    # External data
    lane_departure = 0
    last_printed_lane = None
    distance_cm = None

    # --------------------------------------------------------
    # Calibration button / keyboard input support
    # --------------------------------------------------------
    WINDOW_NAME = "Driver Monitor (v2) - Arduino/Gazebo"

    # Clickable buttons are drawn in this fixed region.
    # Each tuple: (key_number, x1, y1, x2, y2)
    calibration_buttons = []
    pending_calibration_key = {"key": None}

    def start_calibration(cal_key):
        nonlocal cal_name, cal_started
        nonlocal cal_ear_samples, cal_gaze_samples
        nonlocal personal_ear_threshold, eye_closed_threshold
        nonlocal gaze_calibration_complete, low_boundary, high_boundary

        if cal_key not in CAL_ITEMS:
            return

        cal_name = CAL_ITEMS[cal_key]
        cal_started = time.monotonic()
        cal_ear_samples = []
        cal_gaze_samples = []

        # Rebuild final thresholds after all six samples are completed.
        personal_ear_threshold = None
        eye_closed_threshold = None
        gaze_calibration_complete = False
        low_boundary = None
        high_boundary = None

        print(
            f"CAL START: {cal_name} "
            f"({CALIBRATION_SEC:.1f}s)"
        )

    def mouse_callback(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return

        for number, x1, y1, x2, y2 in calibration_buttons:
            if x1 <= x <= x2 and y1 <= y <= y2:
                pending_calibration_key["key"] = ord(str(number))
                break

    print()
    print("=" * 50)
    print(" DRIVER MONITOR (v2) - With Arduino/Gazebo")
    print("=" * 50)
    print("Personalization:")
    print("1 : CENTER - EYES OPEN | 2 : CENTER - EYES CLOSED")
    print("3 : LEFT - EYES OPEN | 4 : LEFT - EYES CLOSED")
    print("5 : RIGHT - EYES OPEN | 6 : RIGHT - EYES CLOSED")
    print(f"Hold each for ~{CALIBRATION_SEC:.0f}s")
    print()
    print("Other: R reset blink | Q/ESC quit")
    print("=" * 50)

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, mouse_callback)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame read error")
            break

        now = time.monotonic()
        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # ====================================================
        # 1) YOLO phone detection
        # ====================================================
        # Fusion policy:
        # 1) best.pt is the trusted primary detector.
        # 2) If BEST detects a phone -> accept BEST immediately and remember its box.
        # 3) If BEST misses -> YOLO11 may rescue ONLY when its box overlaps
        #    with the most recent BEST phone box (IoU >= threshold)
        #    and that BEST memory is still recent.
        # 4) YOLO11-only new detections are ignored.
        yolo_start = time.perf_counter()

        best_results = primary_model.predict(
            frame,
            classes=[PRIMARY_PHONE_CLASS_ID],
            conf=YOLO_CONFIDENCE,
            verbose=False,
        )

        phone_detected = False
        phone_confidence = 0.0
        phone_box = None
        phone_model_source = "NONE"

        # ----------------------------
        # 1) Trusted BEST result
        # ----------------------------
        best_detected = False
        best_confidence = 0.0
        best_box = None

        for result in best_results:
            if result.boxes is None:
                continue

            for box in result.boxes:
                conf = float(box.conf[0])

                if conf <= best_confidence:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                best_detected = True
                best_confidence = conf
                best_box = (x1, y1, x2, y2)

        if best_detected:
            phone_detected = True
            phone_confidence = best_confidence
            phone_box = best_box
            phone_model_source = "BEST"

            # Refresh trusted memory
            last_best_phone_box = best_box
            last_best_phone_time = now

        # ----------------------------
        # 2) YOLO11 rescue
        # ----------------------------
        else:
            best_memory_valid = (
                last_best_phone_box is not None
                and last_best_phone_time is not None
                and (now - last_best_phone_time) <= BEST_MEMORY_SEC
            )

            if best_memory_valid:
                yolo11_results = aux_model.predict(
                    frame,
                    classes=[AUX_PHONE_CLASS_ID],
                    conf=YOLO_CONFIDENCE,
                    verbose=False,
                )

                rescue_confidence = 0.0
                rescue_box = None
                rescue_iou = 0.0

                for result in yolo11_results:
                    if result.boxes is None:
                        continue

                    for box in result.boxes:
                        conf = float(box.conf[0])
                        x1, y1, x2, y2 = map(
                            int,
                            box.xyxy[0].tolist()
                        )

                        candidate_box = (x1, y1, x2, y2)
                        iou = box_iou(
                            last_best_phone_box,
                            candidate_box
                        )

                        if (
                            iou >= YOLO11_RESCUE_IOU
                            and conf > rescue_confidence
                        ):
                            rescue_confidence = conf
                            rescue_box = candidate_box
                            rescue_iou = iou

                if rescue_box is not None:
                    phone_detected = True
                    phone_confidence = rescue_confidence
                    phone_box = rescue_box
                    phone_model_source = f"YOLO11-RESCUE IoU:{rescue_iou:.2f}"

        yolo_ms = (
            time.perf_counter() - yolo_start
        ) * 1000.0

        # ====================================================
        # 3) Hand detection
        # ====================================================
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hand_result = hands.detect(mp_image)
        hand_detected = False
        hand_near_phone = False
        closest_hand_point = None
        phone_center_x = None
        phone_center_y = None
        hand_distance_threshold = None

        if phone_box is not None:
            x1, y1, x2, y2 = phone_box
            phone_center_x = (x1 + x2) // 2
            phone_center_y = (y1 + y2) // 2
            phone_size = max(x2 - x1, y2 - y1)
            hand_distance_threshold = phone_size * HAND_DISTANCE_RATIO

        if hand_result.hand_landmarks:
            hand_detected = True

            for hand in hand_result.hand_landmarks:
                current_wrist_angle = calculate_wrist_angle(hand, w, h)

                if current_wrist_angle is not None:
                    current_angle_ok = (
                        PHONE_WRIST_ANGLE_MIN
                        <= current_wrist_angle
                        <= PHONE_WRIST_ANGLE_MAX
                    )

                    if wrist_angle is None or current_angle_ok:
                        wrist_angle = current_wrist_angle
                        wrist_angle_ok = current_angle_ok

                for landmark_id in IMPORTANT_HAND_POINTS:
                    lm = hand[landmark_id]
                    hx = int(lm.x * w)
                    hy = int(lm.y * h)

                    cv2.circle(frame, (hx, hy), 3, (255, 0, 255), -1)

                    if (
                        phone_center_x is not None
                        and phone_center_y is not None
                        and hand_distance_threshold is not None
                    ):
                        distance = point_distance(
                            hx, hy, phone_center_x, phone_center_y
                        )

                        if distance < hand_distance_threshold:
                            hand_near_phone = True
                            closest_hand_point = (hx, hy)

        # ====================================================
        # Face processing
        # ====================================================
        face_result = face_mesh.detect(mp_image)

        ear = None
        eye_closed = False
        closed_duration = 0.0
        drowsy_state = "NO FACE"
        gaze_ratio = None
        gaze_direction = "UNKNOWN"
        face_center_x = None

        if face_result.face_landmarks:
            face = face_result.face_landmarks[0]

            # EAR calculation
            left_ear, left_eye_pts = calculate_ear(face, LEFT_EYE, w, h)
            right_ear, right_eye_pts = calculate_ear(face, RIGHT_EYE, w, h)
            ear = (left_ear + right_ear) / 2.0

            # Gaze ratio
            if len(face) >= 478:
                left_ratio = get_eye_ratio(face, LEFT_IRIS, LEFT_EYE_CORNERS)
                right_ratio = get_eye_ratio(face, RIGHT_IRIS, RIGHT_EYE_CORNERS)

                if left_ratio is not None and right_ratio is not None:
                    gaze_ratio = (left_ratio + right_ratio) / 2.0

                left_ix, left_iy = get_iris_center(face, LEFT_IRIS)
                right_ix, right_iy = get_iris_center(face, RIGHT_IRIS)

            # Face center
            face_center_x = int(((face[234].x + face[454].x) / 2.0) * w)

            # ------------------------------------------------
            # Calibration collection
            # ------------------------------------------------
            if cal_name is not None:
                cal_ear_samples.append(ear)

                if cal_name.endswith("_OPEN") and gaze_ratio is not None:
                    cal_gaze_samples.append(gaze_ratio)

                elapsed = now - cal_started

                if elapsed >= CALIBRATION_SEC and len(cal_ear_samples) > 5:
                    ear_mean = statistics.mean(cal_ear_samples)
                    gaze_mean = (
                        statistics.mean(cal_gaze_samples)
                        if cal_gaze_samples
                        else None
                    )

                    cal_results[cal_name] = {
                        "ear": ear_mean,
                        "gaze": gaze_mean,
                    }

                    print(
                        f"CAL SAVED: {cal_name} | "
                        f"EAR={ear_mean:.4f} | "
                        f"GAZE={gaze_mean if gaze_mean is not None else 'N/A'}"
                    )

                    cal_name = None
                    cal_started = None
                    cal_ear_samples = []
                    cal_gaze_samples = []

                    # Build EAR threshold
                    if all(name in cal_results for name in CAL_REQUIRED):
                        open_values = [
                            cal_results[name]["ear"]
                            for name in CAL_REQUIRED
                            if name.endswith("_OPEN")
                        ]
                        closed_values = [
                            cal_results[name]["ear"]
                            for name in CAL_REQUIRED
                            if name.endswith("_CLOSED")
                        ]

                        open_mean = statistics.mean(open_values)
                        closed_mean = statistics.mean(closed_values)

                        # Keep the midpoint for UI/reference.
                        personal_ear_threshold = (open_mean + closed_mean) / 2.0

                        # Simple closed-eye threshold:
                        # only the bottom 20% of the calibrated open/closed gap
                        # is regarded as CLOSED.
                        #
                        # Example:
                        # open=0.30, closed=0.15 -> threshold=0.18
                        # EAR <= 0.18 : CLOSED
                        # EAR >  0.18 : OPEN
                        ear_gap = max(0.001, open_mean - closed_mean)
                        eye_closed_threshold = closed_mean + ear_gap * 0.20

                        for direction in ("CENTER", "LEFT", "RIGHT"):
                            key = f"{direction}_OPEN"
                            gaze_calibration[direction] = cal_results[key]["gaze"]

                        if all(
                            gaze_calibration[d] is not None
                            for d in ("CENTER", "LEFT", "RIGHT")
                        ):
                            center_value = gaze_calibration["CENTER"]
                            left_value = gaze_calibration["LEFT"]
                            right_value = gaze_calibration["RIGHT"]

                            b1 = (left_value + center_value) / 2.0
                            b2 = (center_value + right_value) / 2.0

                            low_boundary = min(b1, b2)
                            high_boundary = max(b1, b2)
                            gaze_calibration_complete = True

                        print()
                        print("=" * 50)
                        print("PERSONALIZATION COMPLETE")
                        print(f"EAR midpoint = {personal_ear_threshold:.4f}")
                        print(
                            f"EYE CLOSED threshold = "
                            f"{eye_closed_threshold:.4f}"
                        )
                        if gaze_calibration_complete:
                            print(
                                f"GAZE LEFT={gaze_calibration['LEFT']:.4f} "
                                f"CENTER={gaze_calibration['CENTER']:.4f} "
                                f"RIGHT={gaze_calibration['RIGHT']:.4f}"
                            )
                        print("=" * 50)

            # ------------------------------------------------
            # Eye closure detection
            # ------------------------------------------------
            if (
                personal_ear_threshold is not None
                and eye_closed_threshold is not None
                and cal_name is None
            ):
                # Simple rule:
                # fully-closed range only -> CLOSED
                # everything else -> OPEN
                eye_closed = ear <= eye_closed_threshold

                if eye_closed:
                    if not eye_was_closed or closed_started is None:
                        closed_started = now

                    closed_duration = max(
                        0.0,
                        now - closed_started
                    )

                else:
                    # Count one blink when CLOSED -> OPEN is completed.
                    if eye_was_closed and closed_started is not None:
                        duration = max(0.0, now - closed_started)

                        if (
                            duration >= BLINK_MIN_CLOSED_SEC
                            and duration < EYE_CLOSED_DROWSY_SEC
                        ):
                            blink_events.append(now)

                    closed_started = None
                    closed_duration = 0.0

                eye_was_closed = eye_closed

                while blink_events and now - blink_events[0] > BLINK_WINDOW_SEC:
                    blink_events.popleft()

                blink_count = len(blink_events)

                # Existing drowsiness timing logic remains unchanged.
                if closed_duration >= EYE_CLOSED_CRITICAL_SEC:
                    drowsy_state = "CRITICAL"
                elif closed_duration >= EYE_CLOSED_DROWSY_SEC:
                    drowsy_state = "DROWSY"
                elif closed_duration >= EYE_CLOSED_CAUTION_SEC:
                    drowsy_state = "CAUTION"
                elif blink_count >= BLINK_CAUTION_COUNT:
                    drowsy_state = "CAUTION-FREQ"
                else:
                    drowsy_state = "NORMAL"
            else:
                blink_count = len(blink_events)
                drowsy_state = "CALIBRATION"

            # ------------------------------------------------
            # Gaze direction
            # ------------------------------------------------
            if (
                gaze_calibration_complete
                and gaze_ratio is not None
                and not eye_closed
            ):
                left_value = gaze_calibration["LEFT"]
                right_value = gaze_calibration["RIGHT"]

                if left_value < right_value:
                    if gaze_ratio < low_boundary:
                        gaze_direction = "LEFT"
                    elif gaze_ratio > high_boundary:
                        gaze_direction = "RIGHT"
                    else:
                        gaze_direction = "CENTER"
                else:
                    if gaze_ratio > high_boundary:
                        gaze_direction = "LEFT"
                    elif gaze_ratio < low_boundary:
                        gaze_direction = "RIGHT"
                    else:
                        gaze_direction = "CENTER"
            elif eye_closed:
                gaze_direction = "UNKNOWN"

        else:
            eye_was_closed = False
            closed_started = None
            drowsy_state = "NO FACE"
            blink_count = len(blink_events)

        # Keep blink history
        while blink_events and now - blink_events[0] > BLINK_WINDOW_SEC:
            blink_events.popleft()
        blink_count = len(blink_events)

        # ====================================================
        # 3) Hand detection
        # ====================================================
        hand_detected = False
        hand_near_phone = False
        closest_hand_point = None
        phone_center_x = None
        phone_center_y = None
        hand_distance_threshold = None

        if phone_box is not None:
            x1, y1, x2, y2 = phone_box
            phone_center_x = (x1 + x2) // 2
            phone_center_y = (y1 + y2) // 2
            phone_size = max(x2 - x1, y2 - y1)
            hand_distance_threshold = phone_size * HAND_DISTANCE_RATIO

        if hand_result.hand_landmarks:
            hand_detected = True

            for hand in hand_result.hand_landmarks:
                current_wrist_angle = calculate_wrist_angle(hand, w, h)

                if current_wrist_angle is not None:
                    current_angle_ok = (
                        PHONE_WRIST_ANGLE_MIN
                        <= current_wrist_angle
                        <= PHONE_WRIST_ANGLE_MAX
                    )

                    if wrist_angle is None or current_angle_ok:
                        wrist_angle = current_wrist_angle
                        wrist_angle_ok = current_angle_ok

                for landmark_id in IMPORTANT_HAND_POINTS:
                    lm = hand[landmark_id]
                    hx = int(lm.x * w)
                    hy = int(lm.y * h)

                    cv2.circle(frame, (hx, hy), 3, (255, 0, 255), -1)

                    if (
                        phone_center_x is not None
                        and phone_center_y is not None
                        and hand_distance_threshold is not None
                    ):
                        distance = point_distance(
                            hx, hy, phone_center_x, phone_center_y
                        )

                        if distance < hand_distance_threshold:
                            hand_near_phone = True
                            closest_hand_point = (hx, hy)

        # ====================================================
        # 4) Phone usage
        # ====================================================
        # Phone use = phone detected AND hand near phone
        #             AND phone-holding wrist angle
        #             AND held for PHONE_HOLD_SEC.
        # Gaze is NOT used for phone-use detection.
        phone_in_hand = (
            phone_detected
            and hand_detected
            and hand_near_phone
            and wrist_angle_ok
        )

        if phone_in_hand:
            if phone_hold_started is None:
                phone_hold_started = now
            phone_hold_time = now - phone_hold_started
        else:
            phone_hold_started = None
            phone_hold_time = 0.0

        hold_condition = phone_hold_time >= PHONE_HOLD_SEC

        phone_use = (
            phone_detected
            and hand_near_phone
            and wrist_angle_ok
            and hold_condition
        )

        # ====================================================
        # 5) External data (Arduino/Gazebo)
        # ====================================================
        lane_departure = gazebo.receive_lane()
        lane_rx_age = gazebo.get_rx_age()

        if lane_departure != last_printed_lane:
            print(f"[LANE RX] LANE:{lane_departure}")
            last_printed_lane = lane_departure

        # ====================================================
        # 6) Integrated status
        # ====================================================
        drowsy_risk = drowsy_state in ("DROWSY", "CRITICAL")
        lane_risk = bool(lane_departure)

        distance_level = arduino.get_distance_risk_level()
        distance_warning = (distance_level == 1)
        distance_danger = (distance_level == 2)
        distance_risk = distance_warning or distance_danger

        major_risk_count = sum([
            bool(drowsy_risk),
            bool(phone_use),
            bool(lane_risk),
            bool(distance_risk),
        ])

        if major_risk_count >= 2:
            overall_state = "CRITICAL"
            reasons = []

            if drowsy_risk:
                reasons.append("DROWSINESS")
            if phone_use:
                reasons.append("PHONE USE")
            if lane_risk:
                reasons.append("LANE RISK")
            if distance_danger:
                reasons.append("FRONT DISTANCE DANGER")
            elif distance_warning:
                reasons.append("FRONT DISTANCE TOO CLOSE")

            overall_reason = " + ".join(reasons)

        elif distance_danger:
            overall_state = "CRITICAL"
            overall_reason = "FRONT DISTANCE DANGER"

        elif distance_warning:
            overall_state = "WARNING"
            overall_reason = "FRONT DISTANCE TOO CLOSE"

        elif drowsy_risk:
            overall_state = drowsy_state
            overall_reason = "DROWSINESS"

        elif phone_use:
            overall_state = "PHONE USE"
            overall_reason = "PHONE USE"

        elif lane_risk:
            overall_state = "LANE WARNING"
            overall_reason = "DANGER / LANE LOST"

        elif "CAUTION" in drowsy_state:
            overall_state = "CAUTION"
            overall_reason = "DROWSINESS WARNING"

        elif phone_in_hand:
            overall_state = "PHONE IN HAND"
            overall_reason = "PHONE HOLDING"

        elif phone_detected:
            overall_state = "PHONE DETECTED"
            overall_reason = "PHONE VISIBLE"

        else:
            overall_state = "NORMAL"
            overall_reason = "NORMAL"

        # ====================================================
        # 7) Draw
        # ====================================================
        if phone_box is not None:
            x1, y1, x2, y2 = phone_box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(
                frame,
                f"PHONE {phone_confidence:.2f} [{phone_model_source}]",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 0, 255),
                2,
            )

            if closest_hand_point is not None:
                cv2.line(
                    frame,
                    closest_hand_point,
                    (phone_center_x, phone_center_y),
                    (255, 0, 255),
                    2,
                )

        # ====================================================
        # 8) UI text - clean integrated monitor
        # ====================================================
        GREEN = (0, 255, 0)
        YELLOW = (0, 255, 255)
        RED = (0, 0, 255)
        WHITE = (245, 245, 245)

        color = state_color(overall_state)

        put_flat_text(
            frame,
            f"DRIVER STATUS : {overall_state}",
            18, 34,
            color=color,
            scale=0.78,
            thickness=2,
        )

        put_flat_text(
            frame,
            f"REASON : {overall_reason}",
            18, 63,
            color=color,
            scale=0.52,
            thickness=1,
        )

        # Lane risk is intentionally very prominent.
        if lane_risk:
            cv2.rectangle(frame, (3, 3), (w - 4, h - 4), RED, 5)
            put_flat_text(
                frame,
                "WARNING ! LANE RISK",
                18, 105,
                color=RED,
                scale=0.90,
                thickness=3,
            )
            put_flat_text(
                frame,
                "DANGER / LANE LOST  ->  LANE:1",
                18, 135,
                color=RED,
                scale=0.53,
                thickness=2,
            )
        else:
            put_flat_text(
                frame,
                "LANE : SAFE  (LANE:0)",
                18, 105,
                color=GREEN,
                scale=0.56,
                thickness=2,
            )

        # Debug-only telemetry text removed from display.

        # Calibration progress + clickable 1~6 buttons
        y0 = 292

        put_flat_text(
            frame,
            "PERSONALIZATION",
            18, y0,
            color=WHITE,
            scale=0.50,
            thickness=1,
        )

        order = [
            "CENTER_OPEN",
            "CENTER_CLOSED",
            "LEFT_OPEN",
            "LEFT_CLOSED",
            "RIGHT_OPEN",
            "RIGHT_CLOSED",
        ]

        calibration_buttons.clear()

        button_x = 18
        button_w = 34
        button_h = 27
        text_x = 62

        for i, name in enumerate(order):
            row_y = y0 + 18 + i * 29
            x1 = button_x
            y1 = row_y
            x2 = x1 + button_w
            y2 = y1 + button_h

            calibration_buttons.append((i + 1, x1, y1, x2, y2))

            if name in cal_results:
                box_color = GREEN
                status_text = "OK"
            elif cal_name == name:
                box_color = YELLOW
                status_text = "NOW"
            else:
                box_color = WHITE
                status_text = "-"

            # Flat button: outline only, no 3D/shadow.
            cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 1)

            put_flat_text(
                frame,
                str(i + 1),
                x1 + 10,
                y1 + 20,
                color=box_color,
                scale=0.48,
                thickness=1,
            )

            put_flat_text(
                frame,
                f"{name} [{status_text}]",
                text_x,
                y1 + 20,
                color=box_color,
                scale=0.40,
                thickness=1,
            )

        put_flat_text(
            frame,
            "Click 1~6 boxes or press keyboard 1~6",
            300, h - 38,
            color=WHITE,
            scale=0.38,
            thickness=1,
        )

        put_flat_text(
            frame,
            "Q/ESC quit | R reset closure frequency",
            300, h - 18,
            color=WHITE,
            scale=0.38,
            thickness=1,
        )

        cv2.imshow(WINDOW_NAME, frame)

        # ====================================================
        # Send to Arduino
        # ====================================================
        arduino.send_state(
            drowsy_risk,
            phone_use,
            lane_departure,
            distance_cm,
        )

        # ====================================================
        # Keyboard
        # ====================================================
        # waitKeyEx is more reliable on Windows for numeric keys / numpad.
        raw_key = cv2.waitKeyEx(1)

        # Mouse click takes priority if a calibration button was clicked.
        if pending_calibration_key["key"] is not None:
            key = pending_calibration_key["key"]
            pending_calibration_key["key"] = None
        else:
            key = raw_key & 0xFF if raw_key != -1 else -1

        # Support both top-row digits and common Windows numpad VK codes.
        numpad_vk_to_ascii = {
            0x61: ord("1"),
            0x62: ord("2"),
            0x63: ord("3"),
            0x64: ord("4"),
            0x65: ord("5"),
            0x66: ord("6"),
        }

        if raw_key in numpad_vk_to_ascii:
            key = numpad_vk_to_ascii[raw_key]

        if key in CAL_ITEMS:
            start_calibration(key)

        elif key in (ord("r"), ord("R")):
            blink_events.clear()
            eye_was_closed = False
            closed_started = None
            print("Closure frequency history reset")

        elif key in (ord("q"), ord("Q"), 27):
            break

    cap.release()
    face_mesh.close()
    hands.close()
    cv2.destroyAllWindows()
    arduino.close()
    gazebo.close()

    print("\nDriver Moㄴnitor v2 closed")


if __name__ == "__main__":
    main()
