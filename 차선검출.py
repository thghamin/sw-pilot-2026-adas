import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np
import socket
import time
import subprocess
import re


# ============================================================
# UDP binary lane sender
# NORMAL / WARNING   -> LANE:0
# DANGER / LANE LOST -> LANE:1
# ============================================================
LANE_UDP_PORT = 5005
LANE_SEND_INTERVAL = 0.10


def get_udp_targets():
    """
    WSL -> Windows UDP targets.

    127.0.0.1 works on mirrored / localhost-forwarding setups.
    WSL default gateway is the Windows host on common WSL2 NAT setups.
    Send to both so the monitor receives packets in either configuration.
    """
    targets = ["127.0.0.1"]

    try:
        result = subprocess.run(
            ["ip", "route", "show", "default"],
            capture_output=True,
            text=True,
            timeout=1.0,
            check=False,
        )
        match = re.search(r"\bvia\s+([0-9.]+)", result.stdout)

        if match:
            gateway = match.group(1)
            if gateway not in targets:
                targets.append(gateway)
    except Exception:
        pass

    return targets


class LaneDayNightTester(Node):

    def __init__(self):
        super().__init__("lane_day_night_tester")

        self.bridge = CvBridge()

        self.subscription = self.create_subscription(
            Image,
            "/front_camera/image",
            self.image_callback,
            10
        )

        self.udp_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp_targets = get_udp_targets()
        self.get_logger().info(f"UDP targets: {self.udp_targets}:{LANE_UDP_PORT}")
        self.last_lane_send_time = 0.0
        self.last_lane_binary = None

        # =====================================================
        # 화면 / 차량 기준
        # =====================================================
        self.WIDTH = 640
        self.HEIGHT = 480
        self.SCREEN_CENTER = 320

        # 차선 상태 확인 Y 위치
        self.Y_POINTS = [380, 410, 440, 460]

        # 차량 반폭
        self.HALF_CAR_WIDTH = 30

        # WARNING: 차선에 가까워졌을 때
        self.WARNING_DISTANCE = 45

        # DANGER는 Y=460 위치에서만 판단.
        # -30px 이하일 때만 DANGER로 처리해서
        # 밟기 직전/침범 시점에 가깝게 반응하도록 조정.
        self.DANGER_THRESHOLD_Y460 = -20

        # =====================================================
        # DAY / NIGHT 판정
        # =====================================================
        # Gazebo 주간 테스트가 목적이므로 매우 낮게 설정.
        # ROI 평균 밝기가 20 미만일 때만 NIGHT.
        self.NIGHT_BRIGHTNESS_THRESHOLD = 50.0

        # 평균 밝기 계산용 도로 ROI
        self.ROI_TOP = 220

        # =====================================================
        # HSV 흰색 차선 범위
        # =====================================================

        # 주간: 밝은 흰색 위주
        self.DAY_WHITE_LOWER = np.array([0, 0, 180], dtype=np.uint8)
        self.DAY_WHITE_UPPER = np.array([180, 70, 255], dtype=np.uint8)

        # 야간: V 임계값을 낮추고 S 허용범위를 조금 넓힘
        self.NIGHT_WHITE_LOWER = np.array([0, 0, 80], dtype=np.uint8)
        self.NIGHT_WHITE_UPPER = np.array([180, 120, 255], dtype=np.uint8)

        # =====================================================
        # 이전 차선 잠깐 기억
        # =====================================================
        self.prev_left = None
        self.prev_right = None

        self.HOLD_FRAMES = 5
        self.left_lost_count = 0
        self.right_lost_count = 0

        # =====================================================
        # 방향지시등
        # L 1회: LEFT SIGNAL ON + 차선검출 일시정지
        # L 다시: OFF + 차선검출 재개
        # R도 동일
        # =====================================================
        self.left_signal = False
        self.right_signal = False

        # CLAHE: 야간 대비 향상
        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        # Morphology kernels
        # clean_kernel: 작은 노이즈/끊김 보정
        # dilate_kernel: HSV 흰색 마스크를 살짝 두껍게 만들어 Canny Edge와의 AND 손실 감소
        self.clean_kernel = np.ones((3, 3), np.uint8)
        self.dilate_kernel = np.ones((5, 5), np.uint8)

        self.get_logger().info(
            "V7 DAY/NIGHT lane tester started - Y460 danger threshold -20px"
        )

    # =========================================================
    # Binary lane state UDP sender
    # =========================================================
    def send_lane_binary(self, state):
        lane_binary = 1 if state in ("DANGER", "LANE LOST") else 0
        now = time.monotonic()

        if (
            lane_binary == self.last_lane_binary
            and now - self.last_lane_send_time < LANE_SEND_INTERVAL
        ):
            return

        packet = f"LANE:{lane_binary}".encode("utf-8")

        sent_any = False

        for target in self.udp_targets:
            try:
                self.udp_sock.sendto(
                    packet,
                    (target, LANE_UDP_PORT)
                )
                sent_any = True
            except Exception as e:
                self.get_logger().warn(
                    f"UDP send failed to {target}: {e}"
                )

        if not sent_any:
            return

        if lane_binary != self.last_lane_binary:
            self.get_logger().info(f"{state} -> LANE:{lane_binary}")

        self.last_lane_binary = lane_binary
        self.last_lane_send_time = now

    # =========================================================
    # Hough 선분들을 대표 직선 하나로 평균
    # =========================================================
    def average_lane(self, lines):
        if len(lines) == 0:
            return None

        slopes = []
        intercepts = []
        weights = []

        for x1, y1, x2, y2 in lines:
            dx = x2 - x1

            if abs(dx) < 2:
                continue

            slope = (y2 - y1) / dx

            # 기존 조건 유지
            if abs(slope) < 0.3:
                continue

            if abs(slope) > 6:
                continue

            intercept = y1 - slope * x1

            length = np.sqrt(
                (x2 - x1) ** 2
                +
                (y2 - y1) ** 2
            )

            slopes.append(slope)
            intercepts.append(intercept)
            weights.append(length)

        if len(slopes) == 0:
            return None

        slope = np.average(slopes, weights=weights)
        intercept = np.average(intercepts, weights=weights)

        return slope, intercept

    # =========================================================
    # 특정 Y 위치에서 차선 X 좌표
    # =========================================================
    def get_x(self, lane, y):
        if lane is None:
            return None

        slope, intercept = lane

        if abs(slope) < 0.001:
            return None

        return int((y - intercept) / slope)

    # =========================================================
    # 차선 그리기
    # =========================================================
    def draw_lane(self, frame, lane, color):
        if lane is None:
            return

        slope, intercept = lane

        if abs(slope) < 0.001:
            return

        y1 = 460
        y2 = 270

        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            5
        )

    # =========================================================
    # 차량 좌/우 경계와 차선 사이 여유거리
    # =========================================================
    def get_clearance(self, lane, side, y):
        if lane is None:
            return None

        lane_x = self.get_x(lane, y)

        if lane_x is None:
            return None

        # 기존 원근 보정 유지
        scale = y / 450.0

        half_width = (
            self.HALF_CAR_WIDTH
            *
            scale
        )

        car_left = (
            self.SCREEN_CENTER
            -
            half_width
        )

        car_right = (
            self.SCREEN_CENTER
            +
            half_width
        )

        if side == "left":
            return car_left - lane_x

        return lane_x - car_right

    # =========================================================
    # 기존 위험도 판정
    # =========================================================
    def check_lane_state(self, lane, side):
        if lane is None:
            return "NONE", []

        distances = []

        for y in self.Y_POINTS:
            distances.append(
                self.get_clearance(
                    lane,
                    side,
                    y
                )
            )

        # =====================================================
        # 1. DANGER
        # Y=460(네 번째 값)에서만 판단.
        # clearance <= -20px 일 때 DANGER.
        # =====================================================
        y460_distance = distances[3] if len(distances) > 3 else None

        if (
            y460_distance is not None
            and y460_distance <= self.DANGER_THRESHOLD_Y460
        ):
            return "DANGER", distances

        # =====================================================
        # 2. WARNING
        # Y380 / 410 / 440 / 460 전체에서
        # clearance <= 45px 이면 WARNING.
        # 단, 위 DANGER 조건이 먼저 적용됨.
        # =====================================================
        for distance in distances:
            if (
                distance is not None
                and distance <= self.WARNING_DISTANCE
            ):
                return "WARNING", distances

        return "NORMAL", distances


    def calculate_state(self, left_lane, right_lane):
        left_state, left_distances = self.check_lane_state(
            left_lane,
            "left"
        )

        right_state, right_distances = self.check_lane_state(
            right_lane,
            "right"
        )

        if (
            left_state == "NONE"
            and right_state == "NONE"
        ):
            state = "LANE LOST"

        elif (
            left_state == "DANGER"
            or right_state == "DANGER"
        ):
            state = "DANGER"

        elif (
            left_state == "WARNING"
            or right_state == "WARNING"
        ):
            state = "WARNING"

        else:
            state = "NORMAL"

        return state, left_distances, right_distances

    # =========================================================
    # ROI 마스크
    # =========================================================
    def make_roi_mask(self, image):
        mask = np.zeros_like(image)

        polygon = np.array([[
            (0, self.HEIGHT - 1),
            (0, self.ROI_TOP),
            (self.WIDTH - 1, self.ROI_TOP),
            (self.WIDTH - 1, self.HEIGHT - 1)
        ]], dtype=np.int32)

        cv2.fillPoly(
            mask,
            polygon,
            255
        )

        return mask

    # =========================================================
    # 주/야간 영상처리
    # =========================================================
    def preprocess_lane(self, frame):
        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        # 도로 ROI 평균 밝기
        road_gray = gray[
            self.ROI_TOP:self.HEIGHT,
            :
        ]

        brightness = float(
            np.mean(road_gray)
        )

        if brightness < self.NIGHT_BRIGHTNESS_THRESHOLD:
            mode = "NIGHT"
        else:
            mode = "DAY"

        hsv = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2HSV
        )

        # ---------------------------------------------
        # DAY
        # ---------------------------------------------
        if mode == "DAY":

            white_mask = cv2.inRange(
                hsv,
                self.DAY_WHITE_LOWER,
                self.DAY_WHITE_UPPER
            )

            # 1) HSV 마스크 자체를 먼저 정리
            white_mask = cv2.morphologyEx(
                white_mask,
                cv2.MORPH_CLOSE,
                self.clean_kernel,
                iterations=1
            )

            # 2) Canny 경계가 마스크 경계 밖으로 살짝 빠져도
            #    AND에서 사라지지 않도록 흰색 마스크를 약간 확장
            white_mask_for_and = cv2.dilate(
                white_mask,
                self.dilate_kernel,
                iterations=1
            )

            blur = cv2.GaussianBlur(
                gray,
                (5, 5),
                0
            )

            edges = cv2.Canny(
                blur,
                50,
                150
            )

            # 흰색 후보 AND Edge 후보
            combined = cv2.bitwise_and(
                white_mask_for_and,
                edges
            )

        # ---------------------------------------------
        # NIGHT
        # ---------------------------------------------
        else:

            # Gray 대비 향상
            enhanced_gray = self.clahe.apply(
                gray
            )

            blur = cv2.GaussianBlur(
                enhanced_gray,
                (5, 5),
                0
            )

            # 어두운 환경이라 Canny 임계값도 완화
            edges = cv2.Canny(
                blur,
                30,
                100
            )

            # 야간은 HSV 흰색 V 임계값도 낮춤
            white_mask = cv2.inRange(
                hsv,
                self.NIGHT_WHITE_LOWER,
                self.NIGHT_WHITE_UPPER
            )

            # 야간 마스크도 먼저 작은 끊김을 보정
            white_mask = cv2.morphologyEx(
                white_mask,
                cv2.MORPH_CLOSE,
                self.clean_kernel,
                iterations=1
            )

            white_mask_for_and = cv2.dilate(
                white_mask,
                self.dilate_kernel,
                iterations=1
            )

            # 야간에도 색 + Edge 교집합 사용
            combined = cv2.bitwise_and(
                white_mask_for_and,
                edges
            )

            # 너무 어두워 HSV가 거의 아무것도 못 잡는 경우에는
            # Canny만 사용하는 fallback
            white_pixel_count = cv2.countNonZero(
                white_mask
            )

            if white_pixel_count < 100:
                combined = edges.copy()

        # ---------------------------------------------
        # ROI
        # ---------------------------------------------
        roi_mask = self.make_roi_mask(
            combined
        )

        roi = cv2.bitwise_and(
            combined,
            roi_mask
        )

        # ---------------------------------------------
        # Morphology Closing
        # 작은 끊김 연결
        # ---------------------------------------------
        cleaned = cv2.morphologyEx(
            roi,
            cv2.MORPH_CLOSE,
            self.clean_kernel,
            iterations=1
        )

        return (
            gray,
            white_mask,
            edges,
            cleaned,
            mode,
            brightness
        )

    # =========================================================
    # 방향지시등 ON 시 차선검출 일시정지 화면
    # =========================================================
    def show_pause_screen(self, frame):
        BLUE = (255, 0, 0)
        YELLOW = (0, 255, 255)
        WHITE = (255, 255, 255)

        cv2.line(
            frame,
            (self.SCREEN_CENTER, 0),
            (self.SCREEN_CENTER, self.HEIGHT - 1),
            BLUE,
            3
        )

        if self.left_signal:
            signal_text = "LEFT SIGNAL ON"
            hint_text = "Press L again to resume lane detection"
        else:
            signal_text = "RIGHT SIGNAL ON"
            hint_text = "Press R again to resume lane detection"

        cv2.putText(
            frame,
            signal_text,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.80,
            YELLOW,
            2
        )

        cv2.putText(
            frame,
            "LANE DETECTION PAUSED",
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            YELLOW,
            2
        )

        cv2.putText(
            frame,
            hint_text,
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            WHITE,
            1
        )

        cv2.imshow(
            "Lane Detection - Day Night Test",
            frame
        )

    def reset_lane_memory(self):
        self.prev_left = None
        self.prev_right = None
        self.left_lost_count = 0
        self.right_lost_count = 0

    def handle_signal_key(self, key):
        # LEFT toggle
        if key == ord("l") or key == ord("L"):
            if self.left_signal:
                self.left_signal = False
                self.reset_lane_memory()
            else:
                self.right_signal = False
                self.left_signal = True
            return True

        # RIGHT toggle
        if key == ord("r") or key == ord("R"):
            if self.right_signal:
                self.right_signal = False
                self.reset_lane_memory()
            else:
                self.left_signal = False
                self.right_signal = True
            return True

        return False

    # =========================================================
    # 메인 Callback
    # =========================================================
    def image_callback(self, msg):
        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding="bgr8"
        )

        frame = cv2.resize(
            frame,
            (self.WIDTH, self.HEIGHT)
        )

        # =====================================================
        # 방향지시등 ON -> 차선검출 완전 일시정지
        # 같은 키를 다시 누르면 OFF 후 차선검출 재개
        # =====================================================
        if self.left_signal or self.right_signal:
            self.send_lane_binary("NORMAL")
            self.show_pause_screen(frame)

            key = cv2.waitKey(1) & 0xFF

            self.handle_signal_key(key)

            if key == ord("q"):
                if rclpy.ok():
                    rclpy.shutdown()

            return

        (
            gray,
            white_mask,
            edges,
            roi,
            mode,
            brightness
        ) = self.preprocess_lane(frame)

        # =====================================================
        # Hough Transform
        # =====================================================
        lines = cv2.HoughLinesP(
            roi,
            1,
            np.pi / 180,
            threshold=20,
            minLineLength=20,
            maxLineGap=120
        )

        left_lines = []
        right_lines = []

        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]

                dx = x2 - x1

                if abs(dx) < 2:
                    continue

                slope = (
                    (y2 - y1)
                    /
                    dx
                )

                if abs(slope) < 0.3:
                    continue

                if abs(slope) > 6:
                    continue

                if slope < 0:
                    left_lines.append(
                        (x1, y1, x2, y2)
                    )

                elif slope > 0:
                    right_lines.append(
                        (x1, y1, x2, y2)
                    )

        current_left = self.average_lane(
            left_lines
        )

        current_right = self.average_lane(
            right_lines
        )

        # =====================================================
        # 이전 프레임 기억
        # =====================================================
        if current_left is not None:
            left_lane = current_left
            self.prev_left = current_left
            self.left_lost_count = 0

        else:
            self.left_lost_count += 1

            if (
                self.prev_left is not None
                and
                self.left_lost_count <= self.HOLD_FRAMES
            ):
                left_lane = self.prev_left
            else:
                left_lane = None

        if current_right is not None:
            right_lane = current_right
            self.prev_right = current_right
            self.right_lost_count = 0

        else:
            self.right_lost_count += 1

            if (
                self.prev_right is not None
                and
                self.right_lost_count <= self.HOLD_FRAMES
            ):
                right_lane = self.prev_right
            else:
                right_lane = None

        # =====================================================
        # 이진 상태 변환 전 최종 State 계산
        # NORMAL / WARNING / DANGER / LANE LOST
        # 여기까지만 테스트
        # =====================================================
        (
            state,
            left_distances,
            right_distances
        ) = self.calculate_state(
            left_lane,
            right_lane
        )

        # DANGER / LANE LOST -> 1
        # WARNING / NORMAL   -> 0
        self.send_lane_binary(state)

        # =====================================================
        # 시각화
        # =====================================================
        GREEN = (0, 255, 0)
        BLUE = (255, 0, 0)
        RED = (0, 0, 255)
        YELLOW = (0, 255, 255)
        WHITE = (255, 255, 255)

        if state == "NORMAL":
            state_color = GREEN
        elif state == "WARNING":
            state_color = YELLOW
        else:
            state_color = RED

        self.draw_lane(
            frame,
            left_lane,
            GREEN
        )

        self.draw_lane(
            frame,
            right_lane,
            GREEN
        )

        # 차량 중심선
        cv2.line(
            frame,
            (self.SCREEN_CENTER, 0),
            (self.SCREEN_CENTER, self.HEIGHT - 1),
            BLUE,
            2
        )

        # Y380 / 410 / 440 / 460
        for y in self.Y_POINTS:
            cv2.line(
                frame,
                (0, y),
                (self.WIDTH - 1, y),
                (100, 100, 100),
                1
            )

        # 정보 출력
        y_text = 25

        def write(text, color=WHITE):
            nonlocal y_text

            cv2.putText(
                frame,
                text,
                (15, y_text),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.47,
                color,
                1
            )

            y_text += 21

        write(
            f"MODE: {mode}"
        )

        write(
            f"ROI BRIGHTNESS: {brightness:.1f}"
        )

        if left_lane is None:
            write(
                "LEFT: NOT FOUND",
                RED
            )
        else:
            left_x_track = self.get_x(
                left_lane,
                400
            )

            if current_left is not None:
                write(
                    f"LEFT: {left_x_track} REAL"
                )
            else:
                write(
                    f"LEFT: {left_x_track} MEMORY "
                    f"{self.left_lost_count}/{self.HOLD_FRAMES}",
                    YELLOW
                )

        if right_lane is None:
            write(
                "RIGHT: NOT FOUND",
                RED
            )
        else:
            right_x_track = self.get_x(
                right_lane,
                400
            )

            if current_right is not None:
                write(
                    f"RIGHT: {right_x_track} REAL"
                )
            else:
                write(
                    f"RIGHT: {right_x_track} MEMORY "
                    f"{self.right_lost_count}/{self.HOLD_FRAMES}",
                    YELLOW
                )

        for i, y in enumerate(
            self.Y_POINTS
        ):

            if (
                len(left_distances) > i
                and left_distances[i] is not None
            ):
                write(
                    f"Y{y} L: "
                    f"{int(left_distances[i])}px"
                )

            if (
                len(right_distances) > i
                and right_distances[i] is not None
            ):
                write(
                    f"Y{y} R: "
                    f"{int(right_distances[i])}px"
                )

        cv2.putText(
            frame,
            f"State: {state}",
            (15, y_text + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            state_color,
            2
        )

        cv2.putText(
            frame,
            "V7: DAY/NIGHT + HSV/CANNY + HOUGH / Y460 DANGER",
            (250, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            YELLOW,
            1
        )

        cv2.putText(
            frame,
            "L : LEFT SIGNAL",
            (470, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            WHITE,
            1
        )

        cv2.putText(
            frame,
            "R : RIGHT SIGNAL",
            (470, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            WHITE,
            1
        )

        cv2.imshow(
            "Lane Detection - Day Night Test",
            frame
        )

        cv2.imshow(
            "HSV White Mask",
            white_mask
        )

        cv2.imshow(
            "Canny Edge",
            edges
        )

        cv2.imshow(
            "Combined ROI",
            roi
        )

        key = cv2.waitKey(1) & 0xFF

        # 방향지시등 ON
        self.handle_signal_key(key)

        if key == ord("q"):
            if rclpy.ok():
                rclpy.shutdown()


def main(args=None):
    rclpy.init(args=args)

    node = LaneDayNightTester()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        try:
            node.udp_sock.close()
        except Exception:
            pass

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
