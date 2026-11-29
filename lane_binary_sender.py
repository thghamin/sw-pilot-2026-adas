import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from cv_bridge import CvBridge

import cv2
import numpy as np
import socket


UDP_TARGET_IP = "172.19.240.1"
UDP_TARGET_PORT = 5005


class CameraViewer(Node):

    def __init__(self):
        super().__init__('camera_viewer')

        self.bridge = CvBridge()

        # final_v3.py로 차선 이탈 0/1 전송
        self.udp_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.last_lane_flag = None

        self.subscription = self.create_subscription(
            Image,
            '/front_camera/image',
            self.image_callback,
            10
        )

        # =====================================================
        # 화면 설정
        # =====================================================

        self.WIDTH = 640
        self.HEIGHT = 480

        self.SCREEN_CENTER = 320

        # 차선 위치 확인 기준
        self.Y_TRACK = 400

        # 위험도 검사 위치
        self.Y_POINTS = [
            340,
            380,
            420,
            450
        ]

        # =====================================================
        # 차량 크기 / 경고 기준
        # =====================================================

        # 차량 반폭
        self.HALF_CAR_WIDTH = 30

        # 차선과 45px 이하면 WARNING
        self.WARNING_DISTANCE = 45

        # =====================================================
        # 이전 프레임 기억
        # =====================================================

        self.prev_left = None
        self.prev_right = None

        # 최대 5프레임 기억
        self.HOLD_FRAMES = 5

        self.left_lost_count = 0
        self.right_lost_count = 0

        # =====================================================
        # 깜빡이
        # =====================================================

        # 처음에는 둘 다 OFF
        self.left_signal = False
        self.right_signal = False

        self.get_logger().info(
            'Lane Detection Started'
        )


    # =========================================================
    # 여러 Hough 선분을 대표 직선 하나로 평균
    # =========================================================

    def average_lane(self, lines):

        if len(lines) == 0:
            return None

        slopes = []
        intercepts = []
        weights = []

        for line in lines:

            x1, y1, x2, y2 = line

            dx = x2 - x1

            if abs(dx) < 2:
                continue

            slope = (
                (y2 - y1) / dx
            )

            # 너무 수평인 선 제거
            if abs(slope) < 0.3:
                continue

            # 너무 가파른 이상선 제거
            if abs(slope) > 6:
                continue

            intercept = (
                y1 - slope * x1
            )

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

        slope = np.average(
            slopes,
            weights=weights
        )

        intercept = np.average(
            intercepts,
            weights=weights
        )

        return (
            slope,
            intercept
        )


    # =========================================================
    # 특정 y 위치에서 차선 x좌표 계산
    # =========================================================

    def get_x(self, lane, y):

        if lane is None:
            return None

        slope, intercept = lane

        if abs(slope) < 0.001:
            return None

        x = int(
            (y - intercept) / slope
        )

        return x


    # =========================================================
    # 차선 그리기
    # =========================================================

    def draw_lane(
        self,
        frame,
        lane,
        color
    ):

        if lane is None:
            return

        slope, intercept = lane

        if abs(slope) < 0.001:
            return

        y1 = 460
        y2 = 270

        x1 = int(
            (y1 - intercept) / slope
        )

        x2 = int(
            (y2 - intercept) / slope
        )

        cv2.line(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            5
        )


    # =========================================================
    # 특정 차선과 차량 사이 거리
    # =========================================================

    def get_clearance(
        self,
        lane,
        side,
        y
    ):

        if lane is None:
            return None

        lane_x = self.get_x(
            lane,
            y
        )

        if lane_x is None:
            return None


        # =====================================================
        # 원근 보정
        #
        # y가 작을수록 화면상 차량 폭도 작게 계산
        # =====================================================

        scale = (
            y / 450.0
        )

        half_width = (
            self.HALF_CAR_WIDTH
            * scale
        )

        car_left = (
            self.SCREEN_CENTER
            - half_width
        )

        car_right = (
            self.SCREEN_CENTER
            + half_width
        )


        # LEFT 차선
        if side == 'left':

            clearance = (
                car_left
                - lane_x
            )


        # RIGHT 차선
        else:

            clearance = (
                lane_x
                - car_right
            )


        return clearance


    # =========================================================
    # 차선 하나 위험도 검사
    # =========================================================

    def check_lane_state(
        self,
        lane,
        side
    ):

        if lane is None:

            return (
                'NONE',
                []
            )


        distances = []


        for y in self.Y_POINTS:

            distance = self.get_clearance(
                lane,
                side,
                y
            )

            distances.append(
                distance
            )


        # =====================================================
        # DANGER
        #
        # ★ Y420에서 거리값이 0 이하가 되는 순간
        # DANGER
        #
        # distances 순서:
        # [0] = Y340
        # [1] = Y380
        # [2] = Y420
        # [3] = Y450
        # =====================================================

        d420 = distances[2]

        if (
            d420 is not None
            and d420 <= 0
        ):

            return (
                'DANGER',
                distances
            )


        # =====================================================
        # WARNING
        #
        # DANGER가 아니면서
        # Y340 / Y380 / Y420 / Y450 중
        # 하나라도 45px 이하
        # =====================================================

        for distance in distances:

            if (
                distance is not None
                and distance
                <= self.WARNING_DISTANCE
            ):

                return (
                    'WARNING',
                    distances
                )


        # =====================================================
        # NORMAL
        #
        # 전부 45px보다 멀면 NORMAL
        # =====================================================

        return (
            'NORMAL',
            distances
        )


    # =========================================================
    # 전체 상태 계산
    # =========================================================

    def calculate_state(
        self,
        left_lane,
        right_lane
    ):

        (
            left_state,
            left_distances
        ) = self.check_lane_state(
            left_lane,
            'left'
        )


        (
            right_state,
            right_distances
        ) = self.check_lane_state(
            right_lane,
            'right'
        )


        # 둘 다 없음
        if (
            left_state == 'NONE'
            and right_state == 'NONE'
        ):

            state = 'LANE LOST'


        # 하나라도 DANGER
        elif (
            left_state == 'DANGER'
            or right_state == 'DANGER'
        ):

            state = 'DANGER'


        # 하나라도 WARNING
        elif (
            left_state == 'WARNING'
            or right_state == 'WARNING'
        ):

            state = 'WARNING'


        else:

            state = 'NORMAL'


        return (
            state,
            left_distances,
            right_distances
        )


    # =========================================================
    # 차선 State -> 0/1 변환 후 UDP 전송
    #
    # DANGER / LANE LOST -> 1
    # WARNING / NORMAL   -> 0
    # =========================================================

    def send_lane_flag(self, state):

        if state in (
            "DANGER",
            "LANE LOST"
        ):
            lane_flag = 1

        else:
            lane_flag = 0

        try:
            packet = f"LANE:{lane_flag}"

            self.udp_socket.sendto(
                packet.encode("utf-8"),
                (
                    UDP_TARGET_IP,
                    UDP_TARGET_PORT
                )
            )

            if lane_flag != self.last_lane_flag:
                self.get_logger().info(
                    f"{state} -> {packet}"
                )
                self.last_lane_flag = lane_flag

        except Exception as e:
            self.get_logger().warning(
                f"UDP send failed: {e}"
            )


    # =========================================================
    # 깜빡이 ON 화면
    # =========================================================

    def show_pause_screen(
        self,
        frame
    ):

        BLUE = (
            255,
            0,
            0
        )

        YELLOW = (
            0,
            255,
            255
        )


        cv2.line(
            frame,
            (
                self.SCREEN_CENTER,
                0
            ),
            (
                self.SCREEN_CENTER,
                479
            ),
            BLUE,
            3
        )


        if self.left_signal:

            signal_text = (
                'LEFT SIGNAL ON'
            )

        else:

            signal_text = (
                'RIGHT SIGNAL ON'
            )


        cv2.putText(
            frame,
            signal_text,
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            YELLOW,
            2
        )


        cv2.putText(
            frame,
            'LANE DETECTION PAUSED',
            (20, 85),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            YELLOW,
            2
        )


        cv2.putText(
            frame,
            'Press same key again',
            (20, 120),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )


        cv2.imshow(
            'Lane Detection',
            frame
        )


    # =========================================================
    # 메인 카메라 처리
    # =========================================================

    def image_callback(
        self,
        msg
    ):

        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )

        frame = cv2.resize(
            frame,
            (
                self.WIDTH,
                self.HEIGHT
            )
        )


        # =====================================================
        # 깜빡이 ON
        #
        # 차선감지 완전 중지
        # =====================================================

        if (
            self.left_signal
            or self.right_signal
        ):

            # 깜빡이 사용 중에는 차선 경고 OFF
            self.send_lane_flag("NORMAL")

            self.show_pause_screen(
                frame
            )


            key = (
                cv2.waitKey(1)
                & 0xFF
            )


            # =================================================
            # L
            # =================================================

            if (
                key == ord('l')
                or key == ord('L')
            ):

                # 이미 LEFT ON이면 OFF
                if self.left_signal:

                    self.left_signal = False

                    # 새 차로에서 다시 시작하므로
                    # 이전 기억 초기화
                    self.prev_left = None
                    self.prev_right = None

                    self.left_lost_count = 0
                    self.right_lost_count = 0


                # RIGHT 켜져있었다면 LEFT로 변경
                else:

                    self.right_signal = False
                    self.left_signal = True


            # =================================================
            # R
            # =================================================

            elif (
                key == ord('r')
                or key == ord('R')
            ):

                if self.right_signal:

                    self.right_signal = False

                    self.prev_left = None
                    self.prev_right = None

                    self.left_lost_count = 0
                    self.right_lost_count = 0


                else:

                    self.left_signal = False
                    self.right_signal = True


            return


        # =====================================================
        # 여기부터 일반 차선감지
        # =====================================================


        # =====================================================
        # 1. Gray
        # =====================================================

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )


        # =====================================================
        # 2. Blur
        # =====================================================

        blur = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )


        # =====================================================
        # 3. Canny
        # =====================================================

        edges = cv2.Canny(
            blur,
            50,
            150
        )


        # =====================================================
        # 4. ROI
        #
        # 넓은 ROI 유지
        # =====================================================

        mask = np.zeros_like(
            edges
        )


        polygon = np.array([[
            (0, 479),
            (0, 220),
            (639, 220),
            (639, 479)
        ]])


        cv2.fillPoly(
            mask,
            polygon,
            255
        )


        roi = cv2.bitwise_and(
            edges,
            mask
        )


        # =====================================================
        # 5. Hough
        # =====================================================

        lines = cv2.HoughLinesP(
            roi,
            1,
            np.pi / 180,
            threshold=20,
            minLineLength=20,
            maxLineGap=120
        )


        # =====================================================
        # 6. LEFT / RIGHT 후보
        #
        # slope < 0 → LEFT
        # slope > 0 → RIGHT
        # =====================================================

        left_lines = []
        right_lines = []


        if lines is not None:

            for line in lines:

                x1, y1, x2, y2 = (
                    line[0]
                )


                dx = (
                    x2 - x1
                )


                if abs(dx) < 2:
                    continue


                slope = (
                    (y2 - y1)
                    / dx
                )


                # 거의 수평 제거
                if abs(slope) < 0.3:
                    continue


                # 너무 가파른 이상선 제거
                if abs(slope) > 6:
                    continue


                # =============================================
                # LEFT
                # =============================================

                if slope < 0:

                    left_lines.append(
                        (
                            x1,
                            y1,
                            x2,
                            y2
                        )
                    )


                # =============================================
                # RIGHT
                # =============================================

                elif slope > 0:

                    right_lines.append(
                        (
                            x1,
                            y1,
                            x2,
                            y2
                        )
                    )


        # =====================================================
        # 7. 현재 프레임 대표 차선
        # =====================================================

        current_left = self.average_lane(
            left_lines
        )


        current_right = self.average_lane(
            right_lines
        )


        # =====================================================
        # 8. LEFT
        #
        # 현재 실제 검출 > 5프레임 기억 > NOT FOUND
        # =====================================================

        if current_left is not None:

            left_lane = current_left

            self.prev_left = (
                current_left
            )

            self.left_lost_count = 0


        else:

            self.left_lost_count += 1


            if (
                self.prev_left is not None
                and
                self.left_lost_count
                <= self.HOLD_FRAMES
            ):

                left_lane = (
                    self.prev_left
                )


            else:

                left_lane = None


        # =====================================================
        # 9. RIGHT
        # =====================================================

        if current_right is not None:

            right_lane = current_right

            self.prev_right = (
                current_right
            )

            self.right_lost_count = 0


        else:

            self.right_lost_count += 1


            if (
                self.prev_right is not None
                and
                self.right_lost_count
                <= self.HOLD_FRAMES
            ):

                right_lane = (
                    self.prev_right
                )


            else:

                right_lane = None


        # =====================================================
        # 10. 상태 계산
        # =====================================================

        (
            state,
            left_distances,
            right_distances
        ) = self.calculate_state(
            left_lane,
            right_lane
        )

        # DANGER/LANE LOST = 1
        # WARNING/NORMAL   = 0
        self.send_lane_flag(state)


        # =====================================================
        # 색
        # =====================================================

        GREEN = (
            0,
            255,
            0
        )

        BLUE = (
            255,
            0,
            0
        )

        RED = (
            0,
            0,
            255
        )

        YELLOW = (
            0,
            255,
            255
        )


        if state == 'NORMAL':

            state_color = GREEN

        elif state == 'WARNING':

            state_color = YELLOW

        else:

            state_color = RED


        # =====================================================
        # 11. 차선 표시
        # =====================================================

        if left_lane is not None:

            self.draw_lane(
                frame,
                left_lane,
                GREEN
            )


        if right_lane is not None:

            self.draw_lane(
                frame,
                right_lane,
                GREEN
            )


        # =====================================================
        # 12. 화면 중앙 파란선
        # =====================================================

        cv2.line(
            frame,
            (
                self.SCREEN_CENTER,
                0
            ),
            (
                self.SCREEN_CENTER,
                479
            ),
            BLUE,
            3
        )


        # =====================================================
        # 13. Y340 / 380 / 420 / 450 표시
        # =====================================================

        for y in self.Y_POINTS:

            cv2.line(
                frame,
                (0, y),
                (639, y),
                (100, 100, 100),
                1
            )


        # =====================================================
        # 14. 글자 출력
        # =====================================================

        y_text = 25


        def write(
            text,
            color=(255, 255, 255)
        ):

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


        # =====================================================
        # LEFT
        # =====================================================

        if left_lane is not None:

            left_x = self.get_x(
                left_lane,
                self.Y_TRACK
            )

            if current_left is not None:

                write(
                    f'LEFT: {left_x} REAL'
                )

            else:

                write(
                    (
                        f'LEFT: {left_x} '
                        f'MEMORY '
                        f'{self.left_lost_count}/'
                        f'{self.HOLD_FRAMES}'
                    ),
                    YELLOW
                )


        else:

            write(
                'LEFT: NOT FOUND',
                RED
            )


        # =====================================================
        # RIGHT
        # =====================================================

        if right_lane is not None:

            right_x = self.get_x(
                right_lane,
                self.Y_TRACK
            )

            if current_right is not None:

                write(
                    f'RIGHT: {right_x} REAL'
                )

            else:

                write(
                    (
                        f'RIGHT: {right_x} '
                        f'MEMORY '
                        f'{self.right_lost_count}/'
                        f'{self.HOLD_FRAMES}'
                    ),
                    YELLOW
                )


        else:

            write(
                'RIGHT: NOT FOUND',
                RED
            )


        # =====================================================
        # 각 Y 거리 출력
        # =====================================================

        for i, y in enumerate(
            self.Y_POINTS
        ):

            if (
                len(left_distances) > i
                and
                left_distances[i]
                is not None
            ):

                write(
                    (
                        f'Y{y} L: '
                        f'{int(left_distances[i])}px'
                    )
                )


            if (
                len(right_distances) > i
                and
                right_distances[i]
                is not None
            ):

                write(
                    (
                        f'Y{y} R: '
                        f'{int(right_distances[i])}px'
                    )
                )


        # =====================================================
        # 최종 State
        # =====================================================

        cv2.putText(
            frame,
            f'State: {state}',
            (15, y_text + 7),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            state_color,
            2
        )


        # =====================================================
        # 키 설명
        # =====================================================

        cv2.putText(
            frame,
            'L : LEFT SIGNAL',
            (450, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1
        )


        cv2.putText(
            frame,
            'R : RIGHT SIGNAL',
            (450, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1
        )


        # =====================================================
        # 15. 화면 출력
        # =====================================================

        cv2.imshow(
            'Lane Detection',
            frame
        )


        cv2.imshow(
            'Gray',
            gray
        )


        cv2.imshow(
            'ROI Edge',
            roi
        )


        # =====================================================
        # 16. 키 입력
        # =====================================================

        key = (
            cv2.waitKey(1)
            & 0xFF
        )


        # LEFT 깜빡이 ON
        if (
            key == ord('l')
            or key == ord('L')
        ):

            self.left_signal = True
            self.right_signal = False


        # RIGHT 깜빡이 ON
        elif (
            key == ord('r')
            or key == ord('R')
        ):

            self.right_signal = True
            self.left_signal = False



def main(args=None):

    rclpy.init(args=args)

    node = CameraViewer()

    try:

        rclpy.spin(node)

    except KeyboardInterrupt:

        pass

    finally:

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()

        cv2.destroyAllWindows()


if __name__ == '__main__':

    main()
