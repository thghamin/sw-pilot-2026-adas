import socket
import re
import time

from safety_fusion import build_serial_packet

try:
    import serial
except ImportError:
    serial = None


class IntegratedDecision:

    def __init__(
        self,
        com_port="COM3",
        baud_rate=9600,
        lane_udp_port=5005,
        distance_warning_cm=50.0,
        distance_danger_cm=20.0
    ):

        # =====================================================
        # Lane UDP
        # =====================================================

        self.lane_socket = socket.socket(
            socket.AF_INET,
            socket.SOCK_DGRAM
        )

        self.lane_socket.bind(
            ("0.0.0.0", lane_udp_port)
        )

        self.lane_socket.setblocking(False)

        # Gazebo:
        # 1 = DANGER or LANE LOST
        # 0 = WARNING or NORMAL
        self.lane_flag = 0
        self.last_lane_rx_time = 0.0


        # =====================================================
        # Arduino Serial
        # =====================================================

        self.arduino = None
        self.arduino_connected = False

        if serial is not None:

            try:
                self.arduino = serial.Serial(
                    com_port,
                    baud_rate,
                    timeout=0.02
                )

                time.sleep(2)

                self.arduino_connected = True

                print(
                    f"Arduino {com_port} Connected"
                )

            except Exception as e:

                print(
                    "Arduino 미연결 -> Python Only Mode"
                )

                print(e)


        # =====================================================
        # Distance
        # =====================================================

        self.distance_cm = 999.0

        self.distance_warning_cm = (
            distance_warning_cm
        )

        self.distance_danger_cm = (
            distance_danger_cm
        )


        # 같은 명령 반복 전송 방지
        self.last_output = None


    # =========================================================
    # Gazebo lane 0/1 받기
    # =========================================================

    def receive_lane(self):

        while True:

            try:
                data, _ = (
                    self.lane_socket.recvfrom(
                        1024
                    )
                )

            except BlockingIOError:
                break

            except Exception:
                break


            text = data.decode(
                "utf-8",
                errors="ignore"
            ).strip()


            if text == "LANE:1":

                self.lane_flag = 1

                self.last_lane_rx_time = (
                    time.time()
                )


            elif text == "LANE:0":

                self.lane_flag = 0

                self.last_lane_rx_time = (
                    time.time()
                )


    # =========================================================
    # Arduino 거리값 받기
    #
    # 지원:
    # DIST:15.90
    # Distance: 15.90 cm
    # =========================================================

    def receive_distance(self):

        if not self.arduino_connected:
            return


        try:

            while (
                self.arduino.in_waiting
                >
                0
            ):

                line = (
                    self.arduino.readline()
                    .decode(
                        "utf-8",
                        errors="ignore"
                    )
                    .strip()
                )


                match = re.search(
                    r"(?:DIST:|Distance:\\s*)"
                    r"([0-9]+(?:\\.[0-9]+)?)",
                    line
                )


                if match:

                    self.distance_cm = float(
                        match.group(1)
                    )


        except Exception:
            pass


    # =========================================================
    # Arduino 출력 명령
    # =========================================================

    def send_output(self, output):

        if output == self.last_output:
            return


        self.last_output = output

        print(
            f"Python -> Arduino : "
            f"OUTPUT:{output}"
        )


        if not self.arduino_connected:
            return


        try:

            self.arduino.write(
                (
                    f"OUTPUT:{output}\\n"
                ).encode("utf-8")
            )

        except Exception as e:

            print(
                f"Arduino send error: {e}"
            )


    def send_state_packet(
        self,
        state,
        drowsy_score,
        yolo_risk,
        color_risk,
        phone_use,
        lane_flag,
        distance_cm,
        risk_score
    ):

        drowsiness = {
            "state": state,
            "score": int(drowsy_score),
            "eye_closed": bool(drowsy_score >= 60),
            "eye_closed_duration": 0.0,
            "closure_count_window": 0,
            "perclos": 0.0,
        }

        yolo = {
            "detected": bool(yolo_risk),
            "confidence": 1.0 if yolo_risk else 0.0,
        }

        color = {
            "risk": bool(color_risk),
        }

        risk = {
            "state": state,
            "risk_score": int(risk_score),
            "phone_use": bool(phone_use),
        }

        packet = build_serial_packet(
            drowsiness=drowsiness,
            yolo=yolo,
            color=color,
            risk=risk,
            lane_flag=lane_flag,
            distance_cm=distance_cm,
        )

        if packet == self.last_output:
            return

        self.last_output = packet

        print(
            f"Python -> Arduino : {packet.strip()}"
        )

        if not self.arduino_connected:
            return

        try:
            self.arduino.write(
                packet.encode("utf-8")
            )

        except Exception as e:

            print(
                f"Arduino send error: {e}"
            )


    # =========================================================
    # 통합 판단
    #
    # final_v3.py의:
    # drowsy
    # phone_use
    #
    # Gazebo:
    # lane_flag
    #
    # Arduino:
    # distance_cm
    # =========================================================

    def update(
        self,
        drowsy=False,
        phone_use=False
    ):

        self.receive_lane()

        self.receive_distance()


        # =====================================================
        # 상태 boolean
        # =====================================================

        lane_departure = (
            self.lane_flag == 1
        )


        distance_danger = (
            self.distance_cm
            <
            self.distance_danger_cm
        )


        distance_warning = (
            self.distance_danger_cm
            <=
            self.distance_cm
            <
            self.distance_warning_cm
        )


        # =====================================================
        # 복합 위험 개수
        # =====================================================

        major_count = sum([
            bool(phone_use),
            bool(drowsy),
            bool(lane_departure),
            bool(distance_danger)
        ])


        # =====================================================
        # 1. 복합 위험 -> CRITICAL
        # =====================================================

        if major_count >= 2:

            status = "CRITICAL"

            reasons = []

            if phone_use:
                reasons.append(
                    "PHONE USE"
                )

            if drowsy:
                reasons.append(
                    "DROWSINESS"
                )

            if lane_departure:
                reasons.append(
                    "LANE DEPARTURE"
                )

            if distance_danger:
                reasons.append(
                    "COLLISION RISK"
                )


            reason = " + ".join(
                reasons
            )


            if (
                drowsy
                and
                distance_danger
            ):

                action = (
                    "BRAKE AND STOP SAFELY"
                )


            elif (
                lane_departure
                and
                distance_danger
            ):

                action = (
                    "BRAKE NOW AND RETURN TO LANE"
                )


            elif (
                drowsy
                and
                lane_departure
            ):

                action = (
                    "SLOW DOWN AND STOP SAFELY"
                )


            elif (
                phone_use
                and
                lane_departure
            ):

                action = (
                    "PUT PHONE DOWN AND RETURN TO LANE"
                )


            elif (
                phone_use
                and
                distance_danger
            ):

                action = (
                    "PUT PHONE DOWN AND BRAKE NOW"
                )


            else:

                action = (
                    "REDUCE SPEED AND STOP SAFELY"
                )


            arduino_output = "CRITICAL"


        # =====================================================
        # 2. 휴대폰 -> 즉시 부저 + 빨간 LED
        # =====================================================

        elif phone_use:

            status = "DANGER"

            reason = "PHONE USE"

            action = "PUT PHONE DOWN"

            arduino_output = "DANGER"


        # =====================================================
        # 3. 졸음 -> 즉시 부저 + 빨간 LED
        # =====================================================

        elif drowsy:

            status = "DANGER"

            reason = "DROWSINESS"

            action = "TAKE A BREAK"

            arduino_output = "DANGER"


        # =====================================================
        # 4. 거리 DANGER
        # =====================================================

        elif distance_danger:

            status = "DANGER"

            reason = "COLLISION RISK"

            action = "BRAKE NOW"

            arduino_output = "DANGER"


        # =====================================================
        # 5. Lane = 1
        #
        # Gazebo State DANGER / LANE LOST
        # -> 노란 경고등
        # =====================================================

        elif lane_departure:

            status = "WARNING"

            reason = "LANE DEPARTURE"

            action = "RETURN TO LANE"

            arduino_output = "WARNING"


        # =====================================================
        # 6. 거리 WARNING
        # =====================================================

        elif distance_warning:

            status = "WARNING"

            reason = "LOW SAFE DISTANCE"

            action = "KEEP SAFE DISTANCE"

            arduino_output = "WARNING"


        # =====================================================
        # 7. 정상
        # =====================================================

        else:

            status = "SAFE"

            reason = "NORMAL"

            action = "NORMAL DRIVING"

            arduino_output = "SAFE"


        packet_state = {
            "SAFE": "NORMAL",
            "WARNING": "CAUTION",
            "DANGER": "DROWSY",
            "CRITICAL": "CRITICAL",
        }.get(status, "NORMAL")

        risk_score = 0
        if drowsy:
            risk_score += 2
        if phone_use:
            risk_score += 2
        if lane_departure:
            risk_score += 2
        if distance_danger:
            risk_score += 3
        elif distance_warning:
            risk_score += 1
        if status == "CRITICAL":
            risk_score = max(risk_score, 6)

        self.send_state_packet(
            state=packet_state,
            drowsy_score=75 if drowsy else 0,
            yolo_risk=phone_use,
            color_risk=False,
            phone_use=phone_use,
            lane_flag=self.lane_flag,
            distance_cm=self.distance_cm,
            risk_score=risk_score,
        )


        return {
            "status": status,
            "reason": reason,
            "action": action,

            "phone_use": bool(
                phone_use
            ),

            "drowsy": bool(
                drowsy
            ),

            "lane": int(
                self.lane_flag
            ),

            "distance_cm": float(
                self.distance_cm
            ),

            "distance_warning": bool(
                distance_warning
            ),

            "distance_danger": bool(
                distance_danger
            )
        }


    # =========================================================
    # 종료
    # =========================================================

    def close(self):

        try:
            self.send_output(
                "SAFE"
            )
        except Exception:
            pass


        try:
            self.lane_socket.close()
        except Exception:
            pass


        try:

            if (
                self.arduino_connected
                and
                self.arduino is not None
            ):

                self.arduino.close()

        except Exception:
            pass
