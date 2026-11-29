from collections import deque
import time

import cv2
import numpy as np

from safety_config import (
    BLINK_FREQUENCY_THRESHOLD,
    BLINK_WINDOW_SEC,
    COLOR_CONFIDENCE_THRESHOLD,
    COLOR_MASK_RATIO_THRESHOLD,
    DEBUG_LOG_INTERVAL_SEC,
    DISTANCE_DANGER_CM,
    DISTANCE_WARNING_CM,
    EXTREME_LOW_LIGHT_THRESHOLD,
    EYE_CLOSED_CAUTION_SEC,
    EYE_CLOSED_CRITICAL_SEC,
    EYE_CLOSED_DROWSY_SEC,
    LOW_LIGHT_THRESHOLD,
    MIN_CLOSURE_EVENT_SEC,
    PERCLOS_CAUTION_THRESHOLD,
    PERCLOS_DROWSY_THRESHOLD,
    PERCLOS_WINDOW_SEC,
    RECOVERY_TIME_MS,
    RISK_COLORS,
    STATE_ENTRY_HOLD_SEC,
    YOLO_FAST_CONFIDENCE_THRESHOLD,
    YOLO_MAX_STALE_SEC,
    YOLO_TEMPORAL_MIN_HITS,
    YOLO_TEMPORAL_WINDOW,
)


STATE_SEVERITY = {
    "NORMAL": 0,
    "CAUTION": 1,
    "DROWSY": 2,
    "CRITICAL": 3,
}


def clamp(value, low, high):
    return max(low, min(high, value))


class TemporalBinarySmoother:
    def __init__(
        self,
        window=YOLO_TEMPORAL_WINDOW,
        min_hits=YOLO_TEMPORAL_MIN_HITS,
        fast_confidence=YOLO_FAST_CONFIDENCE_THRESHOLD,
        max_stale_sec=YOLO_MAX_STALE_SEC,
    ):
        self.samples = deque(maxlen=window)
        self.min_hits = min_hits
        self.fast_confidence = fast_confidence
        self.max_stale_sec = max_stale_sec
        self.last_positive_time = 0.0

    def update(self, detected, confidence, inference_ms, now=None):
        now = time.time() if now is None else now
        confidence = float(confidence or 0.0)
        raw_detected = bool(detected)

        self.samples.append({
            "detected": raw_detected,
            "confidence": confidence,
            "time": now,
        })

        if raw_detected:
            self.last_positive_time = now

        hits = sum(1 for sample in self.samples if sample["detected"])
        total = len(self.samples)
        max_confidence = max(
            [sample["confidence"] for sample in self.samples],
            default=0.0,
        )
        avg_confidence = (
            sum(sample["confidence"] for sample in self.samples) / total
            if total
            else 0.0
        )

        fast_positive = raw_detected and confidence >= self.fast_confidence
        stable_positive = hits >= self.min_hits
        fresh_recent_positive = (
            self.last_positive_time > 0.0
            and now - self.last_positive_time <= self.max_stale_sec
        )
        detected_smoothed = fast_positive or (stable_positive and fresh_recent_positive)

        fps = 1000.0 / inference_ms if inference_ms > 0 else 0.0

        return {
            "raw_detected": raw_detected,
            "detected": bool(detected_smoothed),
            "confidence": confidence,
            "max_confidence": max_confidence,
            "avg_confidence": avg_confidence,
            "hits": hits,
            "total": total,
            "inference_ms": float(inference_ms),
            "fps": fps,
        }


class DrowsinessMonitor:
    def __init__(self):
        self.closed_start = None
        self.last_update = None
        self.was_closed = False
        self.closure_events = deque()
        self.perclos_samples = deque()
        self.last_report = self._empty_report()

    def _empty_report(self):
        return {
            "state": "NORMAL",
            "score": 0,
            "eye_closed": False,
            "eye_closed_duration": 0.0,
            "closure_count_window": 0,
            "perclos": 0.0,
        }

    def update(self, eye_closed, valid=True, now=None):
        now = time.time() if now is None else now

        if not valid:
            self.closed_start = None
            self.was_closed = False
            self.last_update = now
            self.last_report = self._empty_report()
            return self.last_report

        if self.last_update is None:
            self.last_update = now

        dt = clamp(now - self.last_update, 0.0, 0.5)
        self.last_update = now

        eye_closed = bool(eye_closed)

        if eye_closed and self.closed_start is None:
            self.closed_start = now

        if not eye_closed and self.closed_start is not None:
            duration = now - self.closed_start
            if duration >= MIN_CLOSURE_EVENT_SEC:
                self.closure_events.append((now, duration))
            self.closed_start = None

        closed_duration = now - self.closed_start if self.closed_start is not None else 0.0
        self.perclos_samples.append((now, dt, dt if eye_closed else 0.0))

        while self.closure_events and now - self.closure_events[0][0] > BLINK_WINDOW_SEC:
            self.closure_events.popleft()

        while self.perclos_samples and now - self.perclos_samples[0][0] > PERCLOS_WINDOW_SEC:
            self.perclos_samples.popleft()

        total_time = sum(sample[1] for sample in self.perclos_samples)
        closed_time = sum(sample[2] for sample in self.perclos_samples)
        perclos = closed_time / total_time if total_time > 0.0 else 0.0
        closure_count = len(self.closure_events)

        duration_score = 0
        if closed_duration >= EYE_CLOSED_CRITICAL_SEC:
            duration_score = 100
        elif closed_duration >= EYE_CLOSED_DROWSY_SEC:
            duration_score = 70
        elif closed_duration >= EYE_CLOSED_CAUTION_SEC:
            duration_score = 35

        blink_score = clamp(
            int((closure_count / max(1, BLINK_FREQUENCY_THRESHOLD)) * 35),
            0,
            35,
        )
        perclos_score = clamp(int(perclos * 160), 0, 70)
        score = clamp(max(duration_score, blink_score + perclos_score), 0, 100)

        if closed_duration >= EYE_CLOSED_CRITICAL_SEC or score >= 90:
            state = "CRITICAL"
        elif closed_duration >= EYE_CLOSED_DROWSY_SEC or perclos >= PERCLOS_DROWSY_THRESHOLD or score >= 65:
            state = "DROWSY"
        elif (
            closed_duration >= EYE_CLOSED_CAUTION_SEC
            or perclos >= PERCLOS_CAUTION_THRESHOLD
            or closure_count >= BLINK_FREQUENCY_THRESHOLD
            or score >= 35
        ):
            state = "CAUTION"
        else:
            state = "NORMAL"

        self.was_closed = eye_closed
        self.last_report = {
            "state": state,
            "score": int(score),
            "eye_closed": eye_closed,
            "eye_closed_duration": float(closed_duration),
            "closure_count_window": int(closure_count),
            "perclos": float(perclos),
        }
        return self.last_report


class ColorAnalyzer:
    def __init__(self):
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def analyze(self, frame_bgr, box=None):
        h, w = frame_bgr.shape[:2]

        if box is None:
            x1 = int(w * 0.35)
            y1 = int(h * 0.30)
            x2 = int(w * 0.65)
            y2 = int(h * 0.70)
        else:
            x1, y1, x2, y2 = box
            pad_x = int((x2 - x1) * 0.08)
            pad_y = int((y2 - y1) * 0.08)
            x1 = clamp(x1 - pad_x, 0, w - 1)
            y1 = clamp(y1 - pad_y, 0, h - 1)
            x2 = clamp(x2 + pad_x, x1 + 1, w)
            y2 = clamp(y2 + pad_y, y1 + 1, h)

        roi = frame_bgr[int(y1):int(y2), int(x1):int(x2)]
        if roi.size == 0:
            return self._unknown()

        mean_bgr = tuple(float(v) for v in cv2.mean(roi)[:3])
        brightness = float(np.mean(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)))

        analysis_roi = roi
        low_light = brightness < LOW_LIGHT_THRESHOLD
        if low_light and brightness >= EXTREME_LOW_LIGHT_THRESHOLD:
            analysis_roi = self._enhance_low_light(roi)
        elif brightness < EXTREME_LOW_LIGHT_THRESHOLD:
            return {
                **self._unknown(),
                "color": "LOW_LIGHT",
                "brightness": brightness,
                "mean_bgr": mean_bgr,
                "low_light": True,
            }

        hsv = cv2.cvtColor(analysis_roi, cv2.COLOR_BGR2HSV)
        mean_hsv = tuple(float(v) for v in cv2.mean(hsv)[:3])

        masks = {
            "RED": self._red_mask(hsv),
            "YELLOW": cv2.inRange(hsv, (15, 60, 45), (38, 255, 255)),
            "GREEN": cv2.inRange(hsv, (40, 45, 35), (85, 255, 255)),
            "BLUE": cv2.inRange(hsv, (90, 45, 35), (130, 255, 255)),
        }

        area = float(roi.shape[0] * roi.shape[1])
        ratios = {
            name: float(cv2.countNonZero(mask)) / area
            for name, mask in masks.items()
        }
        color = max(ratios, key=ratios.get)
        mask_ratio = ratios[color]

        b, g, r = mean_bgr
        rgb_support = self._rgb_support(color, r, g, b)
        saturation_support = clamp((mean_hsv[1] - 35.0) / 120.0, 0.0, 1.0)
        confidence = clamp(
            (mask_ratio / max(COLOR_MASK_RATIO_THRESHOLD, 0.01)) * 0.55
            + rgb_support * 0.30
            + saturation_support * 0.15,
            0.0,
            1.0,
        )

        if mask_ratio < COLOR_MASK_RATIO_THRESHOLD or confidence < COLOR_CONFIDENCE_THRESHOLD:
            color = "COLOR_UNKNOWN"

        return {
            "color": color,
            "confidence": float(confidence),
            "mask_ratio": float(mask_ratio),
            "brightness": brightness,
            "mean_bgr": mean_bgr,
            "mean_hsv": mean_hsv,
            "low_light": bool(low_light),
            "risk": color in RISK_COLORS and confidence >= COLOR_CONFIDENCE_THRESHOLD,
        }

    def _enhance_low_light(self, roi):
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        hsv[:, :, 2] = self.clahe.apply(hsv[:, :, 2])
        enhanced = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        gamma = 0.75
        table = np.array([
            ((i / 255.0) ** gamma) * 255
            for i in range(256)
        ]).astype("uint8")
        return cv2.LUT(enhanced, table)

    def _red_mask(self, hsv):
        lower = cv2.inRange(hsv, (0, 65, 45), (10, 255, 255))
        upper = cv2.inRange(hsv, (170, 65, 45), (180, 255, 255))
        return cv2.bitwise_or(lower, upper)

    def _rgb_support(self, color, r, g, b):
        if color == "RED":
            return 1.0 if r > g * 1.25 and r > b * 1.25 else 0.25
        if color == "YELLOW":
            return 1.0 if r > b * 1.25 and g > b * 1.25 else 0.25
        if color == "GREEN":
            return 1.0 if g > r * 1.15 and g > b * 1.15 else 0.25
        if color == "BLUE":
            return 1.0 if b > r * 1.15 and b > g * 1.15 else 0.25
        return 0.0

    def _unknown(self):
        return {
            "color": "COLOR_UNKNOWN",
            "confidence": 0.0,
            "mask_ratio": 0.0,
            "brightness": 0.0,
            "mean_bgr": (0.0, 0.0, 0.0),
            "mean_hsv": (0.0, 0.0, 0.0),
            "low_light": False,
            "risk": False,
        }


class RiskFusion:
    def __init__(self):
        self.current_state = "NORMAL"
        self.candidate_state = "NORMAL"
        self.candidate_since = time.time()
        self.recovery_since = None
        self.last_state_change = time.time()
        self.repeated_risk_count = 0

    def update(self, drowsiness, yolo, color, phone_use, lane_flag, distance_cm, now=None):
        now = time.time() if now is None else now

        lane_departure = int(lane_flag) == 1
        distance_danger = distance_cm < DISTANCE_DANGER_CM
        distance_warning = DISTANCE_DANGER_CM <= distance_cm < DISTANCE_WARNING_CM
        yolo_risk = bool(yolo.get("detected"))
        color_risk = bool(color.get("risk"))

        risk_score = 0
        reasons = []

        if drowsiness["state"] == "CRITICAL":
            risk_score += 4
            reasons.append("CRITICAL_DROWSINESS")
        elif drowsiness["state"] == "DROWSY":
            risk_score += 2
            reasons.append("DROWSINESS")
        elif drowsiness["state"] == "CAUTION":
            risk_score += 1
            reasons.append("DROWSINESS_CAUTION")

        if phone_use:
            risk_score += 2
            reasons.append("PHONE_USE")
        elif yolo_risk:
            risk_score += 2
            reasons.append("YOLO_RISK")

        if color_risk:
            risk_score += 1
            reasons.append("COLOR_RISK")

        if lane_departure:
            risk_score += 2
            reasons.append("LANE_DEPARTURE")

        if distance_danger:
            risk_score += 3
            reasons.append("COLLISION_RISK")
        elif distance_warning:
            risk_score += 1
            reasons.append("LOW_DISTANCE")

        critical_override = (
            drowsiness["state"] == "CRITICAL"
            or (distance_danger and (phone_use or lane_departure or drowsiness["state"] in ("DROWSY", "CRITICAL")))
            or (drowsiness["state"] == "DROWSY" and yolo_risk and color_risk)
        )

        if critical_override or risk_score >= 6:
            raw_state = "CRITICAL"
        elif drowsiness["state"] == "DROWSY" or risk_score >= 4:
            raw_state = "DROWSY"
        elif risk_score >= 2 or drowsiness["state"] == "CAUTION":
            raw_state = "CAUTION"
        else:
            raw_state = "NORMAL"

        state = self._apply_hysteresis(raw_state, now)
        reason = " + ".join(reasons) if reasons else "NORMAL"
        action = self._action_for(state, reasons, distance_danger)

        if state != "NORMAL":
            self.repeated_risk_count += 1
        else:
            self.repeated_risk_count = 0

        return {
            "state": state,
            "raw_state": raw_state,
            "risk_score": int(risk_score),
            "reason": reason,
            "action": action,
            "lane_departure": lane_departure,
            "distance_warning": distance_warning,
            "distance_danger": distance_danger,
            "yolo_risk": yolo_risk,
            "color_risk": color_risk,
            "phone_use": bool(phone_use),
            "repeated_risk_count": int(self.repeated_risk_count),
        }

    def _apply_hysteresis(self, raw_state, now):
        raw_severity = STATE_SEVERITY[raw_state]
        current_severity = STATE_SEVERITY[self.current_state]

        if raw_state != self.candidate_state:
            self.candidate_state = raw_state
            self.candidate_since = now

        if raw_severity > current_severity:
            fast_entry = raw_state in ("CAUTION", "CRITICAL")
            held_enough = now - self.candidate_since >= STATE_ENTRY_HOLD_SEC
            if fast_entry or held_enough:
                self.current_state = raw_state
                self.last_state_change = now
                self.recovery_since = None
            return self.current_state

        if raw_severity == current_severity:
            self.recovery_since = None
            return self.current_state

        if self.recovery_since is None:
            self.recovery_since = now
            return self.current_state

        if now - self.recovery_since >= RECOVERY_TIME_MS / 1000.0:
            self.current_state = raw_state
            self.last_state_change = now
            self.recovery_since = None

        return self.current_state

    def _action_for(self, state, reasons, distance_danger):
        reason_set = set(reasons)
        if state == "CRITICAL":
            if distance_danger:
                return "BRAKE NOW AND STOP SAFELY"
            return "STOP SAFELY NOW"
        if state == "DROWSY":
            if "PHONE_USE" in reason_set:
                return "PUT PHONE DOWN AND TAKE A BREAK"
            return "TAKE A BREAK"
        if state == "CAUTION":
            if "LANE_DEPARTURE" in reason_set:
                return "RETURN TO LANE"
            if "LOW_DISTANCE" in reason_set:
                return "KEEP SAFE DISTANCE"
            return "PAY ATTENTION"
        return "NORMAL DRIVING"


class DebugStateLogger:
    def __init__(self, debug=False):
        self.debug = debug
        self.last_state = None
        self.last_log_time = 0.0

    def log(self, drowsiness, yolo, color, risk, now=None):
        now = time.time() if now is None else now
        changed = risk["state"] != self.last_state
        due = self.debug and now - self.last_log_time >= DEBUG_LOG_INTERVAL_SEC

        if not (changed or due):
            return

        print()
        print("[DROWSINESS]")
        print(f"eye_closed_duration = {drowsiness['eye_closed_duration']:.2f} sec")
        print(f"closure_count_{int(BLINK_WINDOW_SEC)}s = {drowsiness['closure_count_window']}")
        print(f"perclos = {drowsiness['perclos']:.2f}")
        print(f"drowsiness_score = {drowsiness['score']}")
        print(f"state = {drowsiness['state']}")
        print()
        print("[VISION]")
        print(f"yolo_confidence = {yolo['confidence']:.2f}")
        print(f"detection_count = {yolo['hits']}/{yolo['total']}")
        print(f"yolo_inference_ms = {yolo['inference_ms']:.1f}")
        print(f"fps = {yolo['fps']:.1f}")
        print(f"brightness = {color['brightness']:.1f}")
        print(f"color = {color['color']}")
        print(f"color_confidence = {color['confidence']:.2f}")
        print(f"color_mask_ratio = {color['mask_ratio']:.2f}")
        print()
        print("[SYSTEM]")
        print(f"previous_state = {self.last_state or 'NONE'}")
        print(f"current_state = {risk['state']}")
        print(f"risk_score = {risk['risk_score']}")
        print(f"reason = {risk['reason']}")
        print()

        self.last_state = risk["state"]
        self.last_log_time = now


def build_serial_packet(drowsiness, yolo, color, risk, lane_flag, distance_cm):
    return (
        f"STATE:{risk['state']},"
        f"DROWSY_SCORE:{int(drowsiness['score'])},"
        f"YOLO:{1 if yolo.get('detected') else 0},"
        f"COLOR:{1 if color.get('risk') else 0},"
        f"PHONE:{1 if risk.get('phone_use') else 0},"
        f"LANE:{int(lane_flag)},"
        f"DIST:{float(distance_cm):.1f},"
        f"RISK:{int(risk['risk_score'])}\n"
    )
