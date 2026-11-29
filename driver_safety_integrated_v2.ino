// =====================================================
// DRIVER SAFETY - Integrated Output Controller
//
// Yellow LED : D2
// Red LED    : D3
// Buzzer     : D4
//
// HC-SR04
// Trig       : D8
// Echo       : D9
//
// Arduino -> Python:
//   DIST:34.25
//
// Python -> Arduino:
//   STATE:DROWSY,DROWSY_SCORE:72,YOLO:1,COLOR:1,PHONE:1,LANE:0,DIST:34.2,RISK:5
//
// Legacy input is still accepted:
//   OUTPUT:SAFE/WARNING/DANGER/CRITICAL
//   DROWSY:0/1, PHONE:0/1, LANE:0/1
// =====================================================

const int YELLOW_LED = 2;
const int RED_LED = 3;
const int BUZZER_PIN = 4;

const int TRIG_PIN = 8;
const int ECHO_PIN = 9;

const unsigned long SERIAL_TIMEOUT_MS = 1500;
const unsigned long WARNING_HOLD_MS = 1200;
const unsigned long RECOVERY_TIME_MS = 1800;
const unsigned long DISTANCE_SEND_INTERVAL_MS = 100;
const unsigned long CAUTION_ENTRY_MS = 250;
const unsigned long WARNING_ENTRY_MS = 450;

const int DISTANCE_DANGER_CM = 20;
const int DISTANCE_WARNING_CM = 50;

enum OutputState {
  NORMAL_STATE,
  CAUTION_STATE,
  WARNING_STATE,
  CRITICAL_STATE,
  COMMUNICATION_TIMEOUT_STATE
};

OutputState currentState = NORMAL_STATE;
OutputState candidateState = NORMAL_STATE;

unsigned long candidateSince = 0;
unsigned long recoverySince = 0;
unsigned long stateEnteredAt = 0;
unsigned long lastPacketReceived = 0;
unsigned long lastDistanceTime = 0;

String pythonState = "NORMAL";
int drowsyScore = 0;
bool yoloRisk = false;
bool colorRisk = false;
bool phoneRisk = false;
bool laneRisk = false;
int pythonRiskScore = 0;
float pythonDistanceCm = 999.0;
float localDistanceCm = 999.0;
int repeatedRiskCount = 0;


int severity(OutputState state) {
  if (state == CRITICAL_STATE || state == COMMUNICATION_TIMEOUT_STATE) {
    return 3;
  }
  if (state == WARNING_STATE) {
    return 2;
  }
  if (state == CAUTION_STATE) {
    return 1;
  }
  return 0;
}


float readDistanceCm() {
  digitalWrite(TRIG_PIN, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG_PIN, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG_PIN, LOW);

  long duration = pulseIn(ECHO_PIN, HIGH, 30000);

  if (duration == 0) {
    return 999.0;
  }

  return duration * 0.0343 / 2.0;
}


String getField(String msg, const String &key) {
  String prefix = key + ":";
  int start = msg.indexOf(prefix);

  if (start < 0) {
    return "";
  }

  start += prefix.length();
  int end = msg.indexOf(',', start);

  if (end < 0) {
    end = msg.length();
  }

  String value = msg.substring(start, end);
  value.trim();
  return value;
}


bool parseBoolField(String msg, const String &key, bool fallback) {
  String value = getField(msg, key);

  if (value.length() == 0) {
    return fallback;
  }

  return value.toInt() != 0;
}


void parsePacket(String msg) {
  String stateValue = getField(msg, "STATE");

  if (stateValue.length() > 0) {
    pythonState = stateValue;
  }

  String scoreValue = getField(msg, "DROWSY_SCORE");
  if (scoreValue.length() > 0) {
    drowsyScore = scoreValue.toInt();
  }

  yoloRisk = parseBoolField(msg, "YOLO", yoloRisk);
  colorRisk = parseBoolField(msg, "COLOR", colorRisk);
  phoneRisk = parseBoolField(msg, "PHONE", phoneRisk);
  laneRisk = parseBoolField(msg, "LANE", laneRisk);

  String distanceValue = getField(msg, "DIST");
  if (distanceValue.length() > 0) {
    pythonDistanceCm = distanceValue.toFloat();
  }

  String riskValue = getField(msg, "RISK");
  if (riskValue.length() > 0) {
    pythonRiskScore = riskValue.toInt();
  }
}


void parseLegacyMessage(String msg) {
  if (msg == "OUTPUT:SAFE") {
    pythonState = "NORMAL";
    pythonRiskScore = 0;
  } else if (msg == "OUTPUT:WARNING") {
    pythonState = "CAUTION";
    pythonRiskScore = 2;
  } else if (msg == "OUTPUT:DANGER") {
    pythonState = "DROWSY";
    pythonRiskScore = 4;
  } else if (msg == "OUTPUT:CRITICAL") {
    pythonState = "CRITICAL";
    pythonRiskScore = 6;
  } else if (msg.startsWith("DROWSY:")) {
    bool active = msg.substring(7).toInt() != 0;
    drowsyScore = active ? 75 : 0;
    pythonState = active ? "DROWSY" : "NORMAL";
  } else if (msg.startsWith("PHONE:")) {
    phoneRisk = msg.substring(6).toInt() != 0;
  } else if (msg.startsWith("LANE:")) {
    laneRisk = msg.substring(5).toInt() != 0;
  }
}


void receivePython() {
  while (Serial.available() > 0) {
    String msg = Serial.readStringUntil('\n');
    msg.trim();

    if (msg.length() == 0) {
      continue;
    }

    lastPacketReceived = millis();

    if (msg.startsWith("STATE:")) {
      parsePacket(msg);
    } else {
      parseLegacyMessage(msg);
    }
  }
}


OutputState evaluateRisk() {
  if (millis() - lastPacketReceived > SERIAL_TIMEOUT_MS) {
    return COMMUNICATION_TIMEOUT_STATE;
  }

  bool localDistanceDanger = localDistanceCm < DISTANCE_DANGER_CM;
  bool localDistanceWarning = (
    localDistanceCm >= DISTANCE_DANGER_CM
    &&
    localDistanceCm < DISTANCE_WARNING_CM
  );

  int riskScore = pythonRiskScore;

  if (pythonState == "DROWSY") {
    riskScore += 2;
  } else if (pythonState == "CRITICAL") {
    riskScore += 4;
  } else if (pythonState == "CAUTION") {
    riskScore += 1;
  }

  if (drowsyScore >= 85) {
    riskScore += 2;
  } else if (drowsyScore >= 60) {
    riskScore += 1;
  }

  if (yoloRisk) {
    riskScore += 2;
  }

  if (colorRisk) {
    riskScore += 1;
  }

  if (phoneRisk) {
    riskScore += 2;
  }

  if (laneRisk) {
    riskScore += 2;
  }

  if (localDistanceDanger) {
    riskScore += 3;
  } else if (localDistanceWarning) {
    riskScore += 1;
  }

  if (pythonState == "CRITICAL") {
    return CRITICAL_STATE;
  }

  if (
    localDistanceDanger
    &&
    (phoneRisk || laneRisk || pythonState == "DROWSY")
  ) {
    return CRITICAL_STATE;
  }

  if (pythonState == "DROWSY" && yoloRisk && colorRisk) {
    return CRITICAL_STATE;
  }

  if (riskScore >= 6) {
    return CRITICAL_STATE;
  }

  if (riskScore >= 4 || pythonState == "DROWSY") {
    return WARNING_STATE;
  }

  if (riskScore >= 2 || pythonState == "CAUTION") {
    return CAUTION_STATE;
  }

  return NORMAL_STATE;
}


void updateStateMachine(OutputState desiredState) {
  unsigned long now = millis();

  if (desiredState != candidateState) {
    candidateState = desiredState;
    candidateSince = now;
  }

  if (severity(desiredState) > severity(currentState)) {
    unsigned long hold = CAUTION_ENTRY_MS;

    if (desiredState == WARNING_STATE) {
      hold = WARNING_ENTRY_MS;
    } else if (desiredState == CRITICAL_STATE || desiredState == COMMUNICATION_TIMEOUT_STATE) {
      hold = 0;
    }

    if (now - candidateSince >= hold) {
      currentState = desiredState;
      stateEnteredAt = now;
      recoverySince = 0;
      repeatedRiskCount++;
    }

    return;
  }

  if (desiredState == currentState) {
    recoverySince = 0;
    return;
  }

  if (recoverySince == 0) {
    recoverySince = now;
    return;
  }

  unsigned long requiredRecovery = RECOVERY_TIME_MS;
  if (currentState == WARNING_STATE || currentState == CRITICAL_STATE) {
    requiredRecovery += WARNING_HOLD_MS;
  }

  if (now - recoverySince >= requiredRecovery) {
    currentState = desiredState;
    stateEnteredAt = now;
    recoverySince = 0;

    if (currentState == NORMAL_STATE) {
      repeatedRiskCount = 0;
    }
  }
}


void applyOutput() {
  unsigned long now = millis();

  if (currentState == NORMAL_STATE) {
    digitalWrite(YELLOW_LED, LOW);
    digitalWrite(RED_LED, LOW);
    noTone(BUZZER_PIN);
  } else if (currentState == CAUTION_STATE) {
    digitalWrite(YELLOW_LED, HIGH);
    digitalWrite(RED_LED, LOW);
    noTone(BUZZER_PIN);
  } else if (currentState == WARNING_STATE) {
    digitalWrite(YELLOW_LED, LOW);
    digitalWrite(RED_LED, HIGH);

    bool buzzerOn = ((now - stateEnteredAt) / 250) % 2 == 0;
    if (buzzerOn) {
      tone(BUZZER_PIN, 1100);
    } else {
      noTone(BUZZER_PIN);
    }
  } else {
    bool blinkState = (now / 160) % 2 == 0;
    digitalWrite(YELLOW_LED, blinkState ? HIGH : LOW);
    digitalWrite(RED_LED, blinkState ? HIGH : LOW);

    bool pulse = (now / 120) % 2 == 0;
    if (pulse) {
      tone(BUZZER_PIN, currentState == COMMUNICATION_TIMEOUT_STATE ? 700 : 1800);
    } else {
      noTone(BUZZER_PIN);
    }
  }
}


void setup() {
  pinMode(YELLOW_LED, OUTPUT);
  pinMode(RED_LED, OUTPUT);
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(TRIG_PIN, OUTPUT);
  pinMode(ECHO_PIN, INPUT);

  Serial.begin(9600);
  Serial.setTimeout(20);

  lastPacketReceived = millis();
  candidateSince = millis();
  stateEnteredAt = millis();
}


void loop() {
  receivePython();

  if (millis() - lastDistanceTime >= DISTANCE_SEND_INTERVAL_MS) {
    lastDistanceTime = millis();
    localDistanceCm = readDistanceCm();

    Serial.print("DIST:");
    Serial.println(localDistanceCm);
  }

  OutputState desiredState = evaluateRisk();
  updateStateMachine(desiredState);
  applyOutput();
}
