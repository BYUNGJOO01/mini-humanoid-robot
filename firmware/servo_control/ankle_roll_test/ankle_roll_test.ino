#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>

constexpr uint8_t SDA_PIN = 5;    // XIAO D4
constexpr uint8_t SCL_PIN = 6;    // XIAO D5
constexpr uint8_t PWM_ADDRESS = 0x40;
constexpr uint8_t SERVO_CHANNEL = 4;   // Left ankle roll; use 9 for right.
constexpr uint16_t NEUTRAL_US = 1500;
constexpr uint16_t MIN_US = 1400;
constexpr uint16_t MAX_US = 1600;
constexpr uint16_t STEP_US = 10;

Adafruit_PWMServoDriver pwm(PWM_ADDRESS, Wire);
bool ready = false;
bool enabled = false;
uint16_t pulseUs = NEUTRAL_US;

void printHelp() {
  Serial.println("c = center, + / - = 10 us step, x = PWM off, ? = help");
}

void writePosition(uint16_t requestedUs) {
  pulseUs = constrain(requestedUs, MIN_US, MAX_US);
  pwm.writeMicroseconds(SERVO_CHANNEL, pulseUs);
  Serial.print("Target pulse: ");
  Serial.print(pulseUs);
  Serial.println(" us");
}

void setup() {
  Serial.begin(115200);
  if (!Wire.begin(SDA_PIN, SCL_PIN) || !pwm.begin()) {
    return;
  }

  // Full-off bit. Do not send a position until the user requests center.
  if (pwm.setPWM(SERVO_CHANNEL, 0, 4096) != 0) {
    return;
  }
  pwm.setPWMFreq(50);
  ready = true;
}

void loop() {
  const int command = Serial.read();
  if (command == -1 || command == '\r' || command == '\n') {
    delay(2);
    return;
  }
  if (!ready) {
    Serial.println("PCA9685 init failed. Check power, I2C address and wiring, then reset.");
    return;
  }

  switch (command) {
    case 'c':
      writePosition(NEUTRAL_US);
      enabled = true;
      break;
    case '+':
    case '-':
      if (enabled) {
        writePosition(command == '+' ? pulseUs + STEP_US : pulseUs - STEP_US);
      } else {
        Serial.println("Send c to center first.");
      }
      break;
    case 'x':
      if (pwm.setPWM(SERVO_CHANNEL, 0, 4096) == 0) {
        enabled = false;
        Serial.println("PWM off.");
      } else {
        Serial.println("PWM off failed. Disconnect servo power.");
      }
      break;
    default:
      printHelp();
  }
}
