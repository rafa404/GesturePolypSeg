#include <Wire.h>
#include <DFRobot_PAJ7620U2.h>

#include <hd44780.h>
#include <hd44780ioClass/hd44780_I2Cexp.h>

hd44780_I2Cexp lcd;
DFRobot_PAJ7620U2 paj;

void setup() {

  Serial.begin(115200);

  // LCD Initialize
  lcd.begin(16, 2);
  lcd.backlight();

  lcd.setCursor(0,0);
  lcd.print("Initializing");

  delay(1000);

  // Sensor Initialize
  while(paj.begin() != 0) {

    lcd.clear();
    lcd.setCursor(0,0);
    lcd.print("PAJ7620 Error");

    Serial.println("PAJ7620 init failed");

    delay(1000);
  }

  lcd.clear();
  lcd.setCursor(0,0);
  lcd.print("Gesture Ready");

  Serial.println("PAJ7620 Ready");

  paj.setGestureHighRate(false);
}

void loop() {

  DFRobot_PAJ7620U2::eGesture_t gesture;

  gesture = paj.getGesture();

  if (gesture != paj.eGestureNone) {

    lcd.clear();

    switch(gesture) {

      case 1:
        lcd.print("RIGHT");
        Serial.println("RIGHT");
        break;

      case 2:
        lcd.print("LEFT");
        Serial.println("LEFT");
        break;

      case 4:
        lcd.print("UP");
        Serial.println("UP");
        break;

      case 8:
        lcd.print("DOWN");
        Serial.println("DOWN");
        break;

      case 16:
        lcd.print("FORWARD");
        Serial.println("FORWARD");
        break;

      case 32:
        lcd.print("BACKWARD");
        Serial.println("BACKWARD");
        break;

      case 64:
        lcd.print("CLOCKWISE");
        Serial.println("CLOCKWISE");
        break;

      case 128:
        lcd.print("ANTI-CLOCK");
        Serial.println("ANTI CLOCKWISE");
        break;

      case 256:
        lcd.print("WAVE");
        Serial.println("WAVE");
        break;

      default:
        lcd.print("UNKNOWN");
        Serial.println("UNKNOWN");
        break;
    }

    delay(700);

    lcd.clear();
    lcd.print("Waiting...");
  }
}