# GesturePolypSeg

**A Hand-Gesture-Controlled Interface for Uncertainty-Aware Polyp Segmentation**

![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyQt6](https://img.shields.io/badge/UI-PyQt6-green)
![PyTorch](https://img.shields.io/badge/Model-PyTorch-ee4c2c)
![Arduino](https://img.shields.io/badge/Hardware-Arduino-00979d)
![Research Demo](https://img.shields.io/badge/Type-Research%20Demo-purple)
![Not for clinical use](https://img.shields.io/badge/Clinical%20Use-No-red)

GesturePolypSeg is a PyQt6 desktop HCI demo for colonoscopy polyp segmentation using a trained SwinV2-based segmentation model with prediction mask, overlay visualization, Grad-CAM / attention-style visualization, EDL uncertainty, boundary uncertainty, keyboard navigation, and optional Arduino Uno + PAJ7620U2 hand-gesture control.

> **Warning:** Academic research/HCI demo only. Not for clinical diagnosis.

## Screenshots

| App Interface | Input Image | Prediction Mask |
|---|---|---|
| ![App Interface](docs/screenshots/app_interface.png) | ![Input Image](docs/screenshots/uploaded_polyp_image.png) | ![Prediction Mask](docs/screenshots/prediction_mask.png) |

| Overlay / All Results | EDL Uncertainty | Boundary Uncertainty / Grad-CAM |
|---|---|---|
| ![All Results](docs/screenshots/all_results.png) | ![EDL Uncertainty](docs/screenshots/edl.png) | ![Boundary Uncertainty](docs/screenshots/boundary_uncertainty.png)<br>![Grad-CAM](docs/screenshots/grad_cam.png) |

Hardware setup image is not included yet. Place a hardware setup photo at:

```text
docs/hardware/hardware_setup.jpg
```

## Features

- Load colonoscopy image
- Run SwinV2-based binary polyp segmentation
- View original image
- View predicted mask
- View mask overlay
- View Grad-CAM / attention-style map
- View EDL uncertainty
- View boundary uncertainty
- View all results
- Keyboard navigation
- Optional Arduino PAJ7620U2 gesture navigation
- No webcam, no live camera, no voice command, no audio command

## Dataset

Training:

- Kvasir-SEG

Testing:

- ETIS-Larib
- CVC-ClinicDB

Demo images are included only for demonstration. Masks and ground-truth annotations are not included.

If you use these datasets, cite the original dataset papers/resources according to their licenses and terms.

## Repository Contents

This public repository does not include trained model weights, EXE builds, full datasets, masks, or ground-truth annotations. The app is intended to be run from Python with a separately provided model file.

Only single-image loading is documented for the public demo workflow. Folder/dataset loading assets are not included.

## Installation

Windows is recommended. Python 3.10 is recommended.

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Model Setup

The trained model weights are not included in this repository.

Download/request the trained model separately and place it here:

```text
models\swin_v2_best_for_webapp.h5
```

The repository will not run inference until the model file is placed at that exact path.

Important: this `.h5` file is a PyTorch HDF5 state dictionary, not a Keras/TensorFlow model. Do not rename the file.

See:

```text
models\README_MODEL.md
```

## Run

From the repository root:

```powershell
python -m app.main
```

## Keyboard Controls

```text
Right arrow = next view
Left arrow  = previous view
Up arrow    = Grad-CAM
Down arrow  = Prediction Mask
Space       = All Results
O           = Overlay
U           = EDL Uncertainty
B           = Boundary Uncertainty
```

View order:

1. Original
2. Prediction Mask
3. Overlay
4. Grad-CAM
5. EDL Uncertainty
6. Boundary Uncertainty
7. All Results

## Arduino Gesture Control

Arduino is optional. The Python app works without Arduino.

Arduino IDE is only needed to upload the `.ino` file. Arduino IDE does not need to stay open while using the Python app.

Arduino code:

```text
arduino\GesturePolypSeg_Arduino.ino
```

Hardware used:

- Arduino Uno R3
- PAJ7620U2 gesture sensor
- 16x2 I2C LCD
- Buzzer
- LED

Required Arduino libraries:

- DFRobot_PAJ7620U2
- hd44780
- LiquidCrystal I2C if required by installed LCD setup
- Wire

Baud rate:

```text
115200
```

Important:

- Close Arduino IDE Serial Monitor before running the Python app.
- Close the Python app before uploading Arduino code.
- Only one program can use the COM port at a time.

COM port configuration:

```text
app\config.yaml
```

Example:

```yaml
arduino_serial_enabled: true
arduino_serial_port: "COM4"
serial_baudrate: 115200
```

## Supported Serial Commands

Detected Arduino serial outputs:

```text
RIGHT
LEFT
UP
DOWN
FORWARD
BACKWARD
CLOCKWISE
ANTI CLOCKWISE
WAVE
```

Python app also accepts normalized commands:

```text
GESTURE_RIGHT
GESTURE_LEFT
GESTURE_UP
GESTURE_DOWN
GESTURE_FORWARD
GESTURE_BACKWARD
GESTURE_CLOCKWISE
GESTURE_ANTICLOCKWISE
GESTURE_WAVE
```

Short labels also accepted:

```text
RIGHT, LEFT, UP, DOWN, FORWARD, BACKWARD, CLOCKWISE, ANTICLOCKWISE, ANTI CLOCKWISE, WAVE
```

Gesture mapping:

```text
RIGHT / GESTURE_RIGHT                 = next result view
LEFT / GESTURE_LEFT                   = previous result view
UP / GESTURE_UP                       = Grad-CAM
DOWN / GESTURE_DOWN                   = Prediction Mask
FORWARD / GESTURE_FORWARD             = Run Detection
BACKWARD / GESTURE_BACKWARD           = Original view
CLOCKWISE / GESTURE_CLOCKWISE         = zoom in if available, otherwise ignored safely
ANTICLOCKWISE / GESTURE_ANTICLOCKWISE = zoom out if available, otherwise ignored safely
ANTI CLOCKWISE                        = zoom out if available, otherwise ignored safely
WAVE / GESTURE_WAVE                   = All Results
```

## Hardware Wiring Summary

- PAJ7620U2 connects to Arduino Uno over I2C through a 5V-to-3.3V logic level converter if the sensor I/O is 3.3V-only.
- 16x2 LCD is connected over I2C.
- Buzzer is connected to an Arduino digital pin.
- LED is connected through a 220 ohm resistor.

Keep Arduino IDE Serial Monitor closed while the Python app is running.

## Repository Structure

```text
GesturePolypSeg_GitHub/
  app/
  arduino/
  docs/
    screenshots/
    hardware/
  models/
    README_MODEL.md
  sample_images/
    demo_images/
  requirements.txt
  README.md
  .gitignore
```

## Troubleshooting

App does not open:

- Confirm Python 3.10 is installed.
- Reinstall dependencies with `pip install -r requirements.txt`.
- Run from terminal to see the error message.

Model missing:

- Confirm `models\swin_v2_best_for_webapp.h5` exists.
- Do not rename the model file.

Dependencies fail:

- Upgrade pip with `python -m pip install --upgrade pip`.
- Install PyTorch appropriate for your system if the default install fails.

Arduino gestures not detected:

- Close Arduino IDE Serial Monitor.
- Confirm the Arduino sketch is uploaded.
- Confirm the Arduino sends commands at `115200` baud.

Wrong COM port:

- Open `app\config.yaml`.
- Change `arduino_serial_port: "COM4"` to the correct port.
- Restart the Python app.

Baud mismatch:

- Arduino code uses `Serial.begin(115200)`.
- `app\config.yaml` should use `serial_baudrate: 115200`.

CPU inference slow:

- This is expected on CPU.
- GPU inference is faster if PyTorch is installed with compatible CUDA support.

## Citation

```bibtex
@article{gesturepolypseg2026,
  title={GesturePolypSeg: A Hand-Gesture-Controlled Interface for Uncertainty-Aware Polyp Segmentation},
  author={M.M. Golam Hafiz},
  year={2026}
}
```

## License

Choose a license before public release. Suggested: MIT for code if allowed by your institution/dataset/model constraints.
