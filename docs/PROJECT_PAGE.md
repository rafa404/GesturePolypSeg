# GesturePolypSeg Project Overview

GesturePolypSeg is an academic HCI research demo that combines uncertainty-aware polyp segmentation with hands-free interface control.

## What It Demonstrates

- Image-upload-based colonoscopy polyp segmentation
- SwinV2-based binary segmentation output
- Prediction mask and overlay visualization
- Grad-CAM / attention-style visualization
- EDL uncertainty and boundary uncertainty views
- Keyboard navigation for testing
- Optional Arduino Uno + PAJ7620U2 gesture navigation

## What It Does Not Do

- It does not use a webcam or live camera feed.
- It does not use voice or audio commands.
- It is not intended for clinical diagnosis.

## Public Release Checklist

- Add model download/request link in `models/README_MODEL.md`.
- Add final hardware photo at `docs/hardware/hardware_setup.jpg`.
- Choose and add a license if public release is allowed.
- Replace citation placeholder with final project/paper citation.
