# Drone Detection & Delivery System

Autonomous object detection and coordinate transmission system using Pixhawk/ArduPilot with DroneKit.

## Requirements

- Raspberry Pi 5
- Pixhawk flight controller with ArduPilot
- 720p camera (USB)
- Python 3.10+

## Installation

```bash
cd /home/prasun/tse/drone_delivery
pip install -r requirements.txt
```

## Usage

### 1. Scanner Drone (Run on Pi 5 attached to scanning drone)
```bash
python src/main.py scanner --connection /dev/serial0 --model models/your_model.onnx
```

### 2. Ground Station (Run on laptop/PC)
```bash
python src/main.py ground_station --port 5000
```

### 3. SITL Testing (No hardware needed)
```bash
python src/main.py sitl --test-pattern
```

## Configuration

Edit `config/config.yaml` for mission parameters:
- Survey area corners (4 GPS coordinates)
- Flight altitude
- Camera parameters
- Detection confidence threshold

## Project Structure

```
drone_delivery/
├── config/config.yaml     # Mission configuration
├── models/                # Your trained ONNX model
├── src/
│   ├── main.py            # Entry point
│   ├── drone_controller.py # Pixhawk/MAVLink interface
│   ├── flight_patterns.py  # Lawnmower pattern generator
│   ├── object_detector.py  # Camera + ONNX inference
│   ├── distance_calculator.py # Pythagorean coordinate calc
│   └── ground_station.py   # GCS communication server
└── tests/                  # SITL tests
```
