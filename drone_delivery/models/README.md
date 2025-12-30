# Place your trained ONNX model here

This directory should contain your trained object detection model.

## Expected file:
- `model.onnx` - Your trained ONNX model

## Model requirements:
- Input: RGB image tensor [1, 3, 640, 640] (or your model's input size)
- Output: YOLO-style detections [1, N, 5+classes] or [1, 5+classes, N]
- Classes should match those in `config/config.yaml`

## Converting models to ONNX:

### From YOLOv8 (Ultralytics):
```python
from ultralytics import YOLO
model = YOLO('your_model.pt')
model.export(format='onnx')
```

### From PyTorch:
```python
import torch
torch.onnx.export(model, dummy_input, 'model.onnx')
```
