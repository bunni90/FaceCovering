# Face Overlay Script

A Python script that detects faces in video using face-alignment and overlays a smiley sprite over the detected face.

## Features

- **face-alignment**: Uses 68 facial landmarks for accurate face detection
- **Smooth Tracking**: Implements smooth face tracking across frames
- **Alpha Blending**: Proper alpha channel support for transparent smiley overlay
- **Configurable**: Adjustable smiley size, smoothing factor, and more
- **Fallback Smiley**: Creates a default smiley if no image is provided

## Requirements

```bash
pip install opencv-python face-alignment numpy torch
```

## Usage

### Basic Usage

```bash
python face_overlay.py --input input.mp4 --output output.mp4
```

### With Custom Smiley

```bash
python face_overlay.py --input video.mp4 --output result.mp4 --smiley smiley.png
```

### Adjust Smiley Size

```bash
# Larger smiley (more coverage)
python face_overlay.py -i video.mp4 -o result.mp4 --scale 1.5

# Smaller smiley
python face_overlay.py -i video.mp4 -o result.mp4 --scale 1.1
```

### Adjust Smoothing

```bash
# More responsive (less smooth)
python face_overlay.py -i video.mp4 -o result.mp4 --smooth 0.1

# Smoother tracking
python face_overlay.py -i video.mp4 -o result.mp4 --smooth 0.5
```

### Use GPU (if available)

```bash
python face_overlay.py --input video.mp4 --output result.mp4 --device cuda
```

## Command Line Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--input` | `-i` | (required) | Path to input video file |
| `--output` | `-o` | (required) | Path to output video file |
| `--smiley` | `-s` | `smiley.png` | Path to smiley PNG image |
| `--scale` | - | `1.3` | Smiley size multiplier relative to face |
| `--smooth` | - | `0.3` | Smoothing factor (0-1, lower = smoother) |
| `--device` | - | `cpu` | Device for face detection (cpu or cuda) |
| `--no-progress` | - | `False` | Disable progress output |

## Smiley Image Format

The smiley should be a PNG image with an alpha channel (transparency). For best results:

- Use a square image
- Ensure the face area is centered
- Use transparency for areas that should be see-through
- A 200x200 pixel image works well

### Creating a Smiley

You can create your own smiley or use any PNG with transparency. Here's an example of how to create a simple smiley in Python:

```python
import cv2
import numpy as np

# Create a simple yellow smiley
size = 200
smiley = np.zeros((size, size, 4), dtype=np.uint8)

# Yellow face
cv2.circle(smiley, (100, 100), 90, (0, 255, 255, 255), -1)

# Black outline
cv2.circle(smiley, (100, 100), 90, (0, 0, 0, 255), 3)

# Eyes
cv2.circle(smiley, (70, 80), 15, (0, 0, 0, 255), -1)
cv2.circle(smiley, (130, 80), 15, (0, 0, 0, 255), -1)

# Smile
cv2.ellipse(smiley, (100, 120), (50, 30), 0, 0, 180, (0, 0, 0, 255), 3)

cv2.imwrite('smiley.png', smiley)
```

## Programmatic Usage

You can also use the `FaceOverlayProcessor` class in your own code:

```python
from face_overlay import FaceOverlayProcessor

# Create processor with custom settings
processor = FaceOverlayProcessor(
    smiley_path='smiley.png',
    scale_multiplier=1.3,
    smooth_factor=0.3,
    device='cpu'  # or 'cuda' for GPU
)

# Process video
processor.process_video(
    input_path='input.mp4',
    output_path='output.mp4'
)
```

## How It Works

1. **Video Loading**: Opens the input video using OpenCV
2. **Face Detection**: Uses face-alignment to detect 68 facial landmarks per frame
3. **Bounding Box**: Calculates face bounding box from landmarks
4. **Smoothing**: Applies temporal smoothing for smooth smiley movement
5. **Overlay**: Resizes smiley and overlays using alpha blending
6. **Output**: Writes processed frames to output video

## Troubleshooting

### No face detected
- Ensure the video contains a clear, visible face
- Try lowering `--smooth` for more responsive tracking
- Check that the input video format is supported

### Smiley not covering face
- Increase `--scale` value (e.g., 1.5 or 2.0)
- The default scale of 1.3 should cover most faces

### Performance issues
- Reduce video resolution
- Use `--device cuda` if you have a GPU
- Use `--no-progress` to reduce console output

## License

MIT License
