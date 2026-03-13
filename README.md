# Color Detection - ARC 2019

Python script for detecting and classifying object colors using OpenCV and shape analysis.

Detects object contours, computes shape descriptors, and classifies colors (red, green, blue, etc.) for autonomous robot navigation tasks.

**Built:** 2018-2019  
**Competition:** Arab Robotics Challenge (ARC) 2019

---

## What's in here

| File | Description |
|------|-------------|
| `detect_color.py` | Main color detection script using OpenCV |
| `pyimagesearch/shapedetector.py` | Classifies contours as triangle, rectangle, square, pentagon, or circle |
| `pyimagesearch/colorlabeler.py` | Labels a contour's color using L\*a\*b\* nearest-neighbor matching |
| `example_shapes.png` | Test image with colored shapes |

---

## Requirements

Python 3.7+ and the following packages:

```
opencv-python>=4.5.0
imutils>=0.5.4
numpy>=1.21.0
scipy>=1.7.0
```

Install all dependencies at once:

```bash
pip install -r requirements.txt
```

---

## How to run

```bash
python detect_color.py --image example_shapes.png
```

Two windows will open:
- **Thresh** — binary threshold mask used for contour detection
- **Image** — original image annotated with `<color> <shape>` labels

Press any key to step through each detected shape.

---

## How it works — L\*a\*b\* color space

Colors are classified using the **CIELAB (L\*a\*b\*)** color space rather than plain RGB.

### Why not RGB?

RGB is a device-dependent model. Equal numerical distances in RGB do **not** correspond to equal perceptual differences — two blues that look nearly identical might be far apart in Euclidean RGB space, while two visually distinct colors (e.g. yellow and orange) might appear close.

### Why L\*a\*b\*?

L\*a\*b\* is a **perceptually uniform** color space designed so that equal numerical differences match equal perceived color differences. Its three axes are:

| Channel | Meaning |
|---------|---------|
| **L\*** | Lightness — 0 (black) to 100 (white) |
| **a\*** | Green (−) ↔ Red/Magenta (+) |
| **b\*** | Blue (−) ↔ Yellow (+) |

By computing simple **Euclidean distance** between a shape's mean L\*a\*b\* value and a set of reference color swatches, we get color classification that is:
- More accurate under varying lighting
- Consistent with human color perception
- Simple to implement (no complex thresholds needed)

---

## Adding a new color class

1. Open `pyimagesearch/colorlabeler.py`
2. Find the `colors` `OrderedDict` in `__init__`:

```python
colors = OrderedDict({
    "red":   (255, 0, 0),
    "green": (0, 255, 0),
    "blue":  (0, 0, 255)
})
```

3. Add your new color as an RGB tuple:

```python
colors = OrderedDict({
    "red":    (255, 0, 0),
    "green":  (0, 255, 0),
    "blue":   (0, 0, 255),
    "yellow": (255, 255, 0),   # ← new color
    "orange": (255, 165, 0),   # ← another new color
})
```

The RGB values are immediately converted to L\*a\*b\* internally — no other changes needed. The new color name will automatically appear in detection output.

**Tip:** Use pure, saturated RGB values as reference points. The L\*a\*b\* conversion handles the perceptual mapping from there.
