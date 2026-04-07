# MobileNet SSD Model - Setup Guide

## Problem
The parking system tries to compare YOLO with MobileNet SSD, but MobileNet requires specific model files that may not be present.

Error: **"MobileNet net is None"**

## Why This Happens
MobileNet SSD requires two files:
1. **MobileNetSSD_deploy.prototxt** - Model architecture definition (~28 KB)
2. **MobileNetSSD_deploy.caffemodel** - Pre-trained weights (~26 MB)

If either file is missing or corrupted, the model fails to load.

## Solution

### Option 1: Automatic Download (Recommended)
```bash
python download_mobilenet.py
```

This script will:
- Check if files exist
- Validate file sizes
- Download from reliable sources
- Provide error messages if download fails

### Option 2: Manual Download

**From GitHub:**
1. Visit: https://github.com/chuanqi305/MobileNet-SSD
2. Download:
   - `deploy.prototxt` → rename to `MobileNetSSD_deploy.prototxt`
   - `mobilenet_iter_73000.caffemodel` → rename to `MobileNetSSD_deploy.caffemodel`

**From OpenCV Model Zoo:**
1. Visit: https://github.com/opencv/opencv_extra/tree/master/testdata/dnn
2. Download the MobileNetSSD files

**From Alternative Sources:**
- Search "MobileNetSSD_deploy.caffemodel" on Mediafire, Dropbox, or Google Drive

### Option 3: Manual File Verification
If you already have the files, verify they're correct:

```python
import os
import cv2

# Check file existence
print("Prototxt exists:", os.path.exists("MobileNetSSD_deploy.prototxt"))
print("Caffemodel exists:", os.path.exists("MobileNetSSD_deploy.caffemodel"))

# Check file sizes (prototxt ~28KB, caffemodel ~26MB)
print("Prototxt size:", os.path.getsize("MobileNetSSD_deploy.prototxt"), "bytes")
print("Caffemodel size:", os.path.getsize("MobileNetSSD_deploy.caffemodel"), "bytes")

# Try loading
net = cv2.dnn.readNetFromCaffe("MobileNetSSD_deploy.prototxt", "MobileNetSSD_deploy.caffemodel")
print("Model loaded:", net is not None and not net.empty())
```

## After Downloading

1. **Place files in workspace directory:**
   ```
   d:\Downloads\trychesthunnam\
   ├── parking_system.py
   ├── MobileNetSSD_deploy.prototxt   ← Place here
   ├── MobileNetSSD_deploy.caffemodel ← Place here
   └── parking.mp4
   ```

2. **Run the parking system:**
   ```bash
   python parking_system.py
   ```

3. **Expected output:**
   ```
   ✓ MobileNet SSD model loaded successfully
   ...
   YOLO - Average Detections per Frame: 2.4
   MobileNet - Average Detections per Frame: X.X
   ...
   ✓ MobileNet SSD model was loaded and tested
   ```

## File Requirements

| File | Size | Purpose |
|------|------|---------|
| MobileNetSSD_deploy.prototxt | ~28 KB | Model architecture |
| MobileNetSSD_deploy.caffemodel | ~26 MB | Pre-trained weights |

## Troubleshooting

### Error: "Prototxt appears to be an HTML error page"
- File was corrupted or downloaded incorrectly
- Download again from official source

### Error: "Model file is too small"
- File is corrupted or incomplete
- Re-download the caffemodel

### Error: "cv2.dnn.readNetFromCaffe returned None"
- OpenCV DNN module not installed
- Try: `pip install opencv-python`

### MobileNet still not detecting vehicles
- Model is loaded but not working on your video
- This is normal - MobileNet SSD is older and works best on specific datasets
- YOLO is better for modern videos

## Model Comparison

| Aspect | YOLO | MobileNet SSD |
|--------|------|---------------|
| Speed | Slower (~250 ms) | Very fast (~0.002 ms) |
| Accuracy | Better | Older, less accurate |
| Training Data | Large modern dataset | PASCAL VOC (2012) |
| Vehicle Types | Cars, vans, trucks, bikes | Limited |
| Best For | Production systems | Embedded devices |

## References

- MobileNet SSD GitHub: https://github.com/chuanqi305/MobileNet-SSD
- OpenCV DNN: https://docs.opencv.org/master/d6/d0f/group__dnn.html
- PASCAL VOC Classes: http://host.robots.ox.ac.uk/pascal/VOC/

---
**Note:** MobileNet was trained on PASCAL VOC dataset (2012), which is why it may not detect cars in modern videos well. YOLO is recommended for better accuracy.
