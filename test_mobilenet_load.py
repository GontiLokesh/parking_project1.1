"""
Test MobileNet SSD model loading directly.
"""

import cv2
import os

PROTOTXT_FILE = "MobileNetSSD_deploy.prototxt"
CAFFEMODEL_FILE = "MobileNetSSD_deploy.caffemodel"

print("=" * 70)
print("MobileNet SSD Model Loading Test")
print("=" * 70)

# Step 1: Check files exist
print("\n[1] File Existence Check")
prototxt_exists = os.path.exists(PROTOTXT_FILE)
caffemodel_exists = os.path.exists(CAFFEMODEL_FILE)

print(f"    {PROTOTXT_FILE}: {prototxt_exists}")
if prototxt_exists:
    print(f"      Size: {os.path.getsize(PROTOTXT_FILE)} bytes")

print(f"    {CAFFEMODEL_FILE}: {caffemodel_exists}")
if caffemodel_exists:
    print(f"      Size: {os.path.getsize(CAFFEMODEL_FILE)} bytes")

if not (prototxt_exists and caffemodel_exists):
    print("\n❌ Files are missing!")
    exit(1)

# Step 2: Validate prototxt content
print("\n[2] Prototxt Content Validation")
try:
    with open(PROTOTXT_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read(200)
        print(f"    First 200 chars: {content[:100]}...")
        if 'MobileNet' in content or 'name:' in content:
            print("    ✓ Prototxt looks valid")
        else:
            print("    ⚠️  Prototxt content looks suspicious")
except Exception as e:
    print(f"    ❌ Error reading prototxt: {e}")

# Step 3: Try loading model
print("\n[3] Model Loading Test")
try:
    print(f"    Calling cv2.dnn.readNetFromCaffe('{PROTOTXT_FILE}', '{CAFFEMODEL_FILE}')")
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_FILE, CAFFEMODEL_FILE)
    
    print(f"    Returned: {type(net).__name__}")
    
    if net is None:
        print("    ❌ readNetFromCaffe returned None")
    elif hasattr(net, 'empty'):
        if net.empty():
            print("    ❌ Network is empty")
        else:
            print("    ✓ Network loaded successfully!")
            print(f"      Layers: {len(net.getLayerNames())}")
    else:
        print("    ✓ Network object created")
        
except cv2.error as e:
    print(f"    ❌ OpenCV Error: {e}")
except Exception as e:
    print(f"    ❌ Error: {type(e).__name__}: {e}")

print("\n" + "=" * 70)
