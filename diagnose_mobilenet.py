"""
Diagnose and fix MobileNet SSD model file issues.
Checks file validity and provides download options.
"""

import os
import cv2

PROTOTXT_FILE = "MobileNetSSD_deploy.prototxt"
CAFFEMODEL_FILE = "MobileNetSSD_deploy.caffemodel"

print("=" * 70)
print("MobileNet SSD Model Diagnostic")
print("=" * 70)

# Check prototxt
print(f"\n[1] Prototxt File Check")
if os.path.exists(PROTOTXT_FILE):
    size = os.path.getsize(PROTOTXT_FILE)
    print(f"    ✓ File exists: {PROTOTXT_FILE}")
    print(f"    Size: {size} bytes")
    if 20000 <= size <= 50000:
        print(f"    ✓ Size is reasonable (expected ~28-35 KB)")
    else:
        print(f"    ⚠️  Size is suspicious (expected ~28-35 KB)")
    
    # Validate content
    with open(PROTOTXT_FILE, 'r', encoding='utf-8', errors='ignore') as f:
        header = f.read(100)
        if 'name:' in header and 'MobileNet' in header:
            print(f"    ✓ File content looks valid")
        else:
            print(f"    ❌ File content looks invalid")
else:
    print(f"    ❌ File missing: {PROTOTXT_FILE}")

# Check caffemodel
print(f"\n[2] CaffeModel File Check")
if os.path.exists(CAFFEMODEL_FILE):
    size = os.path.getsize(CAFFEMODEL_FILE)
    print(f"    ✓ File exists: {CAFFEMODEL_FILE}")
    print(f"    Size: {size} bytes ({size/1024/1024:.2f} MB)")
    if size >= 20000000:  # 20 MB minimum
        print(f"    ✓ Size is reasonable (expected ~26 MB)")
    else:
        print(f"    ❌ CRITICAL: File is too small!")
        print(f"       Expected: ~26 MB (26,000,000 bytes)")
        print(f"       Actual: {size} bytes")
        print(f"       This file is corrupted/incomplete and must be re-downloaded")
else:
    print(f"    ❌ File missing: {CAFFEMODEL_FILE}")

# Try loading the model
print(f"\n[3] Model Loading Test")
try:
    print(f"    Attempting to load model...")
    net = cv2.dnn.readNetFromCaffe(PROTOTXT_FILE, CAFFEMODEL_FILE)
    
    if net is None:
        print(f"    ❌ readNetFromCaffe returned None")
    elif net.empty():
        print(f"    ❌ Network is empty")
    else:
        print(f"    ✓ Model loaded successfully!")
        print(f"    Network layers: {net.getLayerNames()[:3]}... ({len(net.getLayerNames())} total)")
except Exception as e:
    print(f"    ❌ Error loading model: {type(e).__name__}: {e}")

print("\n" + "=" * 70)
print("SOLUTION:")
print("=" * 70)
print("\nThe caffemodel file is corrupted/incomplete. You need to:")
print("\n1. Delete the bad file:")
print(f"   del {CAFFEMODEL_FILE}")
print("\n2. Download the correct file (26 MB) from ONE of these sources:")
print("\n   Option A - GitHub (Direct download):")
print("   https://github.com/chuanqi305/MobileNet-SSD/releases")
print("   Download: mobilenet_iter_73000.caffemodel")
print("   Rename to: MobileNetSSD_deploy.caffemodel")
print("\n   Option B - Direct CDN link:")
print("   Run: python -c \"import urllib.request; urllib.request.urlretrieve('https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/mobilenet_iter_73000.caffemodel', 'MobileNetSSD_deploy.caffemodel')\"")
print("\n   Option C - Google Drive (if available):")
print("   Search: 'mobilenet_iter_73000.caffemodel' on Google Drive")
print("   Or check Kaggle dataset: 'MobileNet-SSD'")
print("\n3. After downloading, verify with: python diagnose_mobilenet.py")
print("=" * 70)
