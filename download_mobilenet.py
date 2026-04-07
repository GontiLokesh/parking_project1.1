"""
Helper script to download MobileNet SSD model files from OpenCV GitHub.
Run this before parking_system.py to ensure model files are available.
"""

import os
import urllib.request
import ssl
import shutil

# Disable SSL verification for downloads (use with caution)
ssl._create_default_https_context = ssl._create_unverified_context

PROTOTXT_URL = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"
CAFFEMODEL_URL_ALT = "https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/mobilenet_iter_73000.caffemodel"

PROTOTXT_FILE = "MobileNetSSD_deploy.prototxt"
CAFFEMODEL_FILE = "MobileNetSSD_deploy.caffemodel"

print("=" * 70)
print("MobileNet SSD Model Downloader")
print("=" * 70)

# Download prototxt
if not os.path.exists(PROTOTXT_FILE):
    print(f"\n📥 Downloading {PROTOTXT_FILE}...")
    try:
        urllib.request.urlretrieve(PROTOTXT_URL, PROTOTXT_FILE)
        size = os.path.getsize(PROTOTXT_FILE)
        print(f"✓ Downloaded {PROTOTXT_FILE} ({size} bytes)")
    except Exception as e:
        print(f"❌ Failed to download prototxt: {e}")
else:
    size = os.path.getsize(PROTOTXT_FILE)
    print(f"\n✓ {PROTOTXT_FILE} already exists ({size} bytes)")

# Download caffemodel
if not os.path.exists(CAFFEMODEL_FILE):
    print(f"\n📥 Downloading {CAFFEMODEL_FILE}...")
    print("   (This is ~26MB, may take a moment...)")
    try:
        urllib.request.urlretrieve(CAFFEMODEL_URL_ALT, CAFFEMODEL_FILE)
        size = os.path.getsize(CAFFEMODEL_FILE)
        print(f"✓ Downloaded {CAFFEMODEL_FILE} ({size} bytes)")
        
        if size < 20000000:  # Less than 20MB
            print("⚠️  Warning: Downloaded file seems too small (expected ~26MB)")
    except Exception as e:
        print(f"❌ Failed to download caffemodel: {e}")
        print("\n   Alternative sources:")
        print("   1. GitHub: https://github.com/chuanqi305/MobileNet-SSD")
        print("   2. OpenCV Model Zoo: https://github.com/opencv/opencv_extra")
        print("   3. Mediafire/Dropbox links (search 'MobileNetSSD_deploy.caffemodel')")
else:
    size = os.path.getsize(CAFFEMODEL_FILE)
    print(f"\n✓ {CAFFEMODEL_FILE} already exists ({size} bytes)")

print("\n" + "=" * 70)
print("Done! Now you can run: python parking_system.py")
print("=" * 70)
