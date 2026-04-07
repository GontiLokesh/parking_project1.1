"""
Simple script to download the correct MobileNet SSD caffemodel file.
"""

import urllib.request
import os

CAFFEMODEL_FILE = "MobileNetSSD_deploy.caffemodel"
CAFFEMODEL_URL = "https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/mobilenet_iter_73000.caffemodel"

print("=" * 70)
print("Downloading MobileNet SSD CaffeModel")
print("=" * 70)

# Delete old file if exists
if os.path.exists(CAFFEMODEL_FILE):
    print(f"Removing old file: {CAFFEMODEL_FILE}")
    os.remove(CAFFEMODEL_FILE)

print(f"\nDownloading from: {CAFFEMODEL_URL}")
print("(This may take a minute - file is ~26 MB)\n")

try:
    urllib.request.urlretrieve(CAFFEMODEL_URL, CAFFEMODEL_FILE)
    
    file_size = os.path.getsize(CAFFEMODEL_FILE)
    file_size_mb = file_size / 1024 / 1024
    
    print(f"✓ Downloaded successfully!")
    print(f"  File: {CAFFEMODEL_FILE}")
    print(f"  Size: {file_size_mb:.2f} MB ({file_size:,} bytes)")
    
    # Verify size
    if file_size >= 20000000:  # At least 20 MB
        print(f"  ✓ File size is correct (expected ~26 MB)")
        print("\nNext step: python parking_system.py")
    else:
        print(f"  ⚠️  File size seems too small!")
        print(f"      Expected: ~26 MB")
        print(f"      Check download tried again")
        
except Exception as e:
    print(f"❌ Download failed: {type(e).__name__}")
    print(f"   Error: {e}")
    print("\nTroubleshooting:")
    print("1. Check your internet connection")
    print("2. Try alternative source: https://github.com/chuanqi305/MobileNet-SSD")
    print("3. Search for 'mobilenet_iter_73000.caffemodel' on Kaggle or Google Drive")

print("=" * 70)
