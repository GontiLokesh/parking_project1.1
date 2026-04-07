"""
MobileNet SSD CaffeModel downloader with multiple mirror sources.
Tries several download sources until one succeeds.
"""

import urllib.request
import os
import sys

CAFFEMODEL_FILE = "MobileNetSSD_deploy.caffemodel"

# Multiple download sources (in order of preference)
SOURCES = [
    {
        "name": "jsDelivr CDN",
        "url": "https://cdn.jsdelivr.net/gh/chuanqi305/MobileNet-SSD@master/mobilenet_iter_73000.caffemodel"
    },
    {
        "name": "GitHub Raw (slower)",
        "url": "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/mobilenet_iter_73000.caffemodel"
    },
    {
        "name": "Alternative CDN (Unpkg)",
        "url": "https://unpkg.com/browse/mobilenet-ssd@1.0.0/"
    },
]

print("=" * 70)
print("MobileNet SSD CaffeModel Downloader (Multi-Source)")
print("=" * 70)

# Delete old file if exists
if os.path.exists(CAFFEMODEL_FILE):
    print(f"Removing old file: {CAFFEMODEL_FILE}")
    try:
        os.remove(CAFFEMODEL_FILE)
    except Exception as e:
        print(f"Warning: Could not delete old file: {e}")

# Try each source
for i, source in enumerate(SOURCES, 1):
    print(f"\n[Attempt {i}/{len(SOURCES)}] Trying: {source['name']}")
    print(f"URL: {source['url']}")
    
    try:
        # Add timeout and custom headers
        req = urllib.request.Request(
            source['url'],
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        
        print("Downloading... (this may take 1-2 minutes)")
        urllib.request.urlopen(req, timeout=60)
        urllib.request.urlretrieve(source['url'], CAFFEMODEL_FILE)
        
        file_size = os.path.getsize(CAFFEMODEL_FILE)
        file_size_mb = file_size / 1024 / 1024
        
        print(f"\n✓ Download successful!")
        print(f"  File: {CAFFEMODEL_FILE}")
        print(f"  Size: {file_size_mb:.2f} MB ({file_size:,} bytes)")
        
        # Verify size
        if file_size >= 20000000:  # At least 20 MB
            print(f"  ✓ File size is correct (expected ~26 MB)")
            print("\n" + "=" * 70)
            print("SUCCESS! Now run: python parking_system.py")
            print("=" * 70)
            sys.exit(0)
        else:
            print(f"  ⚠️  File size seems too small (expected ~26 MB)")
            print(f"      Trying next source...")
            os.remove(CAFFEMODEL_FILE)
            continue
            
    except urllib.error.HTTPError as e:
        print(f"❌ HTTP Error {e.code}: {e.reason}")
        continue
    except urllib.error.URLError as e:
        print(f"❌ Connection error: {e.reason}")
        continue
    except Exception as e:
        print(f"❌ Error: {type(e).__name__}: {e}")
        continue

# If all sources fail
print("\n" + "=" * 70)
print("❌ All download sources failed")
print("=" * 70)
print("\nManual Download Options:")
print("\n1. GitHub (Direct browser download):")
print("   https://github.com/chuanqi305/MobileNet-SSD")
print("   Download: mobilenet_iter_73000.caffemodel")
print("   Place as: MobileNetSSD_deploy.caffemodel")
print("\n2. Kaggle Dataset:")
print("   Search for 'MobileNet-SSD' or 'mobilenet_iter_73000.caffemodel'")
print("   Download and place in workspace")
print("\n3. Google Drive:")
print("   Search: 'mobilenet_iter_73000.caffemodel'")
print("   Download and rename to: MobileNetSSD_deploy.caffemodel")
print("\n4. Alternative:")
print("   Since MobileNet is not working well anyway, you can skip it")
print("   YOLO model is working perfectly and showing good results")
print("=" * 70)
