import os, site
found = False
for p in site.getsitepackages():
    for root, dirs, files in os.walk(p):
        for f in files:
            if 'MobileNetSSD' in f and f.endswith('.prototxt'):
                print(os.path.join(root, f))
                found = True
if not found:
    print('none found')
