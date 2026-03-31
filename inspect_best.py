from ultralytics import YOLO

try:
    model = YOLO('best .pt')
    print('Loaded best.pt successfully')
    try:
        print('Class names:', model.model.names)
    except Exception as e:
        print('Could not read class names:', e)
    try:
        yaml = getattr(model.model, 'yaml', None)
        if isinstance(yaml, dict):
            print('YAML keys:', list(yaml.keys()))
        else:
            print('YAML:', yaml)
    except Exception as e:
        print('Could not dump yaml:', e)

    # Print length of model parameters
    try:
        params = sum(p.numel() for p in model.model.parameters())
        print('Total parameters:', params)
    except Exception as e:
        print('Error getting params:', e)

except Exception as e:
    print('Error loading best.pt:', e)
