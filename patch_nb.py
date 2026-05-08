import json
import os

nb_path = 'notebooks/train_yolo.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        # Cell 13: yolov8s.pt -> MODEL_VARIANT
        if 'yolov8s.pt' in source:
            source = source.replace('YOLO("yolov8s.pt")', 'YOLO(MODEL_VARIANT)')
            source = source.replace('Loaded yolov8s.pt', 'Loaded {MODEL_VARIANT}')
        # Cell 19, 22, 23, 24: yolo11n.pt -> MODEL_VARIANT
        if 'yolo11n.pt' in source:
            source = source.replace('YOLO("yolo11n.pt")', 'YOLO(MODEL_VARIANT)')
            source = source.replace('yolo11n.pt', '{MODEL_VARIANT}')
            source = source.replace('yolo11n', '{MODEL_VARIANT}')
        
        # Replace the list back
        if source:
            # We split by newline and add back '\n' except for the last line
            lines = [line + '\n' for line in source.split('\n')]
            if lines:
                lines[-1] = lines[-1].rstrip('\n')
                if not lines[-1]:
                    lines = lines[:-1]
            cell['source'] = lines

    elif cell['cell_type'] == 'markdown':
        source = "".join(cell.get('source', []))
        if 'YOLO11-Nano' in source:
            source = source.replace('YOLO11-Nano', 'YOLO11-Medium')
        if 'yolo11n' in source:
            source = source.replace('yolo11n', 'yolo11m')
            
        if source:
            lines = [line + '\n' for line in source.split('\n')]
            if lines:
                lines[-1] = lines[-1].rstrip('\n')
                if not lines[-1]:
                    lines = lines[:-1]
            cell['source'] = lines

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook patched.")
