import json

nb_path = 'notebooks/train_yolo.ipynb'
with open(nb_path, 'r', encoding='utf-8') as f:
    nb = json.load(f)

for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        source = "".join(cell.get('source', []))
        if 'EXPORT_FORMATS = ["tflite", "onnx"]' in source:
            source = source.replace('EXPORT_FORMATS = ["tflite", "onnx"]', 'EXPORT_FORMATS = ["onnx"]')
            
            lines = [line + '\n' for line in source.split('\n')]
            if lines:
                lines[-1] = lines[-1].rstrip('\n')
                if not lines[-1]:
                    lines = lines[:-1]
            cell['source'] = lines

with open(nb_path, 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print("Notebook TFLite export disabled.")
