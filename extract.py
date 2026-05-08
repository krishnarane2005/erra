import json
with open('notebooks/train_yolo.ipynb', 'r', encoding='utf-8') as f:
    nb = json.load(f)

with open('notebooks_source.txt', 'w', encoding='utf-8') as f:
    for i, cell in enumerate(nb['cells']):
        f.write(f"--- CELL {i} ({cell['cell_type']}) ---\n")
        f.write("".join(cell.get('source', [])))
        f.write("\n\n")
