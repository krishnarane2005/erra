"""Patch failure cells (EDA/Validation) to skip if dataset not yet downloaded."""
import json
import os

with open('d:/false/eera_ml_project/notebooks/train_yolo.ipynb', encoding='utf-8') as f:
    nb = json.load(f)

cells = nb['cells']

# ═══════════════════════════════════════════════════════════════════════════
# 1. UPDATE VALIDATION CELL (Cell 9)
# ═══════════════════════════════════════════════════════════════════════════
for i, cell in enumerate(cells):
    if cell['cell_type'] == 'code' and any('Validate data.yaml' in s for s in cell['source']):
        cells[i]['source'] = [
            "# ── Validate data.yaml ────────────────────────────────────────────────────\n",
            "\n",
            "if os.path.exists(DATA_YAML):\n",
            "    with open(DATA_YAML) as f:\n",
            "        data_config = yaml.safe_load(f)\n",
            "\n",
            "    NUM_CLASSES = data_config.get(\"nc\", 80)\n",
            "    CLASS_NAMES = data_config.get(\"names\", [])\n",
            "    TRAIN_PATH  = data_config.get(\"train\", \"\")\n",
            "    VAL_PATH    = data_config.get(\"val\", \"\")\n",
            "    TEST_PATH   = data_config.get(\"test\", \"\")\n",
            "\n",
            "    print(f\"Classes ({NUM_CLASSES}): {CLASS_NAMES}\")\n",
            "    print(f\"Train path : {TRAIN_PATH}\")\n",
            "    print(f\"Val path   : {VAL_PATH}\")\n",
            "    print(f\"Test path  : {TEST_PATH}\")\n",
            "else:\n",
            "    print(f\"⚠ File not found: {DATA_YAML}\")\n",
            "    print(\"  → Assuming built-in dataset (will be auto-downloaded during training).\")\n",
            "    print(\"  → Skipping validation and EDA steps until download completes.\")\n",
            "    NUM_CLASSES = 80\n",
            "    CLASS_NAMES = [f\"class_{i}\" for i in range(80)]"
        ]
        print(f"✓ Patched Validation cell (cell {i})")
        break

# ═══════════════════════════════════════════════════════════════════════════
# 2. UPDATE PRE-TRAINING EDA CELLS
# ═══════════════════════════════════════════════════════════════════════════
# Skip cells that rely on the data existing
eda_skipped = 0
for i, cell in enumerate(cells):
    if cell['cell_type'] == 'code':
        # Skip "EDA: Dataset Stats"
        if any('EDA: Dataset Stats' in s for s in cell['source']):
            cell['source'].insert(0, "if not os.path.exists(DATA_YAML):\n    print(\"Skipping EDA (dataset not downloaded yet)\")\nelse:\n")
            # Indent existing lines 
            new_lines = []
            for line in cell['source']:
                if line.startswith("if") or line.startswith("else"): 
                    new_lines.append(line)
                else:
                    new_lines.append("    " + line)
            cell['source'] = new_lines
            eda_skipped += 1
            
        # Skip "Visualise Class Distribution"
        elif any('Visualize Class Distribution' in s for s in cell['source']):
             cell['source'] = ["if os.path.exists(DATA_YAML):\n" + "".join(["    " + l for l in cell['source']])]
             eda_skipped += 1
             
        # Skip "Show Annotated Samples"
        elif any('Show Annotated Samples' in s for s in cell['source']):
             cell['source'] = ["if os.path.exists(DATA_YAML):\n" + "".join(["    " + l for l in cell['source']])]
             eda_skipped += 1

print(f"✓ Patched {eda_skipped} EDA cells to skip execution if missing data")

with open('d:/false/eera_ml_project/notebooks/train_yolo.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)
