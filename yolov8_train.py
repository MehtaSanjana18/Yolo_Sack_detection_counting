# yolov8_train_bag_count.py
import os
from ultralytics import YOLO

# ----------------------------
# 1️⃣ Project and dataset paths
# ----------------------------
PROJECT_DIR = 'Bag_count_Project'
DATASET_DIR = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Dataset"
DATA_YAML = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Dataset\data.yaml"

# Create data.yaml automatically if missing
if not os.path.exists(DATA_YAML):
    yaml_content = f"""
path: {DATASET_DIR}
train: train/images
val: valid/images
test: test/images

nc: 1
names: ['sack']
"""
    with open(DATA_YAML, 'w') as f:
        f.write(yaml_content)
    print(f"[INFO] Created {DATA_YAML}")

# ----------------------------
# 2️⃣ Verify dataset integrity
# ----------------------------
def verify_dataset():
    splits = ['train', 'valid', 'test']
    for split in splits:
        img_dir = os.path.join(DATASET_DIR, split, 'images')
        lbl_dir = os.path.join(DATASET_DIR, split, 'labels')
        if not os.path.exists(img_dir) or not os.path.exists(lbl_dir):
            raise FileNotFoundError(f"Missing images or labels folder in {split}")
        img_files = sorted([f for f in os.listdir(img_dir) if f.endswith(('.jpg','.png'))])
        lbl_files = sorted([f for f in os.listdir(lbl_dir) if f.endswith('.txt')])
        if len(img_files) != len(lbl_files):
            raise ValueError(f"Number of images and labels mismatch in {split}")
        print(f"[INFO] {split}: {len(img_files)} images verified.")

verify_dataset()

# ----------------------------
# 3️⃣ Output directories
# ----------------------------
MODEL_DIR = os.path.join(PROJECT_DIR, 'saved_models')
PRED_DIR = os.path.join(PROJECT_DIR, 'predictions')
PLOTS_DIR = os.path.join(PROJECT_DIR, 'plots')

for folder in [MODEL_DIR, PRED_DIR, PLOTS_DIR]:
    os.makedirs(folder, exist_ok=True)

# ----------------------------
# 4️⃣ Load YOLOv8 model
# ----------------------------
model = YOLO('yolov8n.pt')  # nano model (fast for small datasets)

# ----------------------------
# 5️⃣ Train YOLOv8
# ----------------------------
model.train(
    data=DATA_YAML,
    epochs=50,
    batch=16,
    imgsz=512,
    augment=True,
    project=PLOTS_DIR,    # save metrics plots here
    name='jute_sack_model',
    exist_ok=True,
    plots=True            # generate loss/mAP plots
)

# ----------------------------
# 6️⃣ Evaluate on test set
# ----------------------------
print("\n[INFO] Evaluating model on test set...")
metrics = model.val(data=DATA_YAML, split='test')
print(metrics)

# ----------------------------
# 7️⃣ Run predictions on test images
# ----------------------------
print("\n[INFO] Running predictions on test images...")
results = model.predict(
    source=os.path.join(DATASET_DIR, 'test/images'),
    save=True,           # save annotated images
    save_txt=True,       # save YOLO-format predictions
    project=PRED_DIR,    # folder to save predictions
    conf=0.25
)

# ----------------------------
# 8️⃣ Save trained model
# ----------------------------
model_path = os.path.join(MODEL_DIR, 'jute_sack_model.pt')
os.makedirs(os.path.dirname(model_path), exist_ok=True)  # ensure folder exists
model.save(model_path)
print(f"[INFO] Trained model saved at {model_path}")