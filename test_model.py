# yolov8_test_bag_count.py
import os
from ultralytics import YOLO

# ----------------------------
# 1️⃣ Paths
# ----------------------------
PROJECT_DIR = 'Bag_count_Project'
MODEL_PATH = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Bag_count_Project\saved_models\jute_sack_model.pt"
TEST_IMAGES = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Dataset\test\images"
DATA_YAML = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Dataset\data.yaml"
PRED_DIR = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Bag_count_Project\predictions"

# Create predictions folder if it doesn't exist
os.makedirs(PRED_DIR, exist_ok=True)

# ----------------------------
# 2️⃣ Load trained model
# ----------------------------
model = YOLO(MODEL_PATH)
print(f"[INFO] Loaded model from {MODEL_PATH}")

# ----------------------------
# 3️⃣ Run predictions on test images
# ----------------------------
results = model.predict(
    source=TEST_IMAGES,
    save=True,           # save annotated images
    save_txt=True,       # save YOLO-format predictions
    project=PRED_DIR,    # folder to save predictions
    conf=0.25            # confidence threshold
)

print(f"[INFO] Predictions saved in {PRED_DIR}")

# ----------------------------
# 4️⃣ Evaluate model performance
# ----------------------------
metrics = model.val(
    data=DATA_YAML,
    split='test'         # use test set
)

print("[INFO] Test metrics:")
print(metrics)