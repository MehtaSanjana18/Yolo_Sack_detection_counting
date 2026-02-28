from ultralytics import YOLO
import cv2
from collections import deque
import math

VIDEO_PATH = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\videos\Problem Statement Scenario3.mp4"
MODEL_PATH = r"C:\Users\mehta\OneDrive\Desktop\Bag_count_Project\Bag_count_Project\saved_models\jute_sack_model.pt"

model = YOLO(MODEL_PATH)
cap = cv2.VideoCapture(VIDEO_PATH)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))


left_line = int(width * 0.49)
right_line = int(width * 0.51)

count = 0
movement_threshold = 10
track_history = {}
counted_ids = set()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True)

    for r in results:
        if r.boxes is None:
            continue

        for box in r.boxes:

            if box.id is None:
                continue

            obj_id = int(box.id)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = int((x1 + x2) / 2)

            if obj_id not in track_history:
                track_history[obj_id] = deque(maxlen=12)

            track_history[obj_id].append(cx)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)
            cv2.circle(frame, (cx, int((y1+y2)/2)), 4, (0,0,255), -1)

            # Need enough history
            if len(track_history[obj_id]) >= 8 and obj_id not in counted_ids:

                start_x = track_history[obj_id][0]
                end_x = track_history[obj_id][-1]

                movement = abs(end_x - start_x)

                # Only moving sacks
                if movement > movement_threshold:

                    # STRICT Right -> Left crossing
                    if start_x > right_line and end_x < left_line:
                        count += 1
                        counted_ids.add(obj_id)
                        print("COUNT:", count)

    # Draw vertical lines
    cv2.line(frame, (left_line, 0), (left_line, height), (255,0,0), 3)
    cv2.line(frame, (right_line, 0), (right_line, height), (0,0,255), 3)

    cv2.putText(frame,
                f"Count (Right -> Left): {count}",
                (30,60),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0,255,255),
                3)

    cv2.imshow("Loading Counter", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()