 Jute Sack Loading Counter using YOLO
 
A--------->Project Overview

This project implements a computer vision system to detect and count jute sacks being loaded into a vehicle using a trained YOLO model and object tracking.

B--------->The system:

1. Detects jute sacks in video frames
2. Tracks each sack across frames
3. Counts only moving sacks
4. Increments count only when sacks move from right to left
5. Prevents double counting
6. Ignores static objects and unloading direction

C---------->Objective

To automatically count the number of jute sacks being loaded into a truck using video input.
Loading is defined as:
Sack moving from the right side of the frame to the left side and crossing a defined vertical gate.

 Approach
1️. Object Detection
A custom-trained YOLO model was used to detect jute sacks in each frame.

2️. Object Tracking
YOLO tracking (model.track(persist=True)) assigns unique IDs to each detected sack, allowing consistent tracking across frames.

3️. Movement Filtering
To ensure static sacks are not counted:
Historical center X-coordinates are stored.
Movement threshold is applied.
Only sacks with sufficient displacement are considered valid.

4️. Direction-Based Counting
Two vertical lines define a counting gate.
A sack is counted only if:
It starts to the right of the right line
It ends to the left of the left line
It crosses fully from Right → Left
This prevents:
Double counting
Static counting
Reverse direction counting can be used for unloading

D--------->System Archietecture

Video Input
     ↓
YOLO Detection
     ↓
Object Tracking (ID Assignment)
     ↓
Movement Validation
     ↓
Direction Check (Right → Left)
     ↓
Count Increment
     ↓
Display Output


E--------->Technologies Used

1. Python 3.12
2. OpenCV
3. Ultralytics YOLO
4. Deque (for tracking history)

F---------->How to Run

1. Install dependencies:
2. pip install ultralytics opencv-python
3. Update paths in the script if required.
Run:
python video_play.py
Press q to exit.

G----------->Key Features

1.  Counts only moving sacks
2.  Counts only loading direction (Right → Left)
3.  Prevents double counting
4.  Ignores static sacks
5.  Real-time visual feedback
6.  Industrial-style line-crossing logic

H------------>Assumptions

1. Camera position is fixed.
2. Loading direction is consistently Right → Left.
3. Lighting conditions are stable.
4. YOLO model is properly trained on jute sacks.

I------------->Limitations

1. Extreme occlusion may affect tracking.
2. Very slow movement may fail movement threshold.
3. Model accuracy depends on training quality.

J------------->Future Improvements

1. Add unloading counter (Left → Right)
2. Export count to CSV
3. Create Streamlit dashboard
4. Deploy on edge device
5. Improve occlusion handling
6. Add confidence filtering
7. Add logging system


Author
Sanjana Mehta