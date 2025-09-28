import cv2
import random
import csv
import os

# ===================== CONFIG =====================
videos = []
for f in os.listdir('./videos'):
    if f.endswith('.mp4'):
        videos.append(os.path.join('./videos', f))

output_csv = "bounding_boxes.csv"
# ==================================================

# Mouse callback for drawing bounding box
drawing = False
ix, iy = -1, -1
bbox = None

def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, bbox, frame_copy

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y
        bbox = None

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            frame_copy = param.copy()
            cv2.rectangle(frame_copy, (ix, iy), (x, y), (0, 255, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        bbox = (ix, iy, x, y)
        cv2.rectangle(param, (ix, iy), (x, y), (0, 255, 0), 2)


# Ensure CSV has headers
if not os.path.exists(output_csv):
    with open(output_csv, mode="w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["video", "x1", "y1", "x2", "y2"])


for video in videos:
    cap = cv2.VideoCapture(video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # pick random frame index avoiding first and last 20%
    start = int(total_frames * 0.2)
    end = int(total_frames * 0.8)
    frame_idx = random.randint(start, end)

    # set frame position
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()

    if not ret:
        print(f"Could not read frame from {video}")
        cap.release()
        continue

    frame_copy = frame.copy()
    cv2.namedWindow("Frame")
    cv2.setMouseCallback("Frame", draw_rectangle, frame)

    print(f"Video: {video}, Frame: {frame_idx}")
    print("👉 Draw bounding box with mouse. Press ENTER to save, ESC to skip.")

    while True:
        cv2.imshow("Frame", frame_copy)
        key = cv2.waitKey(1) & 0xFF

        if key == 13:  # Enter key
            if bbox:
                x1, y1, x2, y2 = bbox
                with open(output_csv, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([video, x1, y1, x2, y2])
                print(f"✅ Saved bbox for {video}: {bbox}")
            break

        elif key == 27:  # ESC key
            print(f"❌ Skipped {video}")
            break

    cap.release()

cv2.destroyAllWindows()
