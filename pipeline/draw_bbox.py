import cv2
import random
import csv
import os
import imageio

# ===================== CONFIG =====================
videos = []
for f in os.listdir('videos_new'):
    if f.endswith('.mp4'):
        videos.append(os.path.join('./videos_new', f))

output_csv = "bounding_boxes_clean.csv"

# Desired display resolution
display_width = 960
display_height = 540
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
    try:
        reader = imageio.get_reader(video)
        total_frames = reader.count_frames()
    except Exception as e:
        print(f"❌ Skipping {video}: cannot read video ({e})")
        continue

    if total_frames == 0:
        print(f"❌ Skipping {video}: video has 0 frames")
        continue

    # pick random frame index avoiding first and last 20%
    start = int(total_frames * 0.2)
    end = int(total_frames * 0.8)
    frame_idx = random.randint(start, end)

    try:
        frame = reader.get_data(frame_idx)
    except Exception as e:
        print(f"❌ Skipping {video}: cannot read frame ({e})")
        continue

    # Resize frame to manageable display size
    orig_height, orig_width = frame.shape[:2]
    scale_x = display_width / orig_width
    scale_y = display_height / orig_height
    frame = cv2.resize(frame, (display_width, display_height))

    frame_copy = frame.copy()
    cv2.namedWindow("Frame")
    cv2.setMouseCallback("Frame", draw_rectangle, frame)

    print(f"Video: {video}, Frame: {frame_idx}")
    print("👉 Draw bounding box with mouse. Press ENTER=save, ESC=undo, TAB=skip video")

    while True:
        cv2.imshow("Frame", frame_copy)
        key = cv2.waitKey(1) & 0xFF

        if key == 13:  # Enter key → save bbox
            if bbox:
                # Scale bounding box back to original frame size
                x1, y1, x2, y2 = bbox
                x1 = int(x1 / scale_x)
                y1 = int(y1 / scale_y)
                x2 = int(x2 / scale_x)
                y2 = int(y2 / scale_y)
                with open(output_csv, mode="a", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow([video, x1, y1, x2, y2])
                print(f"✅ Saved bbox for {video}: {x1, y1, x2, y2}")
            break

        elif key == 27:  # ESC key → undo bounding box
            bbox = None
            frame_copy = frame.copy()
            print("↩️ Undo bbox, draw again.")

        elif key == 9:  # Tab key → skip video
            print(f"⏩ Skipped {video}")
            bbox = None
            break

cv2.destroyAllWindows()
