import cv2
import os
import numpy as np
from tqdm import tqdm
import mediapipe as mp
import csv

# ---------------- Mediapipe setup ----------------
mp_holistic = mp.solutions.holistic

# ---------------- Helper functions ----------------
def body_points(component, width, height, num_points=33):
    if component is not None:
        lm = component.landmark
        data = np.array([[p.x * width, p.y * height, p.z] for p in lm])
        conf = np.array([p.visibility for p in lm])
        return data, conf
    return np.zeros((num_points, 3)), np.zeros(num_points)

def component_points(component, width, height, num_points=21):
    if component is not None:
        lm = component.landmark
        data = np.array([[p.x * width, p.y * height, p.z] for p in lm])
        conf = np.ones(num_points)
        return data, conf
    return np.zeros((num_points, 3)), np.zeros(num_points)

# ---------------- Manifest Loader ----------------
def load_manifest(manifest_path):
    """
    Loads manifest.csv -> dict {video_name: transcription}
    """
    mapping = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            video_path = row["video_path"].strip()
            text = row["text_transcription"].strip()
            # just the video filename without extension
            video_name = os.path.splitext(os.path.basename(video_path))[0]
            mapping[video_name] = text
    return mapping

# ---------------- Main processing ----------------
def process_videos_to_npz(video_list, manifest_path, output_dir="pose_video_npz"):
    """
    Extract pose+hand keypoints + text transcription from videos.
    Saves one .npz per video: pose [num_frames, 75, 2], text (string)
    """
    os.makedirs(output_dir, exist_ok=True)

    # Load manifest
    manifest_map = load_manifest(manifest_path)

    holistic = mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        enable_segmentation=False,
        refine_face_landmarks=False
    )

    for video_path in video_list:
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"❌ Could not open video: {video_path}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"\n🎥 Processing video: {video_name} ({total_frames} frames)")

        landmarks_all = []

        with tqdm(total=total_frames) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                h, w, _ = frame.shape
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)

                # Extract body + hands
                body_data, _ = body_points(results.pose_landmarks, w, h)
                lh_data, _ = component_points(results.left_hand_landmarks, w, h)
                rh_data, _ = component_points(results.right_hand_landmarks, w, h)

                # Combine all (keeping only x,y)
                data = np.concatenate([body_data[:, :2], lh_data[:, :2], rh_data[:, :2]])
                landmarks_all.append(data)

                pbar.update(1)

        cap.release()

        # Convert to numpy arrays
        if len(landmarks_all) == 0:
            print(f"⚠️ No landmarks extracted for {video_name}")
            continue
        landmarks_all = np.stack(landmarks_all, axis=0)   # [num_frames, 75, 2]

        # Get transcription from manifest (if available)
        text = manifest_map.get(video_name, "")

        # Save as .npz
        npz_path = os.path.join(output_dir, f"{video_name}_pose.npz")
        np.savez_compressed(npz_path, pose=landmarks_all, text=text)
        print(f"✅ Saved keypoints + text for {video_name}: {npz_path}")

    holistic.close()
    print(f"\n🎉 All videos processed. Output root: {output_dir}")


# # ---------------- Example usage ----------------
# if __name__ == "__main__":
#     videos = ["/home/user/Desktop/iSign/pipeline/processed_videos/video2/clip_1.mp4"]
#     manifest_path = "/home/user/Desktop/iSign/pipeline/processed_videos/manifest.csv"
#     process_videos_to_npz(videos, manifest_path)
