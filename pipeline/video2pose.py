import cv2
import os
import numpy as np
from tqdm import tqdm
import mediapipe as mp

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

# ---------------- Main processing ----------------
def process_videos_to_npz(video_list, output_dir="pose_video_npz"):
    """
    Extract pose+hand keypoints from a list of videos.
    Saves one .npz per video: landmarks [num_frames, 75, 3], confidence [num_frames, 75]
    """
    os.makedirs(output_dir, exist_ok=True)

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
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        frame_count = 0

        print(f"\n🎥 Processing video: {video_name} ({total_frames} frames)")

        landmarks_all = []
        confidence_all = []

        with tqdm(total=total_frames) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                h, w, _ = frame.shape
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = holistic.process(rgb)

                # Extract body + hands
                body_data, body_conf = body_points(results.pose_landmarks, w, h)
                print(body_data.shape)
                lh_data, lh_conf = component_points(results.left_hand_landmarks, w, h)
                rh_data, rh_conf = component_points(results.right_hand_landmarks, w, h)
                print(lh_data.shape)
                print(rh_data.shape)
                # Combine all landmarks
                data = np.concatenate([body_data[:,:2], lh_data[:,0:2], rh_data[:,0:2]])
                # conf = np.concatenate([body_conf, lh_conf, rh_conf])

                landmarks_all.append(data)
                # confidence_all.append(conf)

                frame_count += 1
                pbar.update(1)

        cap.release()

        # Convert to numpy arrays
        landmarks_all = np.stack(landmarks_all, axis=0)   # [num_frames, 75, 3]
        # confidence_all = np.stack(confidence_all, axis=0) # [num_frames, 75]

        # Save as .npz
        npz_path = os.path.join(output_dir, f"{video_name}_pose.npz")
        np.savez_compressed(npz_path, pose=landmarks_all)
        print(f"✅ Saved keypoints for {video_name}: {npz_path}")

    holistic.close()
    print(f"\n🎉 All videos processed. Output root: {output_dir}")

# ---------------- Example usage ----------------
if __name__ == "__main__":
    import os 
    videos = ["/home/user/Desktop/iSign/pipeline/processed_videos/video1/clip_55.mp4"]
    # for f in os.listdir("/home/user/Desktop/iSign/pipeline/video_chunks_ffmpeg/video1/"):
    #     videos.append(os.path.join("/home/user/Desktop/iSign/pipeline/video_chunks_ffmpeg/video1/", f))
    process_videos_to_npz(videos)
