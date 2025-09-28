import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import argparse

# ----------------- Functions -----------------
def plot_frame(frame_landmarks, ax):
    """
    Plot one frame's pose landmarks (2D: x, y)
    """
    ax.clear()
    ax.set_xlim(0, 1920)  # Adjust to video width
    ax.set_ylim(1080, 0)  # Flip Y-axis for proper orientation

    # Body: 33 points
    body = frame_landmarks[:33]
    # Left hand: 21 points
    lh = frame_landmarks[33:54]
    # Right hand: 21 points
    rh = frame_landmarks[54:]

    # Plot body points
    ax.scatter(body[:, 0], body[:, 1], c='blue', label='body')
    # Plot hands
    ax.scatter(lh[:, 0], lh[:, 1], c='red', label='left hand')
    ax.scatter(rh[:, 0], rh[:, 1], c='green', label='right hand')

    ax.legend(loc='upper right')
    ax.set_title("Pose Visualization")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

# ----------------- Main -----------------
def visualize_npz(npz_file, fps=30, save_as_video=False):
    data = np.load(npz_file)
    landmarks = data["pose"]
    num_frames = landmarks.shape[0]

    fig, ax = plt.subplots(figsize=(8, 6))

    def update(frame_idx):
        plot_frame(landmarks[frame_idx], ax)

    ani = animation.FuncAnimation(fig, update, frames=num_frames, interval=1000/fps)
    # Always save the animation as a video file
    ani.save("pose_animation.mp4", writer="ffmpeg", fps=fps)
    print("✅ Animation saved to pose_animation.mp4")


# ----------------- CLI -----------------
if __name__ == "__main__":
    import numpy as np
    
    npz_file = "../processed/_-Db5LNVqTM--0.npz" 
    npz_file1 = "./pose_video_npz/clip_55_pose.npz"
    data = np.load(npz_file)
    for key in data.keys():
        array = data[key]
        print(f"Array '{key}' has shape: {array.shape}")

    data1 = np.load(npz_file1)
    for key in data1.keys():
        array = data1[key]
        print(f"Array '{key}' has shape: {array.shape}")
    
    visualize_npz(npz_file, save_as_video=True)
    visualize_npz(npz_file1, save_as_video=True)
