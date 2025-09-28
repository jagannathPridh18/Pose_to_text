import numpy as np

# Load the .npz file
data1 = np.load("../processed/_-Db5LNVqTM--0.npz", allow_pickle=True)  # allow_pickle=True if arrays contain objects
data2 = np.load("./pose_video_npz/clip_55_pose.npz", allow_pickle=True)

# List all arrays stored in the file
print("Arrays in data1.npz file:", data1.files)
# Iterate and print each array
for name in data1.files:
    print(f"\nArray name: {name}")
    print(data1[name])
    print("Shape:", data1[name].shape)
    print("data1type:", data1[name].dtype)

print("#" * 50)

print("Arrays in data2.npz file:", data2.files)

# Iterate and print each array
for name in data2.files:
    print(f"\nArray name: {name}")
    print(data2[name])
    print("Shape:", data2[name].shape)
    print("data2type:", data2[name].dtype)
