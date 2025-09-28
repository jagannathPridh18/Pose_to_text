#!/usr/bin/env python3
"""
S2T_test_final.py

Sign2Text inference script:
- Loads trained model + checkpoint
- Runs prediction on given .npz pose files
- Outputs ground truth + predicted text
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import pandas as pd
from transformers import T5Tokenizer

from S2T_train_BILSTS_TE1 import Sign2TextT5Adapter, POSE_JOINTS, DEVICE, CHECKPOINT_DIR, find_latest_checkpoint

CHECKPOINT_PATH = "checkpoints/checkpoint_epoch_70.pth.tar"
MANIFEST_CSV   = "processed/test_manifest.csv"

NPZ_FILES = [
    "processed/3VGUR_p_89o--7.npz", 
    "processed/exqm_484F14--53.npz",
    "processed/ImfeEQ9KUuc--16.npz",
    "processed/jDy4C7B8OwI--53.npz",
    "processed/aZOP6WYUH9o--4.npz",
    "processed/vdlee4DkKIo--13.npz", 
    "processed/SdQGjp7S1hU--31.npz",
    "processed/v59Zpd6ZoXE--24.npz",
    "processed/Y7FiVp0ya0g--7.npz",
    "processed/uF1sSfodn1I--21.npz",
    "processed/VEe7fj1ikGQ--16.npz"
]

# ---------------- LOAD GROUND TRUTH ----------------
def load_ground_truth(manifest_csv):
    df = pd.read_csv(manifest_csv)
    # make dict: "processed/xxx.npz" -> "text"
    return dict(zip(df["path"], df["text"]))

# ---------------- LOAD MODEL ----------------
def load_model(checkpoint_path=None, t5_model_name="t5-small"):
    tokenizer = T5Tokenizer.from_pretrained(t5_model_name)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "<pad>"})

    model = Sign2TextT5Adapter(POSE_JOINTS, t5_model_name=t5_model_name).to(DEVICE)

    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(CHECKPOINT_DIR)
    if checkpoint_path is None:
        raise FileNotFoundError("No checkpoint found in checkpoints/")

    ckpt = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    print(f"Loaded checkpoint from {checkpoint_path}")
    return model, tokenizer

# ---------------- PREPROCESS POSE ----------------
def preprocess_pose(npz_path):
    npz = np.load(npz_path, allow_pickle=True)
    if "pose" in npz:
        pose = npz["pose"]
    else:
        pose = npz[npz.files[0]]

    pose = np.nan_to_num(pose, nan=0.0, posinf=0.0, neginf=0.0)

    if pose.ndim == 3:
        T, J, C = pose.shape
        pose = pose.reshape(T, J * C)
    elif pose.ndim != 2:
        raise RuntimeError(f"Unexpected pose shape {pose.shape} in {npz_path}")

    mean = pose.mean(axis=0, keepdims=True)
    std = pose.std(axis=0, keepdims=True) + 1e-6
    pose = (pose - mean) / std

    pose_tensor = torch.tensor(pose, dtype=torch.float32).unsqueeze(0).to(DEVICE)
    pose_len = torch.tensor([pose.shape[0]], dtype=torch.long).to(DEVICE)
    return pose_tensor, pose_len

# ---------------- INFERENCE ----------------
def predict(npz_paths, checkpoint=CHECKPOINT_PATH, manifest_csv=MANIFEST_CSV):
    gt_dict = load_ground_truth(manifest_csv)
    model, tokenizer = load_model(checkpoint)
    results = {}
    for path in npz_paths:
        pose_tensor, pose_len = preprocess_pose(path)
        with torch.no_grad():
            gen_ids = model.generate_from_poses(pose_tensor, pose_len, max_len=128, num_beams=4)
            pred = tokenizer.decode(gen_ids[0], skip_special_tokens=True)
        gt = gt_dict.get(path, "[No ground truth in CSV]")
        results[path] = {"prediction": pred, "ground_truth": gt}
        print(f"\nFile: {os.path.basename(path)}")
        print(f"  Ground Truth : {gt}")
        print(f"  Prediction   : {pred}")
    return results

# ---------------- MAIN ----------------
if __name__ == "__main__":
    npz_files = NPZ_FILES
    predict(npz_files)
