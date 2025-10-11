import os
import csv
import pandas as pd
import subprocess
from video2pose import process_videos_to_npz
from concurrent.futures import ThreadPoolExecutor, as_completed

# ================= CONFIG =================
videos_dir = "./videos_new"
transcripts_dir = "./transcripts_new"
bbox_file = "./bounding_boxes_clean.csv"
output_dir = "processed_videos"
manifest_file = os.path.join(output_dir, "manifest.csv")

# GPU & Performance settings
USE_GPU = True  # Set to False to use CPU
MAX_WORKERS = 4  # Number of parallel video processing tasks
GPU_ID = 0  # GPU device ID (if you have multiple GPUs)
# ==========================================

import re

def parse_timestamp(ts: str) -> int:
    """
    Convert timestamp string into total seconds.
    Supports HH:MM:SS and MM:SS.
    """
    ts = ts.strip()

    # Match HH:MM:SS
    match_hms = re.match(r'^(\d+):(\d+):(\d+)$', ts)
    if match_hms:
        h, m, s = match_hms.groups()
        return int(h) * 3600 + int(m) * 60 + int(s)

    # Match MM:SS
    match_ms = re.match(r'^(\d+):(\d+)$', ts)
    if match_ms:
        m, s = match_ms.groups()
        return int(m) * 60 + int(s)

    # If not matching timestamp at all → raise or skip
    raise ValueError(f"Invalid timestamp format: {ts}")

def read_transcript(transcript_file):
    """
    Reads transcript file in alternating lines of:
    timestamp \n text
    """
    entries = []
    with open(transcript_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    for i in range(0, len(lines), 2):
        # ✅ Ensure first line is timestamp
        try:
            ts = parse_timestamp(lines[i])
        except ValueError:
            print(f"⚠️ Skipping invalid timestamp line: {lines[i]}")
            continue
        text = lines[i + 1] if i + 1 < len(lines) else ""
        entries.append((ts, text))

    return entries

def crop_and_cut(video_path, bbox, transcript_entries, save_dir):
    """
    GPU-accelerated video cropping and cutting using FFmpeg with NVENC
    """
    x1, y1, x2, y2 = bbox
    os.makedirs(save_dir, exist_ok=True)
    manifest_entries = []

    for i, (start, text) in enumerate(transcript_entries):
        end = transcript_entries[i+1][0] if i+1 < len(transcript_entries) else None
        clip_path = os.path.join(save_dir, f"clip_{i+1}.mp4")
        crop_filter = f"crop={x2-x1}:{y2-y1}:{x1}:{y1}"
        
        # GPU-accelerated FFmpeg command
        if USE_GPU:
            cmd = [
                "ffmpeg", "-y",
                "-hwaccel", "cuda",  # Enable CUDA hardware acceleration
                "-hwaccel_device", str(GPU_ID),  # Specify GPU device
                "-i", video_path,
                "-ss", str(start)
            ]
            if end is not None:
                cmd += ["-to", str(end)]
            cmd += [
                "-vf", crop_filter,
                "-c:v", "h264_nvenc",  # NVIDIA GPU encoder
                "-preset", "p4",  # Fast preset for NVENC (p1-p7, p4 is balanced)
                "-b:v", "5M",  # Bitrate
                clip_path
            ]
        else:
            # CPU fallback
            cmd = [
                "ffmpeg", "-y", "-i", video_path,
                "-ss", str(start)
            ]
            if end is not None:
                cmd += ["-to", str(end)]
            cmd += ["-vf", crop_filter, "-c:v", "libx264", "-preset", "fast", clip_path]
        
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        if os.path.exists(clip_path) and os.path.getsize(clip_path) > 0:
            manifest_entries.append((clip_path, text))
        else:
            print(f"⚠️ Failed to create clip {clip_path}")

    return manifest_entries

def process_single_video(row, transcripts_dir, output_dir):
    """
    Process a single video (for parallel execution)
    """
    video_path = row["video"]
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    transcript_file = os.path.join(transcripts_dir, f"{video_basename}.txt")
    save_dir = os.path.join(output_dir, video_basename)

    x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])

    if not os.path.exists(video_path):
        print(f"Missing video: {video_path}")
        return []
    if not os.path.exists(transcript_file):
        print(f"Missing transcript: {transcript_file}")
        return []

    # ✅ Skip processing if folder already exists
    if os.path.exists(save_dir) and os.listdir(save_dir):
        print(f"⏩ Skipping {video_basename}, already processed.")
        # still collect existing manifest entries
        entries = []
        for clip in sorted(os.listdir(save_dir)):
            clip_path = os.path.join(save_dir, clip)
            if clip.endswith(".mp4") and os.path.getsize(clip_path) > 0:
                # find transcript line index (clip_#.mp4)
                try:
                    idx = int(clip.split("_")[1].split(".")[0]) - 1
                    text = read_transcript(transcript_file)[idx][1]
                    entries.append((clip_path, text))
                except (IndexError, ValueError):
                    continue
        return entries

    # Process new videos
    print(f"🎬 Processing: {video_basename}")
    transcript_entries = read_transcript(transcript_file)
    manifest_entries = crop_and_cut(video_path, (x1, y1, x2, y2), transcript_entries, save_dir)
    print(f"✅ Completed: {video_basename} ({len(manifest_entries)} clips)")
    return manifest_entries

def pipeline():
    os.makedirs(output_dir, exist_ok=True)
    bbox_df = pd.read_csv(bbox_file)
    all_entries = []

    print(f"🚀 Starting pipeline with GPU={'ENABLED' if USE_GPU else 'DISABLED'}")
    print(f"📊 Processing {len(bbox_df)} videos with {MAX_WORKERS} parallel workers")

    # Parallel processing with ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # Submit all tasks
        future_to_row = {
            executor.submit(process_single_video, row, transcripts_dir, output_dir): idx
            for idx, row in bbox_df.iterrows()
        }
        
        # Collect results as they complete
        for future in as_completed(future_to_row):
            idx = future_to_row[future]
            try:
                manifest_entries = future.result()
                all_entries.extend(manifest_entries)
            except Exception as exc:
                print(f'❌ Video at index {idx} generated an exception: {exc}')

    # Write manifest
    with open(manifest_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "text_transcription"])
        writer.writerows(all_entries)

    print(f"✅ Processing complete. Manifest saved at {manifest_file}")
    print(f"📝 Total clips generated: {len(all_entries)}")

    # Stage 2: call imported extractor
    print("\n🎯 Starting pose extraction...")
    videos = [row[0] for row in all_entries]
    process_videos_to_npz(videos, manifest_file)


if __name__ == "__main__":
    pipeline()