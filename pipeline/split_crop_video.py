import os
import cv2
import csv
import pandas as pd
import subprocess

# ================= CONFIG =================
videos_dir = "./videos"                # folder where videos are stored
transcripts_dir = "./transcripts"      # folder where transcripts are stored
bbox_file = "bounding_boxes.csv"       # csv with video,x1,y1,x2,y2
output_dir = "processed_videos"
manifest_file = os.path.join(output_dir, "manifest.csv")
# ==========================================


def parse_timestamp(ts: str) -> float:
    """
    Convert timestamp like '0:04' or '1:23' to seconds.
    """
    parts = ts.strip().split(":")
    if len(parts) == 2:
        m, s = parts
        return int(m) * 60 + int(s)
    elif len(parts) == 3:
        h, m, s = parts
        return int(h) * 3600 + int(m) * 60 + int(s)
    return 0.0


def read_transcript(transcript_file):
    """
    Read transcript file -> [(start_time, text), ...]
    Each timestamp line is followed by its transcription.
    """
    entries = []
    with open(transcript_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    for i in range(0, len(lines), 2):
        ts = parse_timestamp(lines[i])
        text = lines[i+1]
        entries.append((ts, text))
    return entries

import subprocess

def crop_and_cut(video_path, bbox, transcript_entries, save_dir):
    x1, y1, x2, y2 = bbox
    os.makedirs(save_dir, exist_ok=True)
    manifest_entries = []

    for i, (start, text) in enumerate(transcript_entries):
        end = transcript_entries[i+1][0] if i+1 < len(transcript_entries) else None
        clip_path = os.path.join(save_dir, f"clip_{i+1}.mp4")
        crop_filter = f"crop={x2-x1}:{y2-y1}:{x1}:{y1}"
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


def main():
    os.makedirs(output_dir, exist_ok=True)

    # Load bounding box data
    bbox_df = pd.read_csv(bbox_file)

    all_entries = []

    for _, row in bbox_df.iterrows():
        video_path = row["video"]   # use path from CSV directly
        video_basename = os.path.splitext(os.path.basename(video_path))[0]

        # Transcript always comes from ./transcripts
        transcript_file = os.path.join(transcripts_dir, f"{video_basename}.txt")

        # Debug prints
        print("Looking for video:", video_path)
        print("Looking for transcript:", transcript_file)

        x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])

        if not os.path.exists(video_path):
            print(f"Missing video: {video_path}")
            continue
        if not os.path.exists(transcript_file):
            print(f"Missing transcript: {transcript_file}")
            continue

        transcript_entries = read_transcript(transcript_file)
        save_dir = os.path.join(output_dir, video_basename)

        manifest_entries = crop_and_cut(video_path, (x1, y1, x2, y2), transcript_entries, save_dir)
        all_entries.extend(manifest_entries)


    # Write manifest
    with open(manifest_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["video_path", "text_transcription"])
        writer.writerows(all_entries)

    print(f"Processing complete. Manifest saved at {manifest_file}")


if __name__ == "__main__":
    main()
    
    videos = []
    for f in os.listdir("/home/user/Desktop/iSign/pipeline/video_chunks_ffmpeg/video1/"):
        videos.append(os.path.join("/home/user/Desktop/iSign/pipeline/video_chunks_ffmpeg/video1/", f))
    process_videos_to_npz(videos)
