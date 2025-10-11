import os
import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi

# ================= CONFIG =================
urls = [
    "https://www.youtube.com/watch?v=eviMiu5keNY",
    "https://www.youtube.com/watch?v=rePUUJo7s70",
    "https://www.youtube.com/watch?v=G92ZX4AViso",
    "https://www.youtube.com/watch?v=vlKiOsqwkG8",
    "https://www.youtube.com/watch?v=QmB7gr7BK9I",
    "https://www.youtube.com/watch?v=fb_8LAz4de8",
    "https://www.youtube.com/watch?v=EhV2-1Ic1cM",
    "https://www.youtube.com/watch?v=gb0BBp9G02U",
    "https://www.youtube.com/watch?v=Phi1pB7maIs",
    "https://www.youtube.com/watch?v=6JpMYk2KLOM",
    "https://www.youtube.com/watch?v=0NGh8NQy8yk",
    "https://www.youtube.com/watch?v=7FN1Gyr1cJc",
    "https://www.youtube.com/watch?v=667ohpyq304",
    "https://www.youtube.com/watch?v=D0h7D3yIyo8",
    "https://www.youtube.com/watch?v=EvQzY4MqmMw",
    "https://www.youtube.com/watch?v=jCCNRYmiFXs",
    "https://www.youtube.com/watch?v=74VNTcP8UU4",
    "https://www.youtube.com/watch?v=Vo23dRAy_dA",
    "https://www.youtube.com/watch?v=gx6Om4RIxzs",
    "https://www.youtube.com/watch?v=ny3yu-HO05k",
    "https://www.youtube.com/watch?v=8jIrDOI0qjo",
    "https://www.youtube.com/watch?v=O4pZ1TxTVQI",
    "https://www.youtube.com/watch?v=0fQNO3WDc1M",
    "https://www.youtube.com/watch?v=nvpcEhSv14U",
    "https://www.youtube.com/watch?v=nBzbpUi3VXg",
    "https://www.youtube.com/watch?v=5PLzFIMYV7E",
    "https://www.youtube.com/watch?v=Ws9HXTqghCE",
    "https://www.youtube.com/watch?v=dWKMdTohWq8",
    "https://www.youtube.com/watch?v=4vp0mh84gyQ",
    "https://www.youtube.com/watch?v=tfASzdtm-G8",
    "https://www.youtube.com/watch?v=j4VZQnyGCec",
    "https://www.youtube.com/watch?v=Mo6SMTDuLPE",
    "https://www.youtube.com/watch?v=MmAycY1oay0",
    "https://www.youtube.com/watch?v=VnorCsF0RUs",
    "https://www.youtube.com/watch?v=Wm5p56vNrZk",
    "https://www.youtube.com/watch?v=tXlM1DCPf08",
    "https://www.youtube.com/watch?v=5WtqHupVE5E",
    "https://www.youtube.com/watch?v=yWgjO54FDLg",
    "https://www.youtube.com/watch?v=AZVLZBQvERI&pp=0gcJCfYJAYcqIYzv",
    "https://www.youtube.com/watch?v=e5xo_ejaQ4Q",
    "https://www.youtube.com/watch?v=mt29S5E_VK8&pp=0gcJCfYJAYcqIYzv",
    "https://www.youtube.com/watch?v=yg-kVQpkxco",
    "https://www.youtube.com/watch?v=WTcneH04sV0",
    "https://www.youtube.com/watch?v=C8kMUMq6vZI"
]

video_dir = "videos/"
transcript_dir = "transcripts/"

os.makedirs(video_dir, exist_ok=True)
os.makedirs(transcript_dir, exist_ok=True)

ytt_api = YouTubeTranscriptApi()

# ================= DOWNLOAD =================
for url in urls:
    # Extract video info to get title and ID
    with yt_dlp.YoutubeDL({'quiet': True}) as ydl:
        info = ydl.extract_info(url, download=False)
        video_title = info.get('title', 'video')
        video_id = info.get('id')
        print(f"video_id | {video_id}")

    video_path = os.path.join(video_dir, f"{video_title}.mp4")
    transcript_path = os.path.join(transcript_dir, f"{video_title}.txt")

    # --- Download video if missing ---
    if not os.path.exists(video_path):
        ydl_opts_video = {
            'outtmpl': os.path.join(video_dir, '%(title)s.%(ext)s'),
            'format': 'bestvideo+bestaudio/best',
            'merge_output_format': 'mp4',
            'noplaylist': True,
            'ignoreerrors': True
        }
        with yt_dlp.YoutubeDL(ydl_opts_video) as ydl:
            ydl.download([url])
        print(f"✅ Video downloaded: {video_title}")
    else:
        print(f"⏩ Video already exists: {video_title}")

    # --- Fetch official transcript if missing ---
    if not os.path.exists(transcript_path):
        try:
            # fetch() returns a FetchedTranscript object
            result = ytt_api.fetch(video_id, languages=['en-IN'])

            # Save transcript in structured format
            with open(transcript_path, "w", encoding="utf-8") as f:
                for snippet in result.snippets:
                    start_sec = int(snippet.start)
                    hours = start_sec // 3600
                    minutes = (start_sec % 3600) // 60
                    seconds = start_sec % 60
                    timestamp = f"{hours:02d}:{minutes:02d}:{seconds:02d}"

                    f.write(f"{timestamp}\n")
                    f.write(f"{snippet.text}\n\n")

            print(f"✅ Transcript saved: {video_title}")
        except Exception as e:
            print(f"⚠️ Could not fetch transcript for {video_title}: {e}")
    else:
        print(f"⏩ Transcript already exists: {video_title}")
