import os
import datetime
from googleapiclient.discovery import build

# ========== Configuration ==========
API_KEY = "AIzaSyDqVaPZSlFw0kO-sRD6rbfYkR-Wb9TNGyg"
CHANNEL_ID = "UC99w_Bzj8ikOz8Gpv0prbNg"   # ISH News channel id from search result :contentReference[oaicite:0]{index=0}

# Time window: videos not older than this
YEARS = 2
now = datetime.datetime.utcnow()
earliest_allowed = now - datetime.timedelta(days=YEARS * 365)

# ========== Helper Functions ==========
def get_videos_from_channel(youtube, channel_id, page_token=None):
    """
    Returns a page of video items (with snippet + contentDetails) from the channel’s uploads playlist.
    """
    resp = youtube.search().list(
        part="snippet",
        channelId=channel_id,
        order="date",
        maxResults=50,
        pageToken=page_token,
        type="video"
    ).execute()
    return resp

def filter_recent(videos, earliest_dt):
    """
    Given a list of video items (with snippet.publishedAt), filter those >= earliest_dt.
    """
    filtered = []
    for item in videos:
        published_str = item["snippet"]["publishedAt"]  # e.g. "2025-06-06T12:34:56Z"
        published = datetime.datetime.strptime(published_str, "%Y-%m-%dT%H:%M:%SZ")
        if published >= earliest_dt:
            video_id = item["id"]["videoId"]
            filtered.append(video_id)
    return filtered

def get_recent_video_urls(api_key, channel_id, years=2):
    youtube = build("youtube", "v3", developerKey=api_key)
    token = None
    all_recent = []

    while True:
        resp = get_videos_from_channel(youtube, channel_id, page_token=token)
        items = resp.get("items", [])
        recent_ids = filter_recent(items, earliest_allowed)
        all_recent.extend(recent_ids)

        # If no items in this page are recent, we can break (older ones next)
        # But to be safe, continue until publishedAt < earliest_allowed
        # We check the oldest item in this page:
        if not items:
            break
        oldest = items[-1]
        oldest_published = datetime.datetime.strptime(
            oldest["snippet"]["publishedAt"], "%Y-%m-%dT%H:%M:%SZ"
        )
        if oldest_published < earliest_allowed:
            break

        token = resp.get("nextPageToken")
        if not token:
            break

    # Convert video IDs to full URLs
    urls = [f"https://www.youtube.com/watch?v={vid}" for vid in all_recent]
    return urls

# ========== Main ==========
if __name__ == "__main__":
    urls = get_recent_video_urls(API_KEY, CHANNEL_ID, years=YEARS)
    print(f"Found {len(urls)} videos from last {YEARS} years.")
    for u in urls:
        print(u)
