import cv2
from pathlib import Path

ROOT = Path.home() / "Downloads" / "archive (6)" / "Video_Dataset" / "Video_Dataset"

videos = list(ROOT.rglob("*.mp4"))

print("Total videos:", len(videos))
print("\nChecking sample videos:\n")

for video in videos[:10]:
    cap = cv2.VideoCapture(str(video))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"{video.parent.name}: {frames} frames | {fps:.2f} FPS | {width}x{height}")
    cap.release()

print("\nVIDEO INSPECTION COMPLETED")
