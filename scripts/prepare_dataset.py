import shutil
from pathlib import Path

# ==================================================
# SOURCE PATHS
# ==================================================

REAL_SOURCE = Path(
    r"C:\Users\kunal\deepfake_detection_project\data\train\real\original_sequences\youtube\c23\videos"
)

FAKE_SOURCE = Path(
    r"C:\Users\kunal\deepfake_detection_project\data\train\fake\manipulated_sequences\Deepfakes\c23\videos"
)

# ==================================================
# OUTPUT PATH
# ==================================================

OUTPUT_DATASET = Path(
    r"C:\Users\kunal\deepfake_detection_project\dataset"
)

REAL_OUTPUT = OUTPUT_DATASET / "real"
FAKE_OUTPUT = OUTPUT_DATASET / "fake"

REAL_OUTPUT.mkdir(parents=True, exist_ok=True)
FAKE_OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# VIDEO EXTENSIONS
# ==================================================

video_extensions = [".mp4", ".avi", ".mov", ".mkv"]

# ==================================================
# GET VIDEOS
# ==================================================

real_videos = [
    file for file in REAL_SOURCE.iterdir()
    if file.suffix.lower() in video_extensions
]

fake_videos = [
    file for file in FAKE_SOURCE.iterdir()
    if file.suffix.lower() in video_extensions
]

print(f"Real Videos Found : {len(real_videos)}")
print(f"Fake Videos Found : {len(fake_videos)}")

# ==================================================
# COPY REAL VIDEOS
# ==================================================

print("\nCopying Real Videos...")

for idx, video in enumerate(real_videos, start=1):

    destination = REAL_OUTPUT / f"real_{idx:04d}{video.suffix}"

    shutil.copy2(video, destination)

print("Real Videos Completed.")

# ==================================================
# COPY FAKE VIDEOS
# ==================================================

print("\nCopying Fake Videos...")

for idx, video in enumerate(fake_videos, start=1):

    destination = FAKE_OUTPUT / f"fake_{idx:04d}{video.suffix}"

    shutil.copy2(video, destination)

print("Fake Videos Completed.")

print("\nDataset Prepared Successfully!")