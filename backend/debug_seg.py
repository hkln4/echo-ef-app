import sys
import cv2
import numpy as np
from pipeline import read_video_gray, segment_echo

video_path = sys.argv[1]
frames = read_video_gray(video_path)
print(f"Frames: {len(frames)}, frame shape: {frames[0].shape}, "
      f"dtype: {frames[0].dtype}, min: {frames.min()}, max: {frames.max()}, "
      f"mean: {frames.mean():.1f}")

masks = segment_echo(frames)
print(f"Masks: {masks.shape}, total positive pixels: {masks.sum()}, "
      f"mean mask area per frame: {masks.sum() / len(masks):.1f}")

for i in [0, len(frames) // 2, len(frames) - 1]:
    gray = cv2.resize(frames[i], (256, 256))
    panel = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    mask = cv2.resize(masks[i], (256, 256), interpolation=cv2.INTER_NEAREST)
    panel[mask > 0] = (0, 255, 0)
    cv2.imwrite(f"debug_frame_{i}.png", panel)
    print(f"Saved debug_frame_{i}.png — mask pixels: {masks[i].sum()}")