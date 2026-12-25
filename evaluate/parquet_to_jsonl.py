#!/usr/bin/env python3
"""
Convert HuggingFace LoVR Parquet annotation files
(clip_train.parquet, clip_test.parquet, video_train.parquet, video_test.parquet)
into all_clip.jsonl and all_video.jsonl expected by the evaluation scripts.
"""

import argparse
from pathlib import Path
import pandas as pd


def convert(caption_dir: Path, split: str = "all") -> None:
    if split == "all":
        clip_files = ["clip_train.parquet", "clip_test.parquet"]
        video_files = ["video_train.parquet", "video_test.parquet"]
    else:
        clip_files = [f"clip_{split}.parquet"]
        video_files = [f"video_{split}.parquet"]

    clip_dfs = [pd.read_parquet(caption_dir / f) for f in clip_files if (caption_dir / f).exists()]
    video_dfs = [pd.read_parquet(caption_dir / f) for f in video_files if (caption_dir / f).exists()]

    if not clip_dfs or not video_dfs:
        raise FileNotFoundError(f"Expected Parquet files not found in {caption_dir}")

    all_clip = pd.concat(clip_dfs, ignore_index=True)
    all_video = pd.concat(video_dfs, ignore_index=True)

    clip_out = caption_dir / "all_clip.jsonl"
    video_out = caption_dir / "all_video.jsonl"
    all_clip.to_json(clip_out, orient="records", lines=True, force_ascii=False)
    all_video.to_json(video_out, orient="records", lines=True, force_ascii=False)

    print(f"[OK] Wrote {len(all_clip)} clips  -> {clip_out}")
    print(f"[OK] Wrote {len(all_video)} videos -> {video_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert LoVR Parquet annotations to JSONL.")
    parser.add_argument("--caption_dir", type=Path, required=True, help="Directory containing *.parquet files.")
    parser.add_argument("--split", choices=["all", "train", "test"], default="all", help="Which split(s) to merge.")
    args = parser.parse_args()
    convert(args.caption_dir, args.split)
