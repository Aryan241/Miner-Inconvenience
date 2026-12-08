"""Extract spaced video frames for COLMAP and record the source timestamps."""

import argparse
import csv
from hashlib import file_digest
from math import isfinite
from pathlib import Path
import re
import shutil
import subprocess


def extract(video, directory, interval, limit):
    if not isfinite(interval) or interval <= 0 or limit < 2:
        raise ValueError("Use a finite positive interval and a limit of at least two frames")
    directory.mkdir()
    frames = directory / "frames"
    try:
        frames.mkdir()
        filter_expression = (
            f"select='isnan(prev_selected_t)+gte(t-prev_selected_t,{interval})',showinfo"
        )
        result = subprocess.run([
            "ffmpeg", "-hide_banner", "-nostdin", "-i", str(video),
            "-map", "0:v:0", "-vf", filter_expression, "-fps_mode", "vfr",
            "-frames:v", str(limit), "-q:v", "2", str(frames / "frame-%06d.jpg"),
        ], text=True, capture_output=True, check=True)
        files = sorted(frames.glob("frame-*.jpg"))
        timestamps = re.findall(r"showinfo[^\n]*?\bn:\s*\d+.*?\bpts_time:\s*([-+\deE.]+)",
                                result.stderr)
        # FFmpeg may log a frame seen by the filter after the output limit.
        if len(files) < 2 or len(timestamps) < len(files):
            raise ValueError("Could not extract at least two frames with source timestamps")
        timestamps = timestamps[:len(files)]
        with video.open("rb") as stream:
            source_digest = file_digest(stream, "sha256").hexdigest()
        with (directory / "frames.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["frame_file", "source_timestamp_s", "source_video", "source_sha256"])
            writer.writerows((frame.name, timestamp, str(video), source_digest)
                             for frame, timestamp in zip(files, timestamps, strict=True))
    except BaseException:
        shutil.rmtree(directory)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("directory", type=Path, help="New output directory")
    parser.add_argument("--interval-s", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=250)
    args = parser.parse_args()
    try:
        extract(args.video, args.directory, args.interval_s, args.limit)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        parser.error(error.stderr.strip().splitlines()[-1] if error.stderr else str(error))


if __name__ == "__main__":
    main()
