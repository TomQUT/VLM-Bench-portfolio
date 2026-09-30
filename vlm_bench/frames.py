"""Turning videos into the frame windows the benchmark actually sends to a
model: resolve a video source into file paths, extract frames with ffmpeg
(cached on disk), and slice consecutive frames into sliding windows.
"""
import glob
import os

from vlm_bench.environment import run_shell

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


def resolve_videos(source, default_dir):
    """Turn `source` into a sorted list of video file paths.

    `source` may be: None (falls back to `default_dir`), a single file path,
    a directory of videos, or a list/tuple mixing either of the above — so
    callers can pass whatever's convenient at the time."""
    if source is None:
        source = default_dir
        os.makedirs(source, exist_ok=True)

    if isinstance(source, (list, tuple)):
        all_paths = []
        for one_source in source:
            all_paths.extend(resolve_videos(one_source, default_dir))
        return all_paths

    if os.path.isdir(source):
        found_paths = []
        for extension in VIDEO_EXTENSIONS:
            found_paths.extend(glob.glob(os.path.join(source, f"*{extension}")))
        paths = sorted(found_paths)
    elif os.path.isfile(source):
        paths = [source]
    else:
        raise FileNotFoundError(f"No such video file or directory: {source}")

    if not paths:
        extensions_text = ", ".join(VIDEO_EXTENSIONS)
        raise FileNotFoundError(f"No video files ({extensions_text}) found in {source}")
    return paths


def frames_dir_for_video(video_path, frames_root):
    video_file_name = os.path.basename(video_path)          # "clip-01.mp4"
    video_stem, _extension = os.path.splitext(video_file_name)  # "clip-01", ".mp4"
    return os.path.join(frames_root, video_stem)


def extract_frames(video_path, frames_root, fps, force=False):
    """Extract frames from one video with ffmpeg, cached under
    `<frames_root>/<video-name>/` so re-running the same video is instant.
    Pass force=True to re-extract (e.g. after changing fps)."""
    out_dir = frames_dir_for_video(video_path, frames_root)
    os.makedirs(out_dir, exist_ok=True)

    existing_frames = sorted(glob.glob(f"{out_dir}/*.png"))
    if existing_frames and not force:
        video_name = os.path.basename(video_path)
        print(f"{len(existing_frames)} frames already cached for {video_name} -> {out_dir} "
              f"(pass force_extract=True to redo)")
        return existing_frames

    for frame_file in existing_frames:
        os.remove(frame_file)

    run_shell(f'ffmpeg -y -i "{video_path}" -vf fps={fps} "{out_dir}/frame-%04d.png"')

    new_frames = sorted(glob.glob(f"{out_dir}/*.png"))
    print(f"Extracted {len(new_frames)} frames from {os.path.basename(video_path)} -> {out_dir}")
    return new_frames


def sliding_windows(frame_files, window_size, stride):
    """Slice a list of frame files into overlapping windows of `window_size`
    consecutive frames, `stride` frames apart. Each window is what actually
    gets sent to a model in one call — this is the "spliced every N frames"
    logic.

    Worked example: 20 frames (e.g. a 10s clip extracted at fps=2),
    window_size=3, stride=1:
        window 0  = frames[0:3]   = [frame 0, frame 1, frame 2]
        window 1  = frames[1:4]   = [frame 1, frame 2, frame 3]
        window 2  = frames[2:5]   = [frame 2, frame 3, frame 4]
        ...
        window 17 = frames[17:20] = [frame 17, frame 18, frame 19]
    That's 18 windows, not 20 — the last window has to start no later than
    frame 17 so it still has 3 frames (17, 18, 19) to include. In general:
        number_of_windows = number_of_frames - window_size + 1

    If there aren't even enough frames for one full window, just return
    everything as a single (shorter) window instead of returning nothing."""
    if len(frame_files) <= window_size:
        return [frame_files]

    windows = []
    start_index = 0
    last_possible_start_index = len(frame_files) - window_size
    while start_index <= last_possible_start_index:
        end_index = start_index + window_size
        one_window = frame_files[start_index:end_index]
        windows.append(one_window)
        start_index += stride
    return windows


def build_all_windows(video_paths, frames_root, fps, window_size, stride, force_extract):
    """Extract frames for every video and slice them into windows, tagging
    each window with the video it came from so a window never mixes frames
    from two different clips."""
    all_windows = []  # list of (video_path, [frame_paths])
    for video_path in video_paths:
        frames = extract_frames(video_path, frames_root, fps, force=force_extract)
        if not frames:
            print(f"  no frames extracted from {video_path}, skipping")
            continue
        windows = sliding_windows(frames, window_size, stride)
        video_name = os.path.basename(video_path)
        print(f"  {video_name}: {len(frames)} frames -> {len(windows)} window(s)")
        for window in windows:
            all_windows.append((video_path, window))
    return all_windows
