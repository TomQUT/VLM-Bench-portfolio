"""Video -> frame paths -> ffmpeg extraction (cached) -> sliding windows."""
import glob
import os

from vlm_bench.environment import run_shell

VIDEO_EXTENSIONS = (".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v")


def resolve_videos(source, default_dir):
    """Resolves source (None/path/dir/list) into a sorted list of video paths."""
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
    """Extracts frames via ffmpeg, cached per video; force=True re-extracts."""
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
    """Slices frames into overlapping windows: n_windows = n_frames - window_size + 1."""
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
    """Extracts + windows every video; a window never mixes frames from two clips."""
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
