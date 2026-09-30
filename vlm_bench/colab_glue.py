"""Colab-only helpers: mounting Drive and the upload-from-your-computer file
picker. Nothing else in vlm_bench imports google.colab at module load time —
only these two functions do, and only when actually called — so importing
vlm_bench anywhere else (Orin, a plain Linux box) never touches Colab.
"""
import os


def mount_drive(paths):
    """Mount Google Drive and make sure every directory this config points
    at under it actually exists."""
    from google.colab import drive
    drive.mount("/content/drive")
    for directory in (paths.root, paths.videos_dir, paths.frames_dir,
                       paths.results_dir, paths.ollama_models_dir):
        os.makedirs(directory, exist_ok=True)
    if paths.ollama_models_cache_dir:
        os.makedirs(paths.ollama_models_cache_dir, exist_ok=True)


def upload_videos(dest_dir):
    """Open Colab's file-picker, save whatever you select into dest_dir,
    and return the saved paths — feed them straight into the benchmark
    runner."""
    from google.colab import files
    os.makedirs(dest_dir, exist_ok=True)
    uploaded = files.upload()
    saved_paths = []
    for file_name, file_data in uploaded.items():
        saved_path = os.path.join(dest_dir, file_name)
        with open(saved_path, "wb") as out_file:
            out_file.write(file_data)
        saved_paths.append(saved_path)
        print(f"Saved {file_name} -> {saved_path}")
    return saved_paths
