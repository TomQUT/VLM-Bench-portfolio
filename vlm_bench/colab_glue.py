"""
<summary>
Colab-only helpers: mounting Drive and the upload file picker. Only these
two functions import google.colab, and only when called, so importing
vlm_bench elsewhere (Orin, a plain Linux box) never touches Colab.
</summary>
"""
import os


def mount_drive(paths):
    """
    <summary>Mounts Google Drive and creates every directory the config
    points at under it.</summary>
    <param name="paths">A Config.paths object.</param>
    """
    from google.colab import drive
    drive.mount("/content/drive")
    for directory in (paths.root, paths.videos_dir, paths.frames_dir,
                       paths.results_dir, paths.ollama_models_dir):
        os.makedirs(directory, exist_ok=True)
    if paths.ollama_models_cache_dir:
        os.makedirs(paths.ollama_models_cache_dir, exist_ok=True)


def upload_videos(dest_dir):
    """
    <summary>Opens Colab's file picker and saves the selected files into
    dest_dir.</summary>
    <param name="dest_dir">Directory to save uploaded files into.</param>
    <returns>List of saved file paths.</returns>
    """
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
