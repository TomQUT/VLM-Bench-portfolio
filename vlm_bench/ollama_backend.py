"""
<summary>
The ollama backend: install/serve the ollama runtime, keep models pulled
and cached, and call them over ollama's local HTTP API.
</summary>
<remarks>
Works unchanged on Colab (amd64) and Orin (arm64) — the official install
script picks the right arch. Only the manual fallback binary download
(cpu_architecture() in environment.py) needs to know which.
</remarks>
"""
import base64
import json
import os
import shutil
import subprocess
import time
import urllib.request

from vlm_bench.environment import cpu_architecture, print_gpu_info, run_shell


def install():
    """
    <summary>Installs the ollama CLI/server if not already on PATH. Does
    not start it or touch models — see start_server() / ensure_models().</summary>
    """
    if shutil.which("ollama"):
        version = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
        print("ollama already installed:", version)
        return

    print("Installing ollama ...")
    # Recent ollama releases ship the linux binary as .tar.zst, and the
    # official install.sh hard-requires the `zstd` CLI for that — installing
    # it first fixes the primary path in place on Debian/Ubuntu-based images
    # (Colab, most Orin JetPack images) that don't ship it by default.
    if not shutil.which("zstd"):
        try:
            run_shell("apt-get -qq update >/dev/null && apt-get -qq install -y zstd >/dev/null")
        except subprocess.CalledProcessError:
            print("Could not apt-get install zstd — continuing anyway.")

    try:
        run_shell("curl -fsSL https://ollama.com/install.sh | sh")
    except subprocess.CalledProcessError:
        print("Official installer failed — falling back to a direct binary install ...")
        asset_name = f"ollama-linux-{cpu_architecture()}.tar.zst"
        download_url = f"https://ollama.com/download/{asset_name}"
        run_shell(f"curl -fsSL -o /tmp/{asset_name} {download_url}")
        run_shell(f"zstd -d /tmp/{asset_name} -o /tmp/ollama.tar")
        run_shell("tar -C /usr -xf /tmp/ollama.tar")

    if not shutil.which("ollama"):
        raise RuntimeError("ollama install failed via both the official script and the manual fallback.")
    version = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
    print("ollama installed:", version)


def _server_is_up(server_url):
    try:
        urllib.request.urlopen(server_url, timeout=2)
        return True
    except Exception:
        return False


def start_server(server_url, models_dir, log_path):
    """
    <summary>Starts ollama serve in the background if not already
    running, pointed at models_dir for its on-disk model store.</summary>
    <param name="server_url">URL to poll for server readiness.</param>
    <param name="models_dir">On-disk model store, set as OLLAMA_MODELS.</param>
    <param name="log_path">File to redirect server stdout/stderr to.</param>
    """
    if _server_is_up(server_url):
        print("ollama server already running.")
        return

    os.environ["OLLAMA_MODELS"] = models_dir
    os.makedirs(models_dir, exist_ok=True)
    print(f"Starting ollama serve (OLLAMA_MODELS={models_dir}) ...")

    log_file = open(log_path, "w")
    subprocess.Popen(["ollama", "serve"], stdout=log_file, stderr=subprocess.STDOUT, env=os.environ.copy())

    seconds_waited = 0
    max_wait_seconds = 60
    while seconds_waited < max_wait_seconds:
        if _server_is_up(server_url):
            print("ollama server is up.")
            print_gpu_info()
            return
        time.sleep(1)
        seconds_waited += 1

    raise RuntimeError(f"ollama server did not come up within {max_wait_seconds}s — check {log_path}")


def _installed_model_names():
    output = subprocess.run(["ollama", "list"], capture_output=True, text=True).stdout
    lines = output.splitlines()[1:]  # first line is the header row
    names = set()
    for line in lines:
        if line.strip():
            names.add(line.split()[0])
    return names


def _rsync(source_dir, destination_dir):
    os.makedirs(destination_dir, exist_ok=True)
    if not shutil.which("rsync"):
        run_shell("apt-get -qq update >/dev/null && apt-get -qq install -y rsync >/dev/null")
    run_shell(f'rsync -a --info=progress2 "{source_dir}/" "{destination_dir}/"')


def ensure_models(model_specs, models_dir, models_cache_dir=None):
    """
    <summary>Ensures every model in model_specs is pulled into
    models_dir.</summary>
    <param name="model_specs">List of OllamaModelSpec to ensure.</param>
    <param name="models_dir">On-disk model store.</param>
    <param name="models_cache_dir">Optional longer-lived copy to restore
    from and back up to (e.g. Drive on Colab, where models_dir is
    ephemeral). Leave None when models_dir is already persistent.</param>
    """
    # Only worth restoring from the cache dir if one was configured, it
    # exists, and it actually has something in it — each check short-
    # circuits the next, same as the single chained condition would, but
    # each step is named so it's obvious what's being ruled out.
    cache_dir_is_configured = models_cache_dir is not None
    cache_dir_exists = cache_dir_is_configured and os.path.isdir(models_cache_dir)
    cache_dir_has_files = cache_dir_exists and os.listdir(models_cache_dir)
    if cache_dir_has_files:
        print(f"Restoring cached models from {models_cache_dir} (fast path) ...")
        _rsync(models_cache_dir, models_dir)

    have = _installed_model_names()
    missing = []
    for spec in model_specs:
        if spec.name not in have:
            missing.append(spec.name)
    if missing:
        print(f"Pulling {len(missing)} model(s) from the ollama registry: {missing}")
        for model_name in missing:
            print(f"\n--- ollama pull {model_name} ---", flush=True)
            run_shell(f"ollama pull {model_name}")
    else:
        print("All benchmark models already present locally.")

    if models_cache_dir:
        print(f"Syncing model store to {models_cache_dir} so the next run skips the download ...")
        _rsync(models_dir, models_cache_dir)

    size_output = subprocess.run(["du", "-sh", models_dir], capture_output=True, text=True).stdout.strip()
    print("Local model store size:", size_output or "unknown")


def unload_all(model_specs, server_url):
    """
    <summary>Evicts every model in model_specs from VRAM immediately,
    instead of waiting out its keep_alive timer.</summary>
    <param name="model_specs">List of OllamaModelSpec to unload.</param>
    <param name="server_url">ollama server URL.</param>
    """
    for spec in model_specs:
        payload = {"model": spec.name, "keep_alive": 0}
        request = urllib.request.Request(
            f"{server_url}/api/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        try:
            urllib.request.urlopen(request, timeout=30).read()
            print(f"unloaded {spec.name}")
        except Exception as error:
            print(f"  couldn't unload {spec.name}: {error}")


def _encode_image_base64(path):
    with open(path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode()


class OllamaBackend:
    """
    <summary>One ollama model, callable through the interface the runner
    uses for every backend: warm_up(frame_paths) and
    call(prompt_text, frame_paths).</summary>
    """

    def __init__(self, model_name, max_tokens, server_url):
        self.name = model_name
        self.max_tokens = max_tokens
        self.server_url = server_url

    def warm_up(self, frame_paths):
        # Small, fast call just to pay the model's load-into-VRAM cost
        # before the first timed call.
        self._request("hi", frame_paths, max_tokens=8, timeout_s=1800)

    def call(self, prompt_text, frame_paths):
        raw = self._request(prompt_text, frame_paths, self.max_tokens, timeout_s=2400)

        # ollama reports every duration in nanoseconds and omits some fields
        # entirely on certain models/versions — default those to 0 so the
        # conversions and division below never crash on a missing key.
        gen_tokens = raw.get("eval_count") or 0
        gen_duration_ns = raw.get("eval_duration") or 0
        gen_seconds = gen_duration_ns / 1e9

        tok_per_s = None
        if gen_seconds > 0:
            tok_per_s = round(gen_tokens / gen_seconds, 2)

        total_duration_ns = raw.get("total_duration") or 0
        load_duration_ns = raw.get("load_duration") or 0
        prompt_eval_duration_ns = raw.get("prompt_eval_duration") or 0

        return {
            "response": raw.get("response") or "",
            "thinking": raw.get("thinking") or "",
            "wall_s": round(raw["_wall_s"], 2),
            "total_s": round(total_duration_ns / 1e9, 2),
            "load_s": round(load_duration_ns / 1e9, 2),
            "prompt_tokens": raw.get("prompt_eval_count"),
            "prompt_eval_s": round(prompt_eval_duration_ns / 1e9, 2),
            "gen_tokens": gen_tokens,
            "gen_s": round(gen_seconds, 2),
            "tok_per_s": tok_per_s,
            "extra_note": f"({raw.get('done_reason')})",
        }

    def _request(self, prompt_text, frame_paths, max_tokens, timeout_s):
        # ollama's /api/generate takes images as a list of base64 strings,
        # one per frame in this window, in the same chronological order
        # they were extracted — same ordering contract as the Cosmos Edge
        # backend (see its _generate()).
        window_images_b64 = []
        for frame_path in frame_paths:
            encoded_image = _encode_image_base64(frame_path)
            window_images_b64.append(encoded_image)

        payload = {
            "model": self.name,
            "prompt": prompt_text,
            "images": window_images_b64,
            "stream": False,
            "think": False,
            "keep_alive": "10m",
            "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens},
        }
        request = urllib.request.Request(
            f"{self.server_url}/api/generate", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        start_time = time.time()
        response = json.load(urllib.request.urlopen(request, timeout=timeout_s))
        response["_wall_s"] = time.time() - start_time
        return response
