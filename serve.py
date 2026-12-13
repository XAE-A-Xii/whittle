"""Modal app autotune-serve: one vLLM OpenAI server per model key (A10G, runtime LoRA)."""
import subprocess
import modal

MODELS = {  # key -> (function name, HF id)
    "qwen2.5-1.5b": ("serve_1_5b", "Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen2.5-3b": ("serve_3b", "Qwen/Qwen2.5-3B-Instruct"),
    "qwen2.5-7b": ("serve_7b", "Qwen/Qwen2.5-7B-Instruct"),
}
PORT = 8000

app = modal.App("autotune-serve")
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("vllm==0.11.0", "transformers==4.57.1", "huggingface_hub[hf_xet]")
    .env({"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "True", "HF_HOME": "/root/.cache/huggingface"})
)
vols = {
    "/adapters": modal.Volume.from_name("autotune-adapters", create_if_missing=True),
    "/root/.cache/huggingface": modal.Volume.from_name("autotune-hf-cache", create_if_missing=True),
}


def _refresh_adapters():  # ponytail: warm containers see a frozen Volume snapshot; reload it so newly trained adapters can be hot-loaded
    import time
    while True:
        try: vols["/adapters"].reload()
        except Exception: pass
        time.sleep(15)


def launch(hf_id: str):
    import threading
    threading.Thread(target=_refresh_adapters, daemon=True).start()
    subprocess.Popen([
        "vllm", "serve", hf_id, "--host", "0.0.0.0", "--port", str(PORT),
        "--enable-lora", "--max-lora-rank", "64", "--max-loras", "4",
        "--max-model-len", "4096", "--gpu-memory-utilization", "0.90", "--max-num-seqs", "32",
    ])


def deco(f):  # same settings for every model
    f = modal.web_server(PORT, startup_timeout=900)(f)
    f = modal.concurrent(max_inputs=32)(f)
    return app.function(image=image, gpu="A10G", volumes=vols, scaledown_window=600, timeout=3600)(f)


@deco
def serve_1_5b():
    launch("Qwen/Qwen2.5-1.5B-Instruct")


@deco
def serve_3b():
    launch("Qwen/Qwen2.5-3B-Instruct")


@deco
def serve_7b():
    launch("Qwen/Qwen2.5-7B-Instruct")
