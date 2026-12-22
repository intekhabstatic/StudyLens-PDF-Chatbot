"""Download the two public, quantized models into the Render build artifact."""
from pathlib import Path
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent / "models"

for repo, filename, directory in [
    ("sentence-transformers/all-MiniLM-L6-v2", "onnx/model_quint8_avx2.onnx", "embedding"),
    ("sentence-transformers/all-MiniLM-L6-v2", "tokenizer.json", "embedding"),
    ("bartowski/SmolLM2-360M-Instruct-GGUF", "SmolLM2-360M-Instruct-Q4_0.gguf", "chat"),
]:
    hf_hub_download(repo_id=repo, filename=filename, local_dir=ROOT / directory)
