import sys
from pathlib import Path

# Benchmark helpers live in bench/ (not part of the installed package).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from model_fixtures import hf_model, model_dir, our_model, test_prompts, tokenizer  # noqa: F401
