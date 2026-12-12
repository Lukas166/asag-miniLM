"""Run V3 orchestration offline with a tiny random NLI checkpoint and synthetic rows.

Uses the real local MiniLM weights. This verifies execution/export, NOT ASAG
accuracy, pretrained NLI quality, Colab GPU behavior, or deployment latency.
Run with the notebook's Transformers/Accelerate versions in a working Torch env.
"""
import ast
import contextlib
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["MPLBACKEND"] = "Agg"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import pandas as pd
    import torch
    from transformers import BertTokenizerFast, DebertaV2Config, DebertaV2ForSequenceClassification
    import asag_v3_runtime as rt

    notebook = json.loads((ROOT / "ASAG_NLI_QuestionAware_v3.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    with tempfile.TemporaryDirectory(prefix="asag-v3-smoke-") as temp:
        temporary_root = Path(temp).resolve()
        assert temporary_root.parent == Path(tempfile.gettempdir()).resolve()
        nli_path = temporary_root / "tiny_nli"
        nli_path.mkdir()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "question", "reference",
                 "answer", "student", "a", "function", "calls", "itself", "loop", "never", ":", "."]
        (nli_path / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
        tokenizer = BertTokenizerFast(vocab_file=str(nli_path / "vocab.txt"), do_lower_case=True)
        tokenizer.save_pretrained(nli_path)
        config = DebertaV2Config(vocab_size=len(vocab), hidden_size=24, num_hidden_layers=1,
                                num_attention_heads=2, intermediate_size=48, max_position_embeddings=128,
                                relative_attention=True, pos_att_type=["p2c", "c2p"], position_buckets=16,
                                max_relative_positions=64, num_labels=3)
        DebertaV2ForSequenceClassification(config).save_pretrained(nli_path)
        namespace = {"__name__": "__smoke_notebook__"}
        exec(next(source for source in sources if source.startswith("import gc")), namespace)
        namespace.update({
            "rt": rt, "SEED": 42, "DATASET_REPO": "synthetic-smoke-only", "DATASET_REVISION": "smoke",
            "dataset_sha": "smoke", "NLI_MODEL": str(nli_path), "nli_sha": None,
            "MINILM_BASE": "sentence-transformers/all-MiniLM-L6-v2", "MINILM_ZIP": "",
            "MINILM_LOCAL_DIR": str(ROOT.parent / "models" / "minilm-asag-finetuned"),
            "TRAIN_DEVICE": "cpu", "LATENCY_DEVICE": "cpu", "CPU_THREADS": 2,
            "LEARNING_RATES": [1e-4], "MAX_EPOCHS": 1, "EARLY_STOPPING_PATIENCE": 1,
            "TRAIN_BATCH_SIZE": 2, "EVAL_BATCH_SIZE": 2, "GRADIENT_ACCUMULATION": 2,
            "MAX_LENGTH": 64, "HARD_NEGATIVE_MAX_SCORE": 2.0, "HARD_NEGATIVE_TOP_FRACTION": 0.25,
            "HARD_NEGATIVE_MULTIPLIER": 2.0, "HARD_NEGATIVE_MAX_FRACTION": 0.25,
            "MAX_P95_SECONDS": 999.0, "ENSEMBLE_MIN_RMSE_GAIN": 0.02, "RMSE_TIE_TOLERANCE": 0.005,
            "LATENCY_SAMPLES": 3, "AUTO_DOWNLOAD": False, "RUN_DIR": temporary_root / "run"})
        namespace["RUN_DIR"].mkdir()
        torch.set_num_threads(2)
        # Execute the actual notebook's JSON helpers without contacting the Hub.
        helper_source = next(source for source in sources if "def json_safe" in source)
        functions = [node for node in ast.parse(helper_source).body if isinstance(node, ast.FunctionDef)]
        exec(compile(ast.Module(body=functions, type_ignores=[]), "json_helpers", "exec"), namespace)
        frames = {}
        for subset in ("open_ended", "close_ended"):
            frames[subset] = pd.DataFrame([
                {"question": f"{subset} What is recursion variant {q}?",
                 "instructor_answer": "A function calls itself.",
                 "student_answer": answer, "score_avg": score}
                for q in range(10) for answer, score in [
                    ("A function invokes itself.", 5.),
                    ("A loop can repeat.", 2.5),
                    ("A function must never call itself.", 0.)]])
        data, integrity = rt.prepare_data(frames)
        splits = rt.split_by_question(data)
        namespace.update(data=data, integrity=integrity, splits=splits,
                         train=splits["train"], validation=splits["validation"], test=splits["test"])
        # Include real baseline, all three training variants, selection, test,
        # export, reload verification and ZIP creation. No fake Trainer/scorers.
        start = next(i for i, source in enumerate(sources) if "def extract_minilm_zip" in source)
        log_path = temporary_root / "execution.log"
        try:
            with log_path.open("w", encoding="utf-8") as log:
                with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    for index, source in enumerate(sources[start:], start=start):
                        print(f"Executing notebook code cell {index}", flush=True)
                        exec(compile(source, f"notebook_code_{index}", "exec"), namespace)
            assert len(namespace["training_rows"]) == 3
            verification = json.loads((namespace["BUNDLE_DIR"] / "reports" / "export_verification.json").read_text())
            assert verification["passed"]
            assert Path(namespace["zip_path"]).is_file()
            print("PASS: three tiny CPU training variants, selection, historical-test pipeline, export, reload, and ZIP.")
            print("Selected kind:", namespace["selected"]["kind"])
            print("This is a functional smoke check, not an accuracy evaluation.")
        except Exception:
            print(log_path.read_text(encoding="utf-8")[-14000:])
            raise


if __name__ == "__main__":
    main()
