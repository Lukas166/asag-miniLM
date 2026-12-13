"""Build a standalone Colab notebook, including its portable inference module."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from textwrap import dedent

ROOT = Path(__file__).resolve().parent
CELLS = []


def cell(kind, source):
    source = dedent(source).strip() + "\n"
    entry = {"cell_type": kind, "metadata": {}, "source": source.splitlines(keepends=True),
             "id": hashlib.sha256(f"{len(CELLS)}:{source}".encode()).hexdigest()[:12]}
    if kind == "code":
        entry.update(execution_count=None, outputs=[])
    CELLS.append(entry)


def md(source):
    cell("markdown", source)


def code(source):
    cell("code", source)


md("""
    # ASAG V3 — NLI Cross-Encoder, Question-Aware Input, dan Hard Negatives

    **Tujuan:** prediksi **skor saja**, bahasa Inggris, dataset MohlerASAG.
    Jalankan di **Google Colab → Runtime → Change runtime type → GPU (T4)**,
    kemudian **Run all** dari atas. Notebook ini mandiri; tidak perlu clone repo.

    Alur eksperimen: data → MiniLM baseline → NLI-initialized regression tanpa soal
    → dengan soal → dengan soal + hard negatives asli → validasi satu/dua model
    dan latency → kunci pilihan → test → ekspor ZIP dan fungsi `grade()`.

    Alur prediksi: soal + acuan + jawaban siswa → cleaning → Cross-Encoder
    terpilih → gabungkan MiniLM jika terpilih → skala `max_score` → `final_score`.
    Target training adalah `score_avg / 5`; jarak embedding hanya fitur/sinyal.

    **Catatan evaluasi:** pemisahan mengikuti V2 berdasarkan soal. Test lama sudah
    pernah diperiksa; hasilnya adalah perbandingan historis, bukan holdout baru.
    Validation dipakai untuk checkpoint, konfigurasi, dan bobot gabungan; angka
    validation adalah estimasi development. Klaim generalisasi baru perlu soal
    baru berlabel. Peningkatan akurasi belum diketahui sebelum notebook dijalankan.
""")
md("""
    ## 1. Instal dependensi
    Jalankan sel ini sebelum mengimpor library. Torch bawaan Colab dipertahankan
    agar sesuai driver GPU. Jika library sudah diimpor sebelum instalasi, restart
    session lalu jalankan kembali dari atas. Unduhan model dan training memerlukan
    koneksi internet. Data dan model sumber diunduh dari Hugging Face.
""")
code('''
    %pip install -q "transformers==4.55.4" "accelerate==1.10.1" "datasets==3.6.0" "huggingface-hub>=0.34,<1.0" "sentencepiece>=0.2,<0.3" "protobuf>=4.25,<6" "scikit-learn>=1.5,<1.8" "pandas>=2.2,<3" "pyarrow>=17,<23" matplotlib
''')
code("""
    import gc
    import hashlib
    import importlib
    import json
    import os
    import platform
    import shutil
    import sys
    import time
    import zipfile
    from datetime import datetime, timezone
    from pathlib import Path

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    # This notebook uses PyTorch only; avoid importing optional Keras/TF stacks.
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import torch
    import transformers
    from IPython.display import display
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import (AutoConfig, AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, EarlyStoppingCallback, Trainer,
                              TrainingArguments, set_seed)

    IN_COLAB = "google.colab" in sys.modules
    if IN_COLAB:
        from google.colab import files
    print("Python:", platform.python_version(), "Torch:", torch.__version__,
          "Transformers:", transformers.__version__)
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "not available")
""")
md("""
    ## 2. Konfigurasi
    Default: 6 run kecil (3 varian × 2 learning rate), maksimal 8 epoch/run,
    early stopping, batch kecil dan gradient accumulation. Waktu aktual bergantung
    GPU, panjang teks, dan early stopping; notebook menulis waktu setiap run.

    `MAX_P95_SECONDS=2.0` adalah **anggaran awal yang dapat diubah**, bukan janji
    latency. Seleksi menggunakan benchmark batch-one pada CPU Colab (2 thread)
    agar lebih mendekati API CPU. Ini mengukur model hangat, bukan cold start,
    network, concurrency, atau overhead server; ukur ulang di mesin deployment.
    Dua model harus memperbaiki RMSE minimal 0.02 poin dari single model terbaik
    yang memenuhi anggaran. Peningkatan sekecil ini tetap estimasi development.

    Untuk membandingkan **checkpoint MiniLM lama**, upload ZIP folder model lama
    lewat panel Files, isi `MINILM_ZIP`, lalu jalankan notebook. ZIP harus berisi
    folder dengan `config.json` dan bobot `.safetensors`/`.bin`. Tanpa upload,
    notebook memakai MiniLM pretrained dan menandai baseline tersebut secara jelas.
    Jangan menafsirkan fallback pretrained sebagai evaluasi checkpoint lama.
""")
code("""
    SEED = 42
    DATASET_REPO = "nkazi/MohlerASAG"
    DATASET_REVISION = "dac0673"
    NLI_MODEL = "cross-encoder/nli-deberta-v3-small"
    NLI_REVISION = "main"  # Resolved to an immutable SHA before training.
    MINILM_BASE = "sentence-transformers/all-MiniLM-L6-v2"
    MINILM_ZIP = ""  # Example: "/content/minilm-asag-finetuned.zip"
    MINILM_LOCAL_DIR = ""  # Optional existing model directory instead of a ZIP.

    TRAIN_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    REQUIRE_GPU = True
    LATENCY_DEVICE = "cpu"  # Change to "cuda" only if deployment uses a GPU.
    CPU_THREADS = 2
    LEARNING_RATES = [1e-5, 2e-5]
    MAX_EPOCHS = 8
    EARLY_STOPPING_PATIENCE = 2
    TRAIN_BATCH_SIZE = 4
    EVAL_BATCH_SIZE = 8
    GRADIENT_ACCUMULATION = 8
    MAX_LENGTH = 384
    HARD_NEGATIVE_MAX_SCORE = 2.0
    HARD_NEGATIVE_TOP_FRACTION = 0.25
    HARD_NEGATIVE_MULTIPLIER = 2.0
    HARD_NEGATIVE_MAX_FRACTION = 0.25
    MAX_P95_SECONDS = 2.0
    ENSEMBLE_MIN_RMSE_GAIN = 0.02
    RMSE_TIE_TOLERANCE = 0.005
    LATENCY_SAMPLES = 12
    AUTO_DOWNLOAD = True

    WORK_DIR = Path("/content/asag-v3") if IN_COLAB else Path.cwd() / "asag-v3-output"
    RUN_NAME = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f_UTC")
    RUN_DIR = WORK_DIR / RUN_NAME
    RUN_DIR.mkdir(parents=True, exist_ok=False)
    if REQUIRE_GPU and not torch.cuda.is_available():
        raise RuntimeError("Aktifkan Colab GPU, lalu jalankan ulang. CPU training tidak dijalankan otomatis.")
    if not 32 <= MAX_LENGTH <= 512:
        raise ValueError("MAX_LENGTH must be between 32 and 512 for this checkpoint.")
    if LATENCY_DEVICE == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA latency measurement requires a GPU.")
    torch.set_num_threads(CPU_THREADS)
    set_seed(SEED)
    print("Experiment directory:", RUN_DIR)
""")
md("""
    ## 3. Modul yang ikut diekspor
    Sel berikut menulis helper yang sudah tertanam di notebook. Tidak perlu
    mengunggah file `.py` terpisah. Sel ini juga menjadi kode inference hasil ekspor.
""")
code("%%writefile asag_v3_runtime.py\n" + (ROOT / "asag_v3_runtime.py").read_text(encoding="utf-8"))
code("""
    import asag_v3_runtime as rt
    importlib.reload(rt)

    def json_safe(value):
        if isinstance(value, dict):
            return {str(k): json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [json_safe(v) for v in value]
        if isinstance(value, np.generic):
            return json_safe(value.item())
        if isinstance(value, float) and not np.isfinite(value):
            return None
        if isinstance(value, Path):
            return str(value)
        return value

    def write_json(path, value):
        Path(path).write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")

    hub = HfApi()
    dataset_sha = hub.dataset_info(DATASET_REPO, revision=DATASET_REVISION).sha
    nli_sha = hub.model_info(NLI_MODEL, revision=NLI_REVISION).sha
    print("Pinned dataset:", dataset_sha)
    print("Pinned NLI:", nli_sha)
""")
md("""
    ## 4. Data, integritas, dan split berdasarkan soal
    Gunakan `score_avg` yang sudah pada skala 0–5, termasuk pada exam. Jangan
    menormalisasi ulang memakai kolom grader individual yang masih berskala 0–10.
    Exact duplicates dihapus seperti V2; konflik nilai manusia dipertahankan dan
    dilaporkan. Soal/teks yang hilang menyebabkan pemeriksaan berhenti.
""")
code("""
    raw_files = {"open_ended": "data/raw-oe-00001.parquet",
                 "close_ended": "data/raw-ce-00001.parquet"}
    raw_frames = {name: pd.read_parquet(hf_hub_download(
        repo_id=DATASET_REPO, repo_type="dataset", filename=filename, revision=dataset_sha))
        for name, filename in raw_files.items()}
    data, integrity = rt.prepare_data(raw_frames)
    splits = rt.split_by_question(data, seed=SEED)
    train, validation, test = (splits[name] for name in ("train", "validation", "test"))
    write_json(RUN_DIR / "data_integrity.json", integrity)
    for name, frame in splits.items():
        frame.to_csv(RUN_DIR / f"{name}.csv", index=False)
    split_summary = pd.DataFrame([
        {"split": name, "subset": subset, "answers": len(group), "questions": group.question_id.nunique()}
        for name, frame in splits.items() for subset, group in frame.groupby("subset")])
    split_summary.to_csv(RUN_DIR / "split_summary.csv", index=False)
    display(split_summary)
    print(integrity)
    print("Rows (train/validation/test):", len(train), len(validation), len(test))
    print("V2 recorded rows: 1624 / 347 / 378. Differences must be explained by the integrity report.")
    print("Data split fingerprint:", hashlib.sha256(
        json.dumps({name: frame.row_id.tolist() for name, frame in splits.items()}, sort_keys=True).encode()
    ).hexdigest())
    train.score_avg.hist(bins=np.linspace(0, 5, 21), figsize=(7, 3))
    plt.title("Training scores only")
    plt.xlabel("Human score (0-5)")
    plt.show()
""")
md("""
    ## 5. MiniLM baseline dan mining hard negatives asli
    MiniLM dibekukan pada eksperimen ini. Baseline memakai pooling yang sama
    dengan model sebelumnya: masked mean pooling, L2 normalization, cosine.
    Kalibrasi dibandingkan dengan clipping menggunakan **out-of-fold validation
    berdasarkan soal**. Hanya prediksi OOF yang dipakai untuk memilih gabungan;
    kalibrasi yang di-fit pada seluruh validation baru dipakai saat test/ekspor.

    Hard negatives adalah jawaban train bernilai ≤2 yang similarity-nya berada
    pada bagian atas kelompok soalnya. Jumlah dan bobot dibatasi. Nilai asli tidak
    diubah; jawaban dengan konflik label identik tidak mendapat bobot tambahan.
    Tidak ada jawaban sintetis, pasangan acak lintas soal, atau mining dari test.
""")
code("""
    def extract_minilm_zip(zip_path):
        destination = RUN_DIR / "uploaded_minilm"
        destination.mkdir(exist_ok=True)
        with zipfile.ZipFile(zip_path) as archive:
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError("ZIP entry escapes extraction directory.")
            archive.extractall(destination)
        roots = [path.parent for path in destination.rglob("config.json")
                 if (path.parent / "model.safetensors").exists() or (path.parent / "pytorch_model.bin").exists()]
        if len(roots) != 1:
            raise ValueError("ZIP must contain exactly one complete MiniLM model directory.")
        return roots[0]

    if MINILM_LOCAL_DIR and not (Path(MINILM_LOCAL_DIR) / "config.json").is_file():
        raise FileNotFoundError("MINILM_LOCAL_DIR was specified but is not a complete model directory.")
    local_options = [Path(p) for p in [MINILM_LOCAL_DIR] if p]
    local_options += [Path("/content/minilm-asag-finetuned"),
                      Path("/content/asag-miniLM/models/minilm-asag-finetuned"),
                      Path.cwd().parent / "models/minilm-asag-finetuned",
                      Path.cwd() / "models/minilm-asag-finetuned"]
    if MINILM_ZIP:
        minilm_source = extract_minilm_zip(MINILM_ZIP)
        minilm_revision = None
    else:
        minilm_source = next((p for p in local_options if (p / "config.json").exists()), MINILM_BASE)
        minilm_revision = hub.model_info(MINILM_BASE).sha if str(minilm_source) == MINILM_BASE else None
    minilm_provenance = {"source": str(minilm_source), "revision": minilm_revision,
                         "type": "pretrained_fallback" if str(minilm_source) == MINILM_BASE else "uploaded_or_local_checkpoint"}
    print("ACTUAL MiniLM BASELINE:", minilm_provenance)
    minilm = rt.MiniLMScorer(minilm_source, TRAIN_DEVICE, revision=minilm_revision)
    if minilm.model.config.hidden_size != 384:
        raise ValueError("Expected the existing 384-dimensional MiniLM sentence encoder.")
    train_sims = minilm.similarities(train)
    val_sims = minilm.similarities(validation)
    minilm_val, minilm_calibration, calibration_rows = rt.fit_calibration(
        val_sims, validation.label.to_numpy(), validation.question_id.to_numpy())
    display(pd.DataFrame(calibration_rows).round(4))
    pd.DataFrame(calibration_rows).to_csv(RUN_DIR / "minilm_calibration_metrics.csv", index=False)
    minilm_saved = RUN_DIR / "minilm_source"
    minilm.save(minilm_saved)
    minilm.model.to(LATENCY_DEVICE)
    minilm.device = LATENCY_DEVICE
    probes = rt.latency_sample(validation, LATENCY_SAMPLES)
    minilm_latency = rt.benchmark(
        lambda frame: rt.apply_calibration(minilm.similarities(frame), minilm_calibration), probes)
    print("MiniLM warm batch-one latency:", {k: v for k, v in minilm_latency.items() if k != "sample_seconds"})
    if LATENCY_DEVICE != "cuda":
        torch.cuda.empty_cache()
    weights, mined = rt.hard_negative_weights(
        train, train_sims, low_score=HARD_NEGATIVE_MAX_SCORE,
        top_fraction=HARD_NEGATIVE_TOP_FRACTION, multiplier=HARD_NEGATIVE_MULTIPLIER,
        max_fraction=HARD_NEGATIVE_MAX_FRACTION)
    mined.to_csv(RUN_DIR / "hard_negatives_train.csv", index=False)
    print(f"Hard negatives: {len(mined)}/{len(train)} real training answers; labels unchanged.")
    if mined.empty:
        print("No qualifying hard negatives. The weighted variant will equal ordinary weighting; inspect the mining configuration.")
    display(mined[["question", "instructor_answer", "student_answer", "score_avg", "minilm_similarity"]].head(10))
    print("Mean-score-only validation baseline:", rt.regression_metrics(
        validation.score_avg.to_numpy(), np.full(len(validation), train.score_avg.mean())))
    np.savez(RUN_DIR / "minilm_development_predictions.npz", train_sims=train_sims,
             validation_sims=val_sims, validation_oof_scores=minilm_val)
""")
md("""
    ## 6. Training Cross-Encoder → regresi satu skor
    Bobot backbone berasal dari model NLI. Head klasifikasi tiga kelas **diganti**
    head satu nilai; warning ukuran classifier saat loading adalah konsekuensi
    yang diharapkan. Output ini tidak lagi merupakan tiga probabilitas NLI.

    Input question-aware: `Question + Reference answer` sebagai teks A dan
    `Student answer` sebagai teks B. Varian tanpa soal memakai referensi saja
    sebagai teks A. Truncation `longest_first` membatasi total panjang pasangan.

    Loss: MSE pada target kontinu 0–1; varian hard negatives memakai weighted
    MSE dengan bobot dinormalisasi secara global. Validation selalu berbobot 1.
    Checkpoint dipilih dari validation RMSE, bukan loss train atau skor test.
    Prediksi dibatasi 0–1 sebelum evaluasi dan setelah inference; tidak memakai
    sigmoid tambahan pada checkpoint regresi. Training fp16 pada GPU, gradient
    clipping, early stopping, dan gradient accumulation membantu penggunaan T4.
""")
code("""
    class PairDataset(torch.utils.data.Dataset):
        def __init__(self, frame, tokenizer, question_aware, sample_weights=None):
            left, right = rt.pair_texts(frame, question_aware)
            self.encodings = tokenizer(left, right, truncation="longest_first", max_length=MAX_LENGTH)
            self.labels = frame.label.to_numpy(dtype=np.float32)
            self.weights = (np.ones(len(frame), dtype=np.float32) if sample_weights is None
                            else np.asarray(sample_weights, dtype=np.float32))
            self.weights = self.weights / self.weights.mean()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {key: value[index] for key, value in self.encodings.items()}
            return {**item, "labels": float(self.labels[index]), "sample_weight": float(self.weights[index])}

    class PairCollator:
        def __init__(self, tokenizer):
            self.pad = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8 if torch.cuda.is_available() else None)

        def __call__(self, examples):
            labels = torch.tensor([item["labels"] for item in examples], dtype=torch.float32)
            sample_weights = torch.tensor([item["sample_weight"] for item in examples], dtype=torch.float32)
            batch = self.pad([{k: v for k, v in item.items() if k not in {"labels", "sample_weight"}}
                              for item in examples])
            return {**batch, "labels": labels, "sample_weight": sample_weights}

    class WeightedRegressionTrainer(Trainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.pop("labels")
            sample_weights = inputs.pop("sample_weight")
            outputs = model(**inputs)
            losses = torch.nn.functional.mse_loss(outputs.logits.reshape(-1).float(), labels.float(), reduction="none")
            loss = (losses * sample_weights).mean()
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(prediction):
        logits = prediction.predictions[0] if isinstance(prediction.predictions, tuple) else prediction.predictions
        return {key.lower(): value for key, value in rt.regression_metrics(
            prediction.label_ids.reshape(-1) * 5,
            np.clip(logits.reshape(-1), 0, 1) * 5).items() if value is not None}

    nli_config = AutoConfig.from_pretrained(NLI_MODEL, revision=nli_sha)
    assert nli_config.num_labels == 3, "Expected an NLI source checkpoint."

    def train_candidate(name, question_aware, use_hard_negatives, learning_rate):
        set_seed(SEED)
        destination = RUN_DIR / "candidates" / name
        destination.mkdir(parents=True, exist_ok=False)
        tokenizer = AutoTokenizer.from_pretrained(NLI_MODEL, revision=nli_sha)
        model = AutoModelForSequenceClassification.from_pretrained(
            NLI_MODEL, revision=nli_sha, num_labels=1, problem_type="regression",
            id2label={0: "score"}, label2id={"score": 0}, ignore_mismatched_sizes=True)
        with torch.no_grad():
            model.classifier.bias.fill_(float(train.label.mean()))
        train_dataset = PairDataset(train, tokenizer, question_aware, weights if use_hard_negatives else None)
        val_dataset = PairDataset(validation, tokenizer, question_aware)
        args = TrainingArguments(
            output_dir=str(destination / "checkpoints"),
            eval_strategy="epoch", save_strategy="epoch", logging_strategy="epoch",
            learning_rate=learning_rate, num_train_epochs=MAX_EPOCHS,
            per_device_train_batch_size=TRAIN_BATCH_SIZE, per_device_eval_batch_size=EVAL_BATCH_SIZE,
            gradient_accumulation_steps=GRADIENT_ACCUMULATION,
            warmup_ratio=0.1, weight_decay=0.01, max_grad_norm=1.0,
            fp16=torch.cuda.is_available(), bf16=False, gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            load_best_model_at_end=True, metric_for_best_model="rmse", greater_is_better=False,
            save_total_limit=1, save_only_model=True, report_to="none",
            remove_unused_columns=False, label_names=["labels"],
            dataloader_num_workers=0, seed=SEED, data_seed=SEED, optim="adamw_torch")
        trainer = WeightedRegressionTrainer(
            model=model, args=args, train_dataset=train_dataset, eval_dataset=val_dataset,
            processing_class=tokenizer, data_collator=PairCollator(tokenizer),
            compute_metrics=compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)])
        start = time.perf_counter()
        try:
            trainer.train()
        except torch.OutOfMemoryError as exc:
            raise RuntimeError("GPU OOM: lower TRAIN_BATCH_SIZE/EVAL_BATCH_SIZE, or MAX_LENGTH, then rerun in a fresh run directory.") from exc
        elapsed = time.perf_counter() - start
        model_dir = destination / "model"
        trainer.save_model(model_dir)
        tokenizer.save_pretrained(model_dir)
        pd.DataFrame(trainer.state.log_history).to_csv(destination / "history.csv", index=False)
        write_json(destination / "training_summary.json", {
            "name": name, "question_aware": question_aware, "hard_negatives": use_hard_negatives,
            "learning_rate": learning_rate, "training_seconds": elapsed,
            "best_checkpoint": trainer.state.best_model_checkpoint,
            "best_validation_rmse": trainer.state.best_metric,
            "source_nli_revision": nli_sha,
            "train_pairs_at_length_cap": sum(len(ids) == MAX_LENGTH for ids in train_dataset.encodings["input_ids"]),
            "parameter_count": sum(p.numel() for p in model.parameters())})
        trainer.model.to("cpu")
        del trainer, model, train_dataset, val_dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return model_dir, elapsed
""")
md("""
    ## 7. Jalankan ablation dan ukur latency
    Setiap run mulai dari checkpoint NLI yang sama; varian hard negatives tidak
    melanjutkan model tanpa hard negatives. Dengan begitu perbandingan memakai
    kondisi awal yang sama. Jangan memilih konfigurasi dari hasil test.

    Notebook menyimpan model tiap kandidat untuk pemeriksaan. Checkpoint hanya
    menyimpan model, tanpa optimizer; **resume training di tengah run tidak
    tersedia**. Unduh ZIP hasil sebelum runtime Colab berakhir.
""")
code("""
    ce_specs, ce_predictions, ce_timings = {}, {}, {}
    training_rows = []
    variants = [("nli_regression", False, False),
                ("nli_question", True, False),
                ("nli_question_hard", True, True)]
    for variant, question_aware, use_hard_negatives in variants:
        for learning_rate in LEARNING_RATES:
            name = f"{variant}_lr_{learning_rate:.0e}"
            print("\\nTraining:", name, flush=True)
            model_dir, elapsed = train_candidate(name, question_aware, use_hard_negatives, learning_rate)
            scorer = rt.CrossEncoderScorer(model_dir, TRAIN_DEVICE, question_aware, MAX_LENGTH)
            val_pred = scorer.predict(validation, batch_size=EVAL_BATCH_SIZE)
            ce_predictions[name] = val_pred
            ce_specs[name] = {"model_dir": str(model_dir), "question_aware": question_aware,
                              "hard_negatives": use_hard_negatives, "learning_rate": learning_rate}
            scorer.model.to(LATENCY_DEVICE)
            scorer.device = LATENCY_DEVICE
            single_timing = rt.benchmark(lambda frame: scorer.predict(frame, batch_size=1), probes)
            # Measure both models together instead of adding two separate p95 values.
            ensemble_timing = rt.benchmark(lambda frame: 0.5 * scorer.predict(frame, batch_size=1) +
                0.5 * rt.apply_calibration(minilm.similarities(frame), minilm_calibration), probes)
            ce_timings[name] = {"single": single_timing, "ensemble": ensemble_timing}
            training_rows.append({"name": name, "training_seconds": elapsed,
                                  "question_aware": question_aware, "hard_negatives": use_hard_negatives,
                                  "learning_rate": learning_rate,
                                  **rt.regression_metrics(validation.score_avg.to_numpy(), val_pred * 5),
                                  "p95_seconds": single_timing["p95_seconds"]})
            pd.DataFrame(training_rows).to_csv(RUN_DIR / "cross_encoder_validation.csv", index=False)
            np.save(RUN_DIR / f"validation_{name}.npy", val_pred)
            write_json(RUN_DIR / "candidate_specs.json", ce_specs)
            write_json(RUN_DIR / "candidate_latency.json", ce_timings)
            print(training_rows[-1], flush=True)
            del scorer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    display(pd.DataFrame(training_rows).sort_values("RMSE").round(4))
""")
md("""
    ## 8. Pilih satu model atau dua model — sebelum test
    Gabungan: `alpha × Cross-Encoder + (1-alpha) × MiniLM` pada skor 0–1.
    Alpha diuji pada grid 0.1–0.9 menggunakan validation; MiniLM memakai prediksi
    kalibrasi OOF. Tidak ada meta-regressor yang dilatih dari prediksi train yang
    sudah dihafal model. Reuse validation ini tetap dapat membuat estimasi optimis.

    Single model dalam toleransi RMSE 0.005 dipilih berdasarkan latency. Ensemble
    harus memenuhi batas p95 dan meningkatkan RMSE minimal 0.02 dari single model
    yang terpilih. Jika tidak ada single model memenuhi anggaran, sel berhenti agar
    anggarannya diubah secara eksplisit, bukan dilanggar diam-diam.
""")
code("""
    y_val = validation.score_avg.to_numpy()
    validation_predictions = {"minilm": minilm_val}
    selection_rows = [{"name": "minilm", "kind": "minilm", "ce_name": None, "ce_weight": 0.0,
                       "question_aware": False, "p95_seconds": minilm_latency["p95_seconds"],
                       **rt.regression_metrics(y_val, minilm_val * 5)}]
    for name, ce_val in ce_predictions.items():
        validation_predictions[name] = ce_val
        selection_rows.append({"name": name, "kind": "ce", "ce_name": name, "ce_weight": 1.0,
            "question_aware": ce_specs[name]["question_aware"],
            "p95_seconds": ce_timings[name]["single"]["p95_seconds"],
            **rt.regression_metrics(y_val, ce_val * 5)})
        for alpha in np.arange(1, 10) / 10:
            blend_name = f"{name}_blend_{alpha:.1f}"
            blend = alpha * ce_val + (1 - alpha) * minilm_val
            validation_predictions[blend_name] = blend
            selection_rows.append({"name": blend_name, "kind": "ensemble", "ce_name": name,
                "ce_weight": float(alpha), "question_aware": ce_specs[name]["question_aware"],
                "p95_seconds": ce_timings[name]["ensemble"]["p95_seconds"],
                **rt.regression_metrics(y_val, blend * 5)})
    selection_table = pd.DataFrame(selection_rows).sort_values("RMSE")
    selection_table.to_csv(RUN_DIR / "validation_selection.csv", index=False)
    display(selection_table.head(15).round(4))
    selected = rt.select_candidate(selection_rows, MAX_P95_SECONDS, ENSEMBLE_MIN_RMSE_GAIN, RMSE_TIE_TOLERANCE)
    selection_record = {"selected": selected, "max_p95_seconds": MAX_P95_SECONDS,
                        "ensemble_min_rmse_gain": ENSEMBLE_MIN_RMSE_GAIN,
                        "tie_rmse_tolerance": RMSE_TIE_TOLERANCE,
                        "latency_device": LATENCY_DEVICE, "cpu_threads": CPU_THREADS,
                        "selection_uses_test": False}
    write_json(RUN_DIR / "selection_locked_before_test.json", selection_record)
    print("LOCKED SELECTION:", selected)
    print("Mean baseline validation RMSE:", rt.regression_metrics(
        y_val, np.full(len(validation), train.score_avg.mean()))["RMSE"])
    if selected["RMSE"] >= rt.regression_metrics(y_val, np.full(len(validation), train.score_avg.mean()))["RMSE"]:
        print("Selected model has not beaten the constant training-mean baseline on validation. Inspect errors before deployment.")
    validation_export = validation[["row_id", "question_id", "score_avg"]].copy()
    validation_export["minilm_oof_score"] = minilm_val * 5
    validation_export["selected_score"] = validation_predictions[selected["name"]] * 5
    validation_export.to_csv(RUN_DIR / "validation_predictions.csv", index=False)
""")
md("""
    ## 9. Final test dan analisis error
    Hanya konfigurasi yang sudah dikunci dan baseline yang dihitung pada test.
    Sel ini tidak mengubah pilihan jika hasil test tidak sesuai harapan. Angka
    utama dihitung sebelum pembulatan pada skala 0–5. Subset closed-ended sangat
    kecil, sehingga metriknya harus dibaca bersama jumlah soal/jawabannya.
""")
code("""
    locked = json.loads((RUN_DIR / "selection_locked_before_test.json").read_text())["selected"]
    assert locked["name"] == selected["name"]
    test_minilm = rt.apply_calibration(minilm.similarities(test), minilm_calibration)
    selected_ce_test = None
    if selected["ce_weight"] > 0:
        selected_spec = ce_specs[selected["ce_name"]]
        test_ce = rt.CrossEncoderScorer(selected_spec["model_dir"], TRAIN_DEVICE,
                                       selected_spec["question_aware"], MAX_LENGTH)
        selected_ce_test = test_ce.predict(test, EVAL_BATCH_SIZE)
        del test_ce
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    test_selected = test_minilm if selected_ce_test is None else (
        selected["ce_weight"] * selected_ce_test + (1 - selected["ce_weight"]) * test_minilm)
    test_sets = {"minilm_baseline": test_minilm, "selected": test_selected}
    if selected_ce_test is not None:
        test_sets["selected_cross_encoder_only"] = selected_ce_test
    test_rows = []
    for model_name, predictions in test_sets.items():
        for subset in ["all", *sorted(test.subset.unique())]:
            mask = np.ones(len(test), dtype=bool) if subset == "all" else (test.subset == subset).to_numpy()
            test_rows.append({"model": model_name, "subset": subset, "answers": int(mask.sum()),
                              "questions": test.loc[mask, "question_id"].nunique(),
                              **rt.regression_metrics(test.loc[mask, "score_avg"].to_numpy(), predictions[mask] * 5)})
    test_metrics = pd.DataFrame(test_rows)
    test_metrics.to_csv(RUN_DIR / "test_metrics.csv", index=False)
    display(test_metrics.round(4))
    errors = test.copy()
    errors["predicted_score"] = test_selected * 5
    errors["error"] = errors.predicted_score - errors.score_avg
    errors["absolute_error"] = abs(errors.error)
    errors.to_csv(RUN_DIR / "test_predictions.csv", index=False)
    display(errors.nlargest(12, "error")[["question", "instructor_answer", "student_answer",
                                          "score_avg", "predicted_score", "error"]])
    display(errors.nlargest(12, "absolute_error")[["question", "student_answer", "score_avg",
                                                   "predicted_score", "error"]])
    errors["score_band"] = pd.cut(errors.score_avg, [0, 1, 2, 3, 4, 5], include_lowest=True)
    by_band = errors.groupby("score_band", observed=True).agg(
        answers=("error", "size"), MAE=("absolute_error", "mean"), Bias=("error", "mean"))
    by_band.to_csv(RUN_DIR / "test_errors_by_score_band.csv")
    display(by_band)
    plt.figure(figsize=(5, 5))
    plt.scatter(errors.score_avg, errors.predicted_score, alpha=0.35)
    plt.plot([0, 5], [0, 5], "k--")
    plt.xlabel("Human score")
    plt.ylabel("Predicted score")
    plt.title("Selected model — historical test")
    plt.show()
""")
md("""
    ## 10. Ekspor bundle model, konfigurasi, dan laporan
    Bundle hanya memuat bobot model yang dipakai saat inference. MiniLM tidak
    ikut dimuat jika alpha=1; Cross-Encoder tidak dimuat jika alpha=0.

    Format V3 berbeda dari folder MiniLM lama. Jangan langsung menunjuk API lama
    ke bundle ini. Gunakan `ASAGScorer` di bawah saat mengintegrasikan API berikutnya;
    API question-aware perlu field `question`. Output fungsi hanya `final_score`.
""")
code("""
    BUNDLE_DIR = RUN_DIR / "asag-v3-bundle"
    BUNDLE_DIR.mkdir(exist_ok=False)
    if selected["ce_weight"] > 0:
        shutil.copytree(ce_specs[selected["ce_name"]]["model_dir"], BUNDLE_DIR / "cross_encoder")
    if selected["ce_weight"] < 1:
        shutil.copytree(minilm_saved, BUNDLE_DIR / "minilm")
    scoring_config = {"schema_version": 3, "output": "final_score", "training_score_max": 5,
                      "ce_weight": selected["ce_weight"], "question_aware": selected["question_aware"],
                      "max_length": MAX_LENGTH, "minilm_max_length": 256,
                      "minilm_calibration": minilm_calibration if selected["ce_weight"] < 1 else None,
                      "cleaning": "double HTML unescape, strip tags, NFKC, collapse whitespace",
                      "default_round_step": 0.0, "selected_name": selected["name"]}
    write_json(BUNDLE_DIR / "scoring_config.json", scoring_config)
    shutil.copy2(Path(rt.__file__), BUNDLE_DIR / "asag_v3_runtime.py")
    (BUNDLE_DIR / "requirements-inference.txt").write_text(
        "torch>=2.2\\ntransformers==4.55.4\\nnumpy>=1.26\\npandas>=2.1\\nsentencepiece>=0.2,<0.3\\nprotobuf>=4.25,<6\\n",
        encoding="utf-8")
    experiment_config = {
        "dataset": DATASET_REPO, "dataset_revision": dataset_sha,
        "nli_model": NLI_MODEL, "nli_revision": nli_sha, "minilm": minilm_provenance,
        "seed": SEED, "learning_rates": LEARNING_RATES, "max_epochs": MAX_EPOCHS,
        "train_batch_size": TRAIN_BATCH_SIZE, "eval_batch_size": EVAL_BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION, "max_length": MAX_LENGTH,
        "hard_negatives": {"max_score": HARD_NEGATIVE_MAX_SCORE, "top_fraction": HARD_NEGATIVE_TOP_FRACTION,
                           "multiplier": HARD_NEGATIVE_MULTIPLIER, "max_fraction": HARD_NEGATIVE_MAX_FRACTION,
                           "mined_count": len(mined), "source": "human-labeled training rows only"},
        "train_device": TRAIN_DEVICE, "latency_device": LATENCY_DEVICE, "cpu_threads": CPU_THREADS,
        "latency_samples": len(probes), "platform": platform.platform(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__, "numpy": np.__version__, "pandas": pd.__version__},
        "evaluation_status": "historical test; validation reused for development; no new independent holdout"}
    write_json(RUN_DIR / "experiment_config.json", experiment_config)
    write_json(RUN_DIR / "minilm_latency.json", minilm_latency)
    report_dir = BUNDLE_DIR / "reports"
    report_dir.mkdir()
    for path in sorted(RUN_DIR.iterdir()):
        if path.is_file() and path.suffix in {".csv", ".json", ".npz"}:
            shutil.copy2(path, report_dir / path.name)
    (BUNDLE_DIR / "README.md").write_text(
        "# ASAG V3 bundle\\n\\nInstall requirements-inference.txt, then use:\\n\\n"
        "```python\\nfrom asag_v3_runtime import ASAGScorer\\n"
        "scorer = ASAGScorer('.', device='cpu')\\n"
        "result = scorer.grade(question='What is recursion?', "
        "reference_answer='A function calling itself.', "
        "student_answer='A function invokes itself.', max_score=5)\\nprint(result)\\n```\\n\\n"
        "Inputs are English. Only final_score is returned. A long-lived scorer loads models once.\\n"
        "This bundle uses V3 configuration and cannot be loaded by the old MiniLM-only API directly.\\n"
        "Validation selected the model; reports contain historical test results, not a new holdout.\\n\\n"
        "Data: nkazi/MohlerASAG, CC BY 4.0. Cite Mohler, Bunescu, and Mihalcea (2011), "
        "https://aclanthology.org/P11-1076/ and https://huggingface.co/datasets/nkazi/MohlerASAG .\\n",
        encoding="utf-8")
    print("Exported bundle:", BUNDLE_DIR)
""")
md("""
    ## 11. Verifikasi reload, demo skor, dan download ZIP
    Reload harus mereproduksi prediksi test dalam toleransi float. Verifikasi ini
    memeriksa ekspor, bukan memilih model dari test. Demo tambahan tidak memiliki
    label manusia, jadi hasilnya bukan bukti akurasi.
""")
code("""
    # Release the development baseline before loading the exported component(s).
    del minilm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    reloaded = rt.ASAGScorer(BUNDLE_DIR, device=TRAIN_DEVICE)
    check_count = min(8, len(test))
    reproduced = reloaded.predict_normalized(test.iloc[:check_count])
    np.testing.assert_allclose(reproduced, test_selected[:check_count], atol=1e-4, rtol=1e-4)
    print("Reload verification passed.")
    print(reloaded.grade(
        question="What is recursion?",
        reference_answer="Recursion is when a function calls itself to solve a problem.",
        student_answer="A function invokes itself, usually with a smaller input.", max_score=5))
    print(reloaded.grade(
        question="What is recursion?",
        reference_answer="Recursion is when a function calls itself to solve a problem.",
        student_answer="Recursion means a function must never call itself.", max_score=5))
    write_json(BUNDLE_DIR / "reports" / "export_verification.json",
               {"passed": True, "checked_rows": check_count, "absolute_tolerance": 1e-4})
    zip_path = shutil.make_archive(str(RUN_DIR / "asag-v3-bundle"), "zip", root_dir=BUNDLE_DIR.parent,
                                   base_dir=BUNDLE_DIR.name)
    print("Download:", zip_path)
    print("Bundle size (MB):", round(Path(zip_path).stat().st_size / 1_000_000, 1))
    if IN_COLAB and AUTO_DOWNLOAD:
        files.download(zip_path)
""")
md("""
    ## Referensi dan langkah setelah Colab
    - [MohlerASAG dataset](https://huggingface.co/datasets/nkazi/MohlerASAG), CC BY 4.0.
    - [Mohler, Bunescu, Mihalcea (2011)](https://aclanthology.org/P11-1076/).
    - [MiniLM model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
    - [NLI DeBERTa-v3-small](https://huggingface.co/cross-encoder/nli-deberta-v3-small).
    - [Transformers Trainer 4.55.4](https://huggingface.co/docs/transformers/v4.55.4/en/main_classes/trainer).

    Setelah training: simpan ZIP, baca `reports/test_metrics.csv`,
    `validation_selection.csv`, `hard_negatives_train.csv`, dan prediksi error.
    Integrasi aplikasi memakai modul bundle dan input pertanyaan, lalu benchmark
    ulang pada hardware server. Jangan menjanjikan akurasi/latency dari konfigurasi
    saja. Optimasi seperti quantization/distillation adalah eksperimen lanjutan
    yang memerlukan pemeriksaan akurasi ulang, bukan bagian otomatis notebook ini.
""")


def main():
    notebook = {"cells": CELLS, "metadata": {
        "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"}},
        "nbformat": 4, "nbformat_minor": 5}
    target = ROOT / "ASAG_NLI_QuestionAware_v3.ipynb"
    target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {target.name}: {len(CELLS)} cells")


if __name__ == "__main__":
    main()
