# Training ASAG di Google Colab

Notebook terbaru: **[ASAG_NLI_QuestionAware_v3.ipynb](ASAG_NLI_QuestionAware_v3.ipynb)**.
Output akhirnya hanya skor. Data tetap MohlerASAG berbahasa Inggris; hard negatives
berasal dari jawaban asli yang sudah diberi nilai manusia.

## Menjalankan V3

1. Buka [Google Colab](https://colab.research.google.com/) → **File → Upload notebook**
   dan pilih `ASAG_NLI_QuestionAware_v3.ipynb`.
2. Pilih **Runtime → Change runtime type → GPU**, misalnya T4.
3. Jalankan sel berurutan atau **Run all**. Notebook mandiri: helper Python sudah
   tertanam dan tidak perlu diunggah terpisah. Torch bawaan Colab dipertahankan.
4. Simpan ZIP `asag-v3-bundle.zip` yang diunduh pada sel terakhir. Unduh sebelum
   session Colab berakhir; hasil disimpan di disk runtime, bukan otomatis di Drive.

Untuk membandingkan model MiniLM fine-tuned yang ada di project, upload ZIP folder
`models/minilm-asag-finetuned` lewat panel Files dan isi `MINILM_ZIP` di konfigurasi.
Alternatifnya isi `MINILM_LOCAL_DIR` dengan lokasi folder model lengkap. Tanpa model
lokal, V3 tetap berjalan dengan `sentence-transformers/all-MiniLM-L6-v2` pretrained;
provenance baseline dicatat sehingga hasilnya tidak disalahartikan sebagai pengujian
checkpoint fine-tuned lama.

## Alur eksperimen

1. Unduh revisi dataset yang dipatok, periksa label 0–5, bersihkan teks, dan split
   berdasarkan soal dengan prosedur V2. Exact duplicates dihapus; konflik label
   dipertahankan dan dilaporkan.
2. Hitung cosine MiniLM. Bandingkan clipping dengan isotonic calibration memakai
   prediksi validation out-of-fold berdasarkan soal. Full-validation calibrator
   hanya dipakai pada test dan ekspor.
3. Cari jawaban train bernilai rendah tetapi similarity tinggi dalam kelompok
   soalnya. Tambahkan bobot loss yang dibatasi; nilai asli tetap dipakai. Tidak ada
   jawaban sintetis, relabel otomatis menjadi nol, atau mining dari validation/test.
4. Fine-tune `cross-encoder/nli-deberta-v3-small` menjadi regresi satu nilai untuk
   tiga varian: tanpa soal, dengan soal, dengan soal + hard negatives. Head NLI
   tiga kelas diganti, sehingga outputnya menjadi skor, bukan probabilitas NLI.
5. Bandingkan kandidat dan gabungan skor MiniLM/Cross-Encoder pada validation.
   Catat latency batch-one, lalu kunci pilihan sebelum evaluasi test.
6. Evaluasi konfigurasi terpilih dan baseline pada test; ekspor komponen yang
   diperlukan saja. Reload bundle untuk memeriksa reproduksi prediksi.

Default menjalankan tiga varian × dua learning rate, maksimal delapan epoch per
run dengan early stopping. Tidak ada estimasi waktu/akurasi yang dijanjikan sebelum
training. `TRAIN_BATCH_SIZE`, `MAX_LENGTH`, dan grid dapat diatur jika GPU terbatas.
Checkpoint hanya menyimpan model agar hemat disk; resume optimizer di tengah run
tidak tersedia.

## Akurasi dan kecepatan

Metrik utama adalah RMSE pada skala 0–5; MAE, Pearson, Spearman, bias, dan error
per subset/band skor juga disimpan. Angka dihitung sebelum pembulatan.

Default batas p95 adalah **2 detik** untuk model hangat, batch-one, CPU Colab dengan
dua thread. Nilai ini anggaran awal yang bisa diubah melalui `MAX_P95_SECONDS`,
bukan jaminan latency server. Pengukuran memasukkan tokenization dan scoring,
tetapi tidak mencakup cold start, network, concurrency, atau overhead API. Ensemble
diukur dengan kedua model berjalan bersama; p95 dua model tidak sekadar dijumlahkan.
Ukur ulang pada hardware deployment.

Ensemble dipilih hanya jika memenuhi anggaran dan memperbaiki validation RMSE
minimal **0.02 poin** (`ENSEMBLE_MIN_RMSE_GAIN`) dari single model yang terpilih.
Jika tidak ada single model memenuhi anggaran, seleksi berhenti agar konfigurasi
diperiksa. Validation dipakai ulang untuk checkpoint dan pemilihan konfigurasi;
hasilnya estimasi development. Test V2 sudah pernah diperiksa, sehingga evaluasi
V3 pada split itu adalah perbandingan historis, bukan holdout independen baru.
Subset closed-ended memiliki sangat sedikit soal.

## Hasil dan cara memakainya

ZIP memuat:

| File/folder | Isi |
|---|---|
| `cross_encoder/` | Checkpoint regresi terpilih, jika diperlukan |
| `minilm/` | Encoder MiniLM, jika diperlukan |
| `scoring_config.json` | Bobot gabungan, format input, dan kalibrasi |
| `asag_v3_runtime.py` | Kode pembersihan teks dan inference yang sama dengan notebook |
| `requirements-inference.txt` | Dependensi inference |
| `reports/` | Konfigurasi, provenance, split, hard negatives, metrik, latency, prediksi, dan verifikasi |

Contoh dari folder bundle yang sudah diekstrak:

```python
from asag_v3_runtime import ASAGScorer

scorer = ASAGScorer(".", device="cpu")  # Load once, reuse for subsequent requests.
result = scorer.grade(
    question="What is recursion?",
    reference_answer="A function that calls itself.",
    student_answer="A function invokes itself.",
    max_score=5,
)
print(result)  # {"final_score": ...}
```

`round_step=0` menghasilkan skor kontinu; `round_step=0.5` mengaktifkan pembulatan
setengah poin. Skor selalu dibatasi pada 0 sampai `max_score`.

Bundle V3 memakai format baru dan **belum bisa dimuat oleh API MiniLM lama secara
langsung**. Integrasi berikutnya menggunakan `ASAGScorer`, menambah input `question`,
dan mengembalikan `final_score`. Notebook ini tidak mengganti API/model aktif.

## Sumber notebook dan pemeriksaan lokal

`asag_v3_runtime.py` adalah sumber helper. `build_asag_v3_notebook.py` membangun
notebook mandiri dan menyertakan salinan helper tersebut di dalam sel `%%writefile`.
Setelah mengubah sumber, regenerasi dan periksa dengan:

```powershell
python notebooks/build_asag_v3_notebook.py
python -m unittest discover -s notebooks/tests -v
```

Pemeriksaan lokal menguji split, kalibrasi tanpa overlap soal, mining/bobot, seleksi
latency, batas skor, schema notebook, dan sintaks sel. Training GPU dan verifikasi
bobot ekspor dijalankan oleh notebook di Colab.

Pemeriksaan end-to-end tambahan tersedia di `tests/smoke_asag_v3_training.py` untuk
environment Torch yang berfungsi dengan Transformers/Accelerate versi notebook.
Script ini memakai checkpoint NLI kecil dengan bobot acak, data buatan, dan MiniLM
lokal untuk memeriksa eksekusi training sampai ekspor ZIP. Hasilnya memverifikasi
alur program, bukan akurasi MohlerASAG atau perilaku GPU Colab.

Verifikasi saat pembuatan V3: 18 pemeriksaan offline lulus; pemeriksaan dataset
asli menghasilkan 1.624 train, 347 validation, dan 378 test. Smoke test dengan
Transformers 4.55.4/Accelerate 1.10.1 juga berhasil menjalankan tiga varian training
CPU, seleksi, evaluasi, ekspor, reload prediksi, dan pembuatan ZIP. Training penuh
checkpoint NLI pada GPU Colab belum dijalankan, sehingga belum ada klaim peningkatan
akurasi atau latency deployment. Notebook memakai PyTorch saja untuk menghindari
bentrok TensorFlow/Keras opsional saat mengimpor Trainer.

## Notebook terdahulu

- [V1](ASAG_MiniLM_Finetuning_v1.ipynb): eksperimen awal MiniLM.
- [V2](ASAG_MiniLM_Finetuning_v2.ipynb): grid fine-tuning MiniLM dan pemilihan
  kalibrasi berbasis validation. Model aktif project masih berasal dari alur ini.
- [Tautan Colab lama](https://colab.research.google.com/drive/1wthxqeWDbfksbwAqvex4XX08xtftQuso?usp=sharing)
  disimpan sebagai referensi; tautan tersebut tidak otomatis berisi V3 lokal ini.

Data: [nkazi/MohlerASAG](https://huggingface.co/datasets/nkazi/MohlerASAG), CC BY 4.0.
Jika menggunakan dataset, kutip [Mohler, Bunescu, dan Mihalcea (2011)](https://aclanthology.org/P11-1076/).
