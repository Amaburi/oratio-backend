# Oratio Backend · 0.4.0

Layanan inferensi lokal untuk satu laptop. Frontend dan Supabase tetap terpisah. Kontrak WebSocket v1 dapat diuji tanpa model. Server tidak menyimpan berkas audio, identitas akun, atau laporan. Jangan mengekspos port ke internet. Belum ada autentikasi layanan atau TLS.

## Coba tanpa bobot

Gunakan Python 3.11 atau 3.12 di folder repo.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
sh run.sh
```

Di terminal lain, dari repo yang sama, jalankan `.venv/bin/python probe.py`. Hasil yang diharapkan adalah `0 low_signal` lalu `1 model_unavailable`. GET http://127.0.0.1:8000/health melaporkan ready=false. Probe memakai nada sintetis, hanya menguji jalur komunikasi. Hentikan server dengan Ctrl+C sebelum berganti mode.

## Memakai hasil pelatihan

Gunakan salinan environment eksperimen yang kompatibel jika tersedia. Resolusi versi baru dapat mengubah keluaran. Catat versi Torch dan Transformers yang dipakai. Paket requirements-h1 melengkapi kebutuhan server. Untuk parity, gunakan juga dependensi skrip eksperimen lama. Jangan jalankan kode atau checkpoint yang tidak dipercaya.

```bash
source .venv/bin/activate
python -m pip install -r requirements-h1.txt
TA="$HOME/Documents/TA"
export H1_CHECKPOINT="$TA/inesco_HuBERT/H1_42.pt"
test -s "$H1_CHECKPOINT" || echo "Periksa lokasi checkpoint"
export PYTORCH_ENABLE_MPS_FALLBACK=1
python parity.py "$TA" && sh run.sh
```

- Pastikan file Drive benar-benar tersedia lokal. Jika cache kosong, tetapkan HUBERT_DIR ke folder berisi config.json dan pytorch_model.bin asli. Alternatif untuk menyiapkan cache sekali saat online, jalankan perintah di bawah ini. Server hanya memuat sumber lokal. DEVICE otomatis mps atau cpu. Gunakan DEVICE=cpu untuk pembanding.
- Perintah parity memerlukan Uji_Final_INESCO, data praproses, audit dan berkas pendukung eksperimen pada struktur TA asli. Server sendiri hanya membutuhkan checkpoint dan encoder. Hasil parity memakai 90 segmen fyat dari ukur.inputs. Bandingkan masukan float asli dan PCM yang disamakan agar dampak kuantisasi terlihat. Batas teknis awal untuk PCM sama adalah selisih probabilitas maksimum 0,0001 dan kesepakatan kelas 100%. Selidiki selisih sebelum mengubah toleransi.
- Model dimuat sekali. Periksa ready=true dan jalankan probe lagi sampai status kedua ok. Bobot rusak, metadata berbeda atau cache tidak cocok menghentikan startup. Jangan memakai hasil nada sintetis untuk menilai emosi.

```bash
python -c "from huggingface_hub import hf_hub_download as get; from app.h1 import FILES,REV; [get('facebook/hubert-base-ls960',n,revision=REV) for n in FILES]"
```

## Protokol v1

Hubungkan ke ws://127.0.0.1:8000/v1/ser. Origin bawaan http://localhost:3000, http://localhost:5173 dan http://127.0.0.1:5173. Untuk origin lain atur ORATIO_ORIGINS dipisah koma. Klien lokal tanpa Origin diizinkan. Satu koneksi untuk satu giliran mahasiswa. Setiap pesan teks JSON diikuti satu pesan biner 80.000 byte PCM signed little-endian 16 bit mono 16 kHz tanpa header WAV.

```json
{"session_id":"s1","turn_id":"presentasi1","seq":0,"record_start_ms":500,"chunk_ready_ms":3000,"student_speaking":true,"speech_ok":true}
```

1. Klien meresample, membentuk 40.000 sampel pertama lalu menambahkan 20.000 sampel per langkah. Pakai jam monotonic klien untuk kedua timestamp. Rentang akuisisi yang diterima 2490–3000 ms. ID acak tanpa email. Kombinasi session_id, turn_id, seq unik. Nomor dimulai 0 dan naik walau ada jendela yang dibuang.
2. student_speaking menandai giliran mahasiswa. speech_ok memerlukan verifikasi ujaran dari klien. Bila ragu gunakan false. Meter energi saja tidak membedakan percakapan dan derau. Gerbang server memeriksa simpangan baku dan clipping saja. Nilai awal 0,001 dan 1% perlu pilot.
3. Izinkan satu permintaan aktif per koneksi. Bila sibuk buang jendela baru, jangan antre. Tutup koneksi dan kosongkan buffer saat jeda, penguji berbicara, atau giliran berganti. Pakai ID giliran baru saat lanjut. Tolak balasan telat di klien. Batas tunggu metadata 60 detik dan audio 5 detik. Frame cacat menutup koneksi.
4. Balasan menggemakan metadata, status dan server_ms. Hanya ok menyertakan probabilities dengan kunci anger, happiness, sadness, negative_score, feature_ms dan inference_ms. Status lain adalah not_student, speech_unverified, low_signal, clipping, stale, busy, model_unavailable atau inference_failed. Lewati skor dan putus rangkaian konsistensi pada semua kondisi itu. Sesi UI tetap dapat berjalan.
5. Server mengecek urutan di dalam koneksi. Frontend bertanggung jawab atas validitas giliran, jeda dan penayangan. Pertahankan v1 untuk perubahan bobot yang kompatibel. Gunakan rute versi baru bila format atau makna kontrak berubah.

Lihat [pemetaan Bab 3](RESEARCH.md) untuk status bukti dan batas klaim.
