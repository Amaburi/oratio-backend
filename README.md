# Oratio Backend · 0.8.3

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
TA="$HOME/Documents/TA/data_training"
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

## Dialog opsional v0.8
Buka aplikasi Ollama lokal. Aktifkan environment backend, jalankan `sh setup-dialogue.sh` satu kali saat online lalu `python check-dialogue.py`. Pemeriksaan memuat Whisper dan meminta satu pertanyaan contoh ke Ollama. Bila berhasil, jalankan backend seperti biasa dengan checkpoint H1. Skrip setup mengunduh model dan dependensi, tanpa mengirim audio. Gunakan satu worker di loopback. Jangan aktifkan pencatatan isi permintaan.

- POST /v1/transcribe menerima PCM16 little-endian mono 16 kHz mentah 0,5–120 detik. Whisper small CPU int8 memakai cache lokal dan VAD. Audio tidak ditulis ke disk oleh layanan.
- POST /v1/follow-up menerima judul, kutipan, pertanyaan dan jawaban yang telah ditinjau. Model lokal qwen2.5:3b diminta mengutip 2–10 kata dari jawaban dalam satu pertanyaan. Pemeriksaan ini tidak menjamin kebenaran akademik. Kode 502 berarti kutipan atau format belum sesuai.
- Browser harus memakai origin yang diizinkan. STT dan LLM berbagi satu slot terpisah dari SER. Kode 429 menandakan layanan masih sibuk. Membatalkan di browser menghentikan penggunaan hasil, komputasi lokal mungkin masih berlangsung. Waktu stt_ms dan llm_ms mengukur proses layanan termasuk pemuatan awal, tanpa waktu jaringan browser, waktu berpikir dan koreksi mahasiswa.

## Ujian adaptif v0.8.3
POST /v1/examine menerima kutipan slide kandidat, konteks naskah dan riwayat singkat dari frontend v0.8.3 dengan origin yang sama seperti /v1/transcribe. Tidak ada sesi tersimpan di server. Ollama lokal qwen2.5:3b memilih ask, probe atau finish. Pertanyaan wajib memuat frasa dari sumber yang dipilih. Pemeriksaan sumber dan format tidak menilai kebenaran ilmiah. Jika model gagal validasi, backend mencoba satu kali lagi. Frontend membatasi waktu tunggu 25 detik, sehingga pada perangkat lambat permintaan bisa beralih ke cadangan sebelum backend selesai. Tidak ada paket Python tambahan dari v0.8.

## v0.9.0
Jalankan `sh run-ser.sh` untuk mode HuBERT. Lokasi bawaan adalah
`~/Documents/TA/data_training/inesco_HuBERT/H1_42.pt`. Variabel H1_CHECKPOINT
dapat mengganti lokasi. Cache HuBERT lokal tetap diperlukan. Satu jendela sintetis
memeriksa inferensi saat startup sebelum /health siap. Tidak dihitung dalam hasil.
Gunakan `sh run.sh` tanpa H1_CHECKPOINT untuk mode tanpa model.

### Hotfix 0.9.1.1
GET /v1/ollama memeriksa daftar model lokal dari origin frontend yang diizinkan.
POST /v1/examine dan /v1/follow-up membedakan timeout (504), keluaran gagal
validasi (502), dan koneksi atau model tidak tersedia (503 dengan detail).
Waktu server mencakup semua percobaan. Untuk /v1/examine, load_ms, prompt_eval_ms
dan eval_ms menjumlahkan durasi yang dilaporkan Ollama pada respons yang diterima.
Model dipertahankan selama 15 menit setelah panggilan untuk mengurangi pemuatan ulang.

### 0.9.1.2 · Bank pertanyaan
Untuk klien adaptive, /v1/examine memakai satu permintaan per giliran. Tanpa riwayat,
anggaran awal 45 detik berjalan saat presentasi. Setiap kartu diperiksa terpisah.
Setelah ada riwayat, batas keputusan 5 detik di luar waktu Whisper. Ini batas tunggu,
bukan jaminan kecepatan. Field rejections menyimpan kode validasi tanpa isi materi.
Pemeriksaan tumpang tindih istilah bersifat heuristik dan tidak memverifikasi kebenaran klaim.

Default qwen2.5:3b. Jika pengguna memilih Kimi pada sesi materi, cloud=true memilih
kimi-k2.6:cloud melalui Ollama di 127.0.0.1:11434. Konten teks permintaan diteruskan
ke cloud. GET /v1/ollama?cloud=true memeriksa ketersediaan nama model saja.
Login dan kuota penyedia tetap diperlukan. Jangan aktifkan cloud untuk materi yang
tidak boleh dikirim keluar. Backend tetap harus dijalankan di loopback.

### Benchmark Qwen lokal
Dari repo backend, biarkan Ollama hidup dan hentikan server Oratio agar tidak ada
beban ganda. Jalankan `.venv/bin/python benchmark.py` untuk tiga putaran
atau tambahkan `--rounds 1` untuk pemeriksaan singkat. Jalankan
`.venv/bin/python benchmark.py --stress` untuk mengulang baseline lalu menjalankan
beban paralel HuBERT dan Whisper. Mode kedua memerlukan macOS dengan suara
sistem terpasang, bobot lokal, dependensi kedua model dan H1_CHECKPOINT
(lokasi bawaan sama dengan run-ser.sh). Audio sintetis dari say hanya dipakai
untuk beban komputasi, bukan untuk mengukur akurasi transkripsi atau emosi.
Periode target HuBERT 1,25 detik dan Whisper 6 detik. Ini uji beban, bukan
replikasi waktu pemakaian aplikasi. Tidak mengunduh model atau memakai cloud.

Setiap eksekusi membuat file oratio-benchmark-{solo|stress}-0913-{waktu}.json
dan memperbaruinya setelah tiap permintaan.
Bandingkan median waktu, jumlah usable, rejections, load_ms dan tindakan.
Plan memakai lima potongan slide ERP contoh. Dua tes keputusan terpisah memakai
bank kontrol yang sama, bukan hasil plan, agar kegagalan plan tidak menutupi
performa keputusan. Pemeriksaan memakai validator backend tanpa fallback.
Lima detik adalah batas keputusan aplikasi. Skrip sengaja menunggu lebih lama
agar jawaban valid yang telat dapat dibedakan dari penolakan. Batas HTTP 40
detik dan batas keseluruhan per percobaan 45 detik. Pengamatan pertama bisa
mencakup pemuatan awal. P95 tiga putaran hanya nilai maksimum. rss_mib merupakan
sampel RSS setelah tiap permintaan, bukan puncak penggunaan memori atau ukuran
memori GPU. Beban paralel dijalankan setelah solo, sehingga cache mungkin lebih
hangat. Gunakan beberapa pengulangan untuk interpretasi.

Tinjau tiap pertanyaan dengan membaca sumber yang dirujuk. Periksa apakah
premisnya didukung materi, apakah menguji risiko spesifik dan apakah menanggapi
jawaban terakhir tanpa mengulang hal yang sudah dijelaskan. Catat masing-masing
sebagai ya atau tidak. Pertanyaan yang lulus validator belum tentu relevan.
Bandingkan vague dan specific. Jawaban samar seharusnya mengundang pendalaman,
jawaban spesifik bisa diikuti uji kasus gagal yang baru atau topik berikutnya.

### 0.9.1.3 · Sumber dan percakapan adaptif
Klien 0.9.1.2 tetap kompatibel. Backend mengurutkan kandidat slide dengan
kecocokan istilah berbobot frekuensi, mengurangi topik yang sudah dibahas,
lalu memilih hingga lima sumber berbeda untuk bank awal. Model hanya menulis
teks pertanyaan bank. Backend mengikatnya ke satu sumber dengan tumpang tindih
istilah tertinggi. Pertanyaan ambigu, tanpa dukungan, atau berulang ditolak
per kartu. Pemeriksaan ini heuristik dan masih perlu tinjauan manusia.

Saat menjawab, model diberi pertanyaan, jawaban, cuplikan materi, ringkasan
riwayat dan satu topik berikut. Pilihan tindakan dibatasi sesuai giliran.
Pendalaman memakai sumber aktif dan harus menyebut istilah jawaban. Saat
berpindah, backend memilih pertanyaan tersimpan yang lolos pemeriksaan atau
memvalidasi teks baru terhadap topik terpilih. Tidak ada perubahan HuBERT.
Memori terbatas pada riwayat yang dikirim frontend (maksimal lima giliran).
Log paired pada benchmark menunjukkan ukuran bank, jumlah pasangan tepat
waktu, pendalaman jawaban samar, perubahan tindakan dan pertanyaan identik.
Perbedaan tindakan sendiri tidak membuktikan kualitas dialog.

### Perbandingan tiga model lokal
Hentikan server Oratio, tutup aplikasi lain yang memakai Ollama dan biarkan
Ollama aktif. Jalankan `.venv/bin/python compare_models.py --stress --pull`
dari repo backend. --pull mengunduh model yang belum tersedia. Tanpa flag itu
pengujian berhenti jika ada model yang belum terpasang. Pengujian memakai
qwen2.5:3b, qwen3:4b (think=false), gemma3:4b secara berurutan.
Tiap model dimuat sebelum pengukuran dan dilepas dari memori sesudahnya.
Setiap proses memakai contoh ERP dan batas waktu benchmark yang sama.
Pengaturan aplikasi tidak berubah. Bandingkan valid_in_time, paired dan isi
pertanyaan pada models di oratio-comparison-*.json. Urutan tetap, cache,
suhu perangkat dan variasi sampling dapat mempengaruhi hasil.

### Dialog adaptif 0.9.1.4

Jalankan `python benchmark.py --stress` untuk membandingkan respons terhadap jawaban samar dan spesifik. Untuk menguji materi sendiri, jalankan `python benchmark_ppt.py "/lokasi/slide.pptx"` dengan Ollama lokal dan qwen2.5:3b. Setiap kelompok hingga lima slide teks menghasilkan satu percobaan pembuka. Bila berhasil, skrip menguji satu jawaban samar sintetis. Gambar tidak dibaca. JSON oratio-ppt-*.json dapat berisi istilah dari materi. Simpan secara privat.

Periksa action=probe dan relevansi isi pertanyaan. Uji backend ini tidak menghitung cadangan antarmuka sebagai keberhasilan model. Pada sesi web, used=rule_probe menandai pendalaman dari aturan setelah kegagalan layanan atau validasi.

### Oratio 0.9.3

Di virtualenv backend yang sudah menjalankan HuBERT, jalankan `python -m pip install pypdf sentencepiece` lalu `python prepare_rag.py` untuk mengambil bobot intfloat/multilingual-e5-small satu kali. Restart backend. Tanpa E5, pencarian lokal menggunakan BM25. Aplikasi memakai hingga 16 cuplikan naskah per giliran lokal. Model embedding berjalan di CPU. Mode cloud tidak menerima kumpulan cuplikan tambahan.

Jalankan `python benchmark_ppt.py "slide.pptx" "laporan.pdf"` untuk membandingkan none, bm25, hybrid dengan Qwen lokal. Tanpa PDF hanya baseline dijalankan. Tanpa E5 mode hybrid dilewati. Bandingkan requested dengan retrieval sebelum menghitung hasil. evidence_pages adalah halaman yang ditemukan, bukan verifikasi kebenaran. File JSON berisi pertanyaan dan mungkin memuat materi pribadi.

Benchmark memakai seleksi awal BM25 pada PDF teks hingga 300 halaman. Web memakai seleksi awal berbasis kata dari pembaca PDF browser. Pertanyaan pembuka pertama yang valid per kelompok digunakan kembali untuk pendalaman. Pisahkan control_* dari ppt. action_matches mengukur kecocokan tindakan pada skenario buatan. Sinyal konflik penomoran ERP dan jawaban samar memakai heuristik, sehingga hasil kontrol tidak membuktikan kemampuan generalisasi. Periksa relevansi pertanyaan secara manual.

### Oratio 0.9.4

Mode lokal auto menggunakan hybrid untuk pembukaan dan BM25 untuk pendalaman. Vektor dokumen dipisah berdasarkan ID sesi, maksimum 512 entri per proses, kedaluwarsa setelah 15 menit dan dibersihkan saat akses berikutnya. Teks tidak masuk cache. Sinyal konflik membandingkan negasi dan sebagian nilai numerik pada topik yang beririsan. Sinyal ini hanya memicu klarifikasi.

Jalankan `python benchmark_ppt.py slide.pptx laporan.pdf --rounds 2`. Dengan E5 tersedia, mode none, bm25, hybrid dan auto dijalankan dalam urutan bergilir. Pendalaman memakai pertanyaan pertama yang lolos per kelompok untuk seluruh mode, termasuk mode yang gagal membuat pembuka. Jika semua pembuka gagal, kelompok tersebut tidak diuji untuk pendalaman pada putaran itu. Periksa requested, retrieval, round, input_question dan status sebelum membandingkan. Kontrol ERP memakai jawaban sintetis. Kualitas pertanyaan tetap memerlukan penilaian manusia.

### Oratio 0.9.5

Kebijakan dialog menggabungkan kecocokan topik dengan tanda mekanisme, bukti, dan konflik. Ini heuristik, bukan penilaian kebenaran. advance memilih kartu tervalidasi tanpa generasi bila tersedia, atau meminta satu pertanyaan baru. Jika topik habis, sesi dapat ditutup. probe meminta klarifikasi, review membiarkan model menilai jawaban parsial. Riwayat backend terbatas pada lima giliran terakhir.

Jalankan benchmark PPT seperti versi sebelumnya. Pisahkan ppt, control_* (ERP) dan transfer_* (contoh SER sintetis tanpa laporan). Periksa policy_reason, decision_origin, attempts serta action_matches. Origin prepared dan policy tidak mengukur kemampuan generasi Qwen. Kecocokan tindakan tidak menjamin kualitas pertanyaan. Bandingkan juga terhadap strategi yang selalu memilih probe.

### Oratio 0.9.6

Perencanaan awal meminta hingga dua alternatif tambahan dalam satu panggilan. Kandidat valid diberi skor heuristik relevansi (0–4), kedalaman (0–4), dan kejelasan (0–2). Skor untuk pengurutan internal, bukan nilai mutu manusia. Pertanyaan terbaik tiap sumber masuk bank utama. Alternatif yang memperkenalkan sudut uji baru dapat menjadi cadangan pendalaman lokal setelah pemeriksaan ulang terhadap jawaban dan riwayat. Cadangan ini hanya berlaku saat bukti kurang dan generasi gagal.

Jalankan benchmark PPT seperti sebelumnya. Bandingkan direct_model_success, used_reserve, generation_failure dan status akhir secara terpisah. Cadangan hanya berasal dari mode, kelompok slide dan putaran yang sama. Periksa waktu perencanaan dan relevansi secara manual.

### Oratio 0.9.7

Jalankan `python benchmark_ppt.py slide.pptx laporan.pdf --replay sebelumnya.json --compare-local --rounds 2` dari virtualenv backend. Gunakan log PPT v0.9.6 untuk deck yang sama. Sumber ditentukan dari selisih kelompok slide dan daftar kandidat pendalaman. Periksa sendiri bahwa isi deck belum berubah. Nomor halaman yang cocok tidak menjamin isi identik.

Perbandingan lokal memakai Auto untuk PPT dan kontrol ERP jika laporan diberikan. Kontrol transfer SER berjalan tanpa laporan. Hanya qwen2.5:3b, qwen3:4b dan gemma3:4b yang terpasang lokal dipilih. Tiap model diuji bergiliran. Tidak ada instalasi otomatis. Berkas oratio-compare-097-*.json memuat hasil per model, termasuk pertanyaan, jadi simpan privat. Tanpa --compare-local, satu model diuji di seluruh mode yang tersedia.

Pisahkan pertanyaan yang dihasilkan langsung, cadangan dan keputusan aturan. Pertanyaan acuan pendalaman tetap, sedangkan kandidat cadangan dan perencanaan dibangun ulang. Filter menolak referensi lokasi bernomor dalam ucapan dan sebagian angka tanpa dukungan slide. Ini bukan verifikasi fakta menyeluruh.

## Academic reasoning v0.9.8

Local adaptive sessions may send context_slides (up to 24 unique pages sampled across the deck). The primary source must still be a candidate. One supporting excerpt can guide a comparison. Ranking logs angle, related_slide and linked_terms. Lexical overlap and domain rules are heuristics, not semantic verification. Review generated questions against both slides. The role checks cover common PDF generation errors only. The local benchmark skips remote models and does not download models.

Run `python benchmark_ppt.py slides.pptx report.pdf --compare-local --replay prior.json --rounds 2` with a replay from the same slides. Keep the server and frontend at compatible versions by updating the backend first.
