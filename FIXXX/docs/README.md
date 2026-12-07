# Proyek 2: Pengukuran Subjek dan Objek dengan Stereo Camera

**Mata kuliah:** Pengolahan Citra dan Video  
**Nama:** _[isi nama]_  
**NRP:** _[isi NRP]_

> Program ini mengukur **tinggi badan orang** dan **dimensi objek yang dipegang** (dalam cm) dari **video stereo camera** yang dikalibrasi sendiri memakai chessboard. Program hanya menggunakan **OpenCV** dan **NumPy**.

📹 **Video rekaman asli:** _[link Google Drive / YouTube]_  
📹 **Video hasil program:** _[link]_

---

## 1. Alat dan Bahan
| Item | Keterangan |
|---|---|
| Stereo camera | _[merk/tipe]_, resolusi tiap kamera _[1280×720]_ |
| Chessboard | _[9×6]_ inner corner, sisi kotak _[25]_ mm, ditempel di papan rata |
| Objek | _[mis. kotak sepatu hijau]_, ukuran asli _[P × L × T]_ cm |
| Software | Python _[3.x]_, OpenCV _[versi]_, NumPy |

## 2. Dasar Teori Singkat
- **Model pinhole:** titik 3D (X, Y, Z) diproyeksikan ke piksel lewat matriks kamera K (focal length `f`, titik pusat `cx, cy`) ditambah distorsi lensa.
- **Kalibrasi:** pola chessboard yang ukurannya diketahui dipotret dari banyak pose, lalu `cv2.calibrateCamera` mengestimasi K dan distorsi. Setelah itu `cv2.stereoCalibrate` mengestimasi rotasi R dan translasi T kamera kanan terhadap kamera kiri.
- **Rectification:** kedua gambar ditransformasi (`cv2.stereoRectify`) sehingga garis epipolar menjadi horizontal. Akibatnya titik yang sama berada di **baris yang sama** pada gambar kiri dan kanan.
- **Disparity & kedalaman:** disparity `d = x_kiri − x_kanan` dihitung dengan StereoSGBM. Kedalamannya:

$$Z = \frac{f \cdot B}{d}$$

- **Ukuran asli:** benda yang tingginya `h` piksel pada jarak Z memiliki tinggi asli

$$H = \frac{h \cdot Z}{f}$$

## 3. Metode
```
Foto chessboard ─► Kalibrasi kiri & kanan ─► Kalibrasi stereo ─► stereoRectify
                                                                      │
Video stereo ─► Rectify tiap frame ─► Disparity (SGBM) ─► Z = f·B/d ──┤
                                                                      ▼
            Segmentasi orang (MOG2 + kedalaman) & objek (HSV) ─► ukuran cm ─► median semua frame
```
| Langkah | Script |
|---|---|
| Tes kamera | `01_test_camera.py` |
| Ambil foto chessboard | `02_capture_chessboard.py` |
| Kalibrasi | `03_calibrate.py` |
| Rekam video | `04_record_video.py` |
| Cek rectification | `05_rectify_check.py` |
| Disparity & jarak | `06_tune_disparity.py` |
| Warna objek | `07_hsv_picker.py` |
| **Pengukuran (program utama)** | `08_measure.py` |
| Evaluasi | `09_evaluate.py` |

**Pengukuran tinggi orang:** orang disegmentasi dengan background subtraction (MOG2; beberapa detik pertama video berisi area kosong sebagai background), lalu piksel yang terlalu jauh atau terlalu dekat dibuang berdasarkan kedalaman. Dari kontur terbesar diambil baris paling atas (kepala) dan paling bawah (kaki). Z diambil sebagai median kedalaman area badan (15–55% tinggi tubuh), lalu tinggi = (y_kaki − y_kepala) · Z / f.

**Pengukuran objek:** objek disegmentasi dengan threshold warna HSV, lalu dicari `minAreaRect`-nya. Z objek adalah median kedalaman di dalam objek, dan sisi horizontal/vertikal (piksel) dikali Z/f. Dimensi ketiga diukur dengan memutar objek 90°.

**Hasil akhir** adalah median dari semua frame pada rentang waktu objek diam, sehingga noise per frame berkurang.

## 4. Hasil Kalibrasi
_[salin isi `results/calibration_report.txt`: jumlah foto, RMS kiri/kanan/stereo, K, distorsi, R, T, baseline]_

| Parameter | Nilai |
|---|---|
| RMS kiri / kanan | _[ ]_ px |
| RMS stereo | _[ ]_ px |
| Baseline (kalibrasi) | _[ ]_ mm |
| Baseline (diukur penggaris) | _[ ]_ mm |
| Focal length | _[ ]_ px |

## 5. Rectification
Sebelum rectification:  
![before](results/rectify_before.png)

Sesudah rectification (garis hijau horizontal; titik-titik yang sama berada pada baris yang sama):  
![after](results/rectify_after.png)

_[salin `results/rectify_check.txt`]_: rata-rata selisih y **sebelum** = _[ ]_ px, **sesudah** = _[ ]_ px.

## 6. Disparity dan Jarak
![disparity](results/disparity_side_by_side.png)

Parameter SGBM yang dipakai: _[isi dari data/sgbm_params.json]_

## 7. Hasil Pengukuran
![hasil](results/depan_snapshot.png)
![hasil samping](results/samping_snapshot.png)

## 8. Evaluasi
_[tempel isi `results/evaluation.md`]_

**Analisis:** _[jelaskan sumber error, misalnya: kualitas kalibrasi, noise disparity pada baju polos, segmentasi rambut/sepatu/bayangan, postur tidak tegak, objek tidak sejajar bidang kamera, dan akurasi yang turun seiring jarak (ΔZ ≈ Z²·Δd / (f·B))]_

## 9. Kesimpulan
_[ ]_

## 10. Cara Menjalankan
```bash
pip install -r requirements.txt

# Cara paling cepat (menu terpadu / demo lengkap 1 perintah):
python main.py                  # menu interaktif semua tahap
python main.py --demo           # demo lengkap: kalibrasi -> rectify -> ukur video -> evaluasi

# Atau jalankan satu per satu:
python 03_calibrate.py
python 05_rectify_check.py --video videos/<video>.avi
python 06_tune_disparity.py --video videos/<video>.avi
python 07_hsv_picker.py --video videos/<video>.avi
python 08_measure.py --video videos/<video>.avi --label depan --t0 5 --t1 10 --segment samping:12:17
python 09_evaluate.py
```
