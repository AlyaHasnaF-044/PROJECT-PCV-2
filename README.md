# Proyek 2 PCV - Pengukuran menggunakan STEREO CAM

**Nama:** Alya Hasna Fadilah
**NRP:** `5024241044`  
---

## Vidio dan Dokumentasi

- **Folder Google Drive :** [Buka Folder FP2 PCV](https://drive.google.com/drive/folders/1fys4h0cCj22VSU1FcdzpGZgBA_U71Mdn?usp=sharing)
- **Video rekaman asli (`coba_044431.avi`):** [Video](https://drive.google.com/drive/folders/1fys4h0cCj22VSU1FcdzpGZgBA_U71Mdn?usp=sharing)

---

## 1. Alat dan Bahan

| Komponen | Spesifikasi / Keterangan |
|---|---|
| **Stereo Camera** | Dual USB Webcam lab pada bracket tripod ,dengan resolusi per kamera **`640 × 480`** (rekaman side-by-side `1280 × 480`), jarak antar-lensa hasil ukur manual **`10.0 cm`**  |
| **Papan Kalibrasi** | Chessboard **`9 × 6` inner corners** (`10 × 7` kotak), ukuran sisi kotak **`25.0 mm`**, dicetak skala 100% dan ditempel pada kardus |
| **Subjek** | Tinggi badan asli **`149.0 cm`** (tanpa alas kaki) |
| **Objek yang Dipegang** | Kaleng biskuit Khong Guan (dominan merah–oranye), ukuran asli **`16.0 cm` (panjang) × `13.0 cm` (lebar/tebal) × `23.5 cm` (tinggi)** |
| **Software** | Python `3.14.7`, OpenCV (`opencv-python`), NumPy (`numpy`) |

---

## 2. Dasar Teori Singkat

1\. **Model Kamera Pinhole dan Kalibrasi Kamera**

Model kamera pinhole menjelaskan bagaimana titik objek dalam ruang tiga dimensi (X,Y,Z) dapat diproyeksikan menjadi titik pada gambar (u,v). Proses ini dipengaruhi oleh parameter intrinsik kamera, seperti focal length dan titik pusat gambar, serta distorsi yang disebabkan oleh lensa. Untuk mendapatkan parameter tersebut, dilakukan kalibrasi menggunakan pola checkerboard yang memiliki jarak antarsudut yang sudah diketahui. Melalui proses ini, `cv2.calibrateCamera` digunakan untuk memperoleh parameter masing-masing kamera, sedangkan `cv2.stereoCalibrate` digunakan untuk mengetahui posisi dan orientasi relatif kedua kamera. Dari hasil tersebut, jarak antara kedua kamera atau baseline dapat dihitung menggunakan panjang vektor translasi .

2\. **Stereo Rectification**

Stereo rectification merupakan proses untuk menyelaraskan gambar dari kamera kiri dan kanan agar posisi objek yang sama berada pada baris piksel yang sejajar. Proses ini dilakukan menggunakan fungsi `cv2.stereoRectify` dan `cv2.remap`. Dengan penyelarasan tersebut, pencarian titik objek yang sama pada kedua gambar menjadi lebih mudah karena perbedaan posisinya dapat difokuskan pada arah horizontal.

3\. **Disparity dan Kedalaman Objek**

Disparity merupakan selisih posisi horizontal suatu objek yang terlihat pada gambar kamera kiri dan kanan. Nilai ini digunakan untuk memperkirakan jarak objek dari kamera.

4\. **Konversi Ukuran Piksel ke Sentimeter**

 Ukuran objek yang terlihat pada gambar masih berupa satuan piksel sehingga perlu dikonversi menjadi ukuran sebenarnya. Proses konversi dilakukan dengan mempertimbangkan jarak objek terhadap kamera dan nilai focal length. 

5\. **Metode dan Arsitektur Program**

Program ini diawali dengan mengambil 25 pasang foto checkerboard menggunakan kamera kiri dan kanan. Foto-foto tersebut digunakan untuk melakukan kalibrasi masing-masing kamera dengan fungsi calibrateCamera, sehingga diperoleh parameter intrinsik dan distorsi kamera. Selanjutnya, kedua kamera dikalibrasi secara bersamaan menggunakan stereoCalibrate untuk mendapatkan informasi posisi dan orientasi relatif kedua kamera. Hasil kalibrasi kemudian digunakan dalam proses stereo rectification agar gambar dari kedua kamera memiliki posisi yang sejajar.

Setelah proses kalibrasi selesai, program mengambil video secara bersamaan dari kamera kiri dan kanan. Setiap frame akan melalui proses rectification, kemudian dilanjutkan dengan perhitungan disparity menggunakan algoritma StereoSGBM. Nilai disparity tersebut digunakan untuk memperkirakan kedalaman atau jarak objek dari kamera.

Tahap berikutnya adalah mengenali area orang dan objek yang akan diukur. Untuk mendeteksi orang, program menggunakan metode MOG2 yang dikombinasikan dengan penyaringan berdasarkan kedalaman. Sementara itu, objek diidentifikasi menggunakan metode HSV dan minAreaRect. Hasil deteksi kemudian digunakan untuk menghitung ukuran objek dalam satuan sentimeter. Agar hasil pengukuran lebih stabil, nilai dari beberapa frame digabungkan menggunakan metode median.

## Penjelasan Tiap Tahap Pengukuran
- Segmentasi Subjek (Orang): Pada tahap awal, sebanyak 30 frame pertama direkam dalam kondisi ruangan di lab. Frame tersebut digunakan untuk melatih model background menggunakan metode MOG2 (cv2.createBackgroundSubtractorMOG2) dengan fitur penghilangan bayangan. Setelah itu, area yang terdeteksi sebagai foreground disaring kembali berdasarkan rentang kedalaman yang valid, yaitu 50–450 cm. Proses penyaringan juga dibantu dengan operasi morfologi seperti medianBlur, MORPH_OPEN, dan MORPH_CLOSE untuk mengurangi noise. Dari hasil tersebut, kontur terbesar dipilih sebagai area tubuh manusia. Jarak tubuh dihitung menggunakan nilai median kedalaman pada bagian torso, yaitu sekitar 15%–55% dari tinggi kontur, dengan menghindari area objek yang sedang dipegang.

- Segmentasi Objek (Kaleng): Untuk mendeteksi kaleng, program menggunakan ruang warna HSV dengan rentang warna merah hingga oranye. Karena warna merah berada pada dua rentang hue yang berbeda, proses thresholding dilakukan pada rentang H: 165–179 dan 0–24, dengan nilai saturasi 119–255 serta value 80–255. Area pencarian warna dibatasi di sekitar bounding box tubuh agar objek lain di latar belakang tidak ikut terdeteksi. Kontur kaleng yang ditemukan kemudian digunakan untuk membentuk bounding box minimum yang dapat mengikuti kemiringan objek melalui fungsi cv2.minAreaRect. Jarak kaleng dari kamera dihitung berdasarkan median kedalaman pada bagian dalam mask objek. Area mask terlebih dahulu diperkecil melalui proses erosi agar pengukuran tidak tercampur dengan kedalaman tangan atau tubuh.

- Pengukuran Dimensi Objek: Pengukuran kaleng dilakukan dalam dua kondisi pada video yang sama. Pada rentang waktu 4–5 detik, kaleng dipegang menghadap ke depan untuk mendapatkan ukuran panjang dan tinggi. Selanjutnya, kaleng diputar sebesar agar bagian sampingnya terlihat. Posisi ini digunakan untuk memperkirakan lebar atau ketebalan kaleng.

- Stabilisasi Hasil Pengukuran: Agar hasil pengukuran tidak terlalu terpengaruh oleh perubahan posisi, noise, atau kesalahan deteksi pada satu frame, program tidak hanya menggunakan hasil dari satu gambar. Sebaliknya, seluruh frame yang berhasil dideteksi pada masing-masing rentang waktu dikumpulkan, kemudian nilai mediannya digunakan sebagai hasil akhir. Dengan cara ini, hasil pengukuran diharapkan menjadi lebih stabil dan konsisten.
### Struktur File Proyek

| File | Fungsi |
|---|---|
| `main.py` | melaksanakan perintah dalam satu waktu dan dibuat menu |
| `config.py` | Konfigurasi terpusat (kamera dual, chessboard, ground truth, rentang waktu demo) |
| `stereo_utils.py` | Utilitas kamera stereo, video, rectification, StereoSGBM, HSV, dan anotasi |
| `test.py` | Scan index kamera & pengecekan orientasi kiri/kanan |
| `chessboard.py` | Mengambil foto chessboard |
| `calibrate.py` | Kalibrasi  |
| `record.py` | record video (`.avi`) |
| `rectify.py` | Pengujian dan visualisasi garis epipolar sebelum vs sesudah rectification |
| `disparity.py` | Tuning parameter StereoSGBM interaktif + cek jarak klik titik |
| `hsv.py` | Penentuan rentang warna HSV objek |
| `measure.py` | **Program utama:** memproses video stereo → ukur tinggi orang & objek (cm) + video output |

---

## 4. Hasil Kalibrasi Stereo

Kalibrasi dilakukan menggunakan **25 pasang foto chessboard** (`9 × 6` inner corner, kotak `25.0 mm`) pada resolusi **`640 × 480`** per kamera. Seluruh 25 pasang berhasil terdeteksi.

| Parameter | Nilai |
|---|---|
| Jumlah pasangan foto valid | 25 dari 25 pasang |
| Resolusi tiap kamera | `640 × 480` piksel |
| RMS reprojection error kamera kiri | **`0.2098 px`** |
| RMS reprojection error kamera kanan | **`0.2139 px`** |
| **RMS stereo calibration** | **`0.2858 px`** (< 0.5 px — sangat baik) |
| **Baseline $\|T\|$ (hasil kalibrasi)** | **`104.57 mm`** (`10.46 cm`) |
| **Baseline (diukur manual penggaris)** | **`100.0 mm`** (`10.0 cm`) |
| Focal length setelah rectification (`alpha = -1`) | **`510.73 px`** |
| Field of View (Horizontal / Vertikal) | `64.2° / 50.5°` |

---

## 5. Hasil Rectification

Pengujian rectification dilakukan dengan mendeteksi ulang seluruh sudut chessboard pada 25 pasang gambar (**1.350 titik**) dan menghitung selisih baris vertikal sebelum dan sesudah rectification:

**Sebelum Rectification (titik korespondensi tidak sejajar baris):**
![Sebelum Rectification](results/rectify_before.png)

**Sesudah Rectification (titik yang sama tepat berada pada baris horizontal hijau yang sama):**
![Sesudah Rectification](results/rectify_after.png)

**Bukti Rectification pada Frame Video:**  
Garis horizontal hijau tepat memotong fitur yang sama (kacamata, bahu, kaki, tepi monitor TV, dan lemari) pada baris yang sama di citra kiri dan kanan:
![Rectification Frame Video](results/rectify_video_frame.png)

---

## 6. Disparity Map dan Estimasi Jarak

Disparity dihitung dengan `cv2.StereoSGBM_create` pada resolusi penuh (`640 × 480`). Warna hangat (kuning–hijau) menunjukkan objek lebih dekat (jaket di meja kiri & lemari di kanan), biru muda menunjukkan subjek yang berdiri di tengah ruangan, dan biru tua menunjukkan dinding latar belakang.

![Disparity Map dan Cek Jarak](results/disparity_side_by_side.png)

Pada pengujian klik langsung maupun pengukuran video, jarak subjek terbaca stabil di **`249.2 cm`** dan jarak kaleng yang dipegang di depan dada terbaca **`225.3 cm`** — selisih **`~24 cm`** lebih dekat ke kamera dibanding badan, sesuai posisi lengan saat memegang objek di depan dada.

---

## 7. Hasil Pengukuran dari Video

Input program berupa video rekaman `coba_044431.avi`.

### Segmen Depan — Tinggi Badan, Panjang & Tinggi Objek
![Hasil Pengukuran Depan](results/depan_snapshot.png)

---

Analisis Sumber Error
Berdasarkan hasil pengukuran dan perbandingan dengan ukuran sebenarnya, terdapat beberapa faktor yang memengaruhi tingkat akurasi program. Setiap pengukuran memiliki karakteristik kesalahan yang berbeda, baik akibat proses segmentasi gambar, kondisi objek saat direkam, maupun keterbatasan sistem stereo vision.

1. Pengukuran Tinggi Badan (149,0 cm vs 149,9 cm, error 0,6%)

   Hasil pengukuran tinggi badan menunjukkan tingkat akurasi yang cukup baik, dengan selisih hanya sebesar 0,9 cm dari ukuran sebenarnya. Kesalahan kecil ini kemungkinan berasal dari proses segmentasi menggunakan MOG2 dan operasi morfologi yang dapat mengurangi sebagian piksel pada bagian tubuh. Selain itu, penentuan titik tertinggi kepala dan bagian terbawah kaki juga dapat sedikit terpengaruh oleh kondisi pencahayaan, warna pakaian, serta posisi tubuh ketika direkam.

2. Pengukuran Dimensi Objek (16,0 × 23,5 cm vs 17,9 × 16,9 cm)

   Pada pengukuran objek, panjang horizontal menghasilkan selisih sebesar 1,9 cm atau error 12,1%. Sementara itu, tinggi objek memiliki selisih sebesar 6,6 cm atau error 28,0%. Perbedaan yang cukup besar pada pengukuran tinggi kemungkinan disebabkan oleh sebagian permukaan kaleng yang memiliki warna berbeda sehingga tidak seluruh bagian objek berhasil terdeteksi melalui threshold HSV. Selain itu, jari tangan yang menutupi sebagian permukaan kaleng dapat menyebabkan batas objek yang terbaca menjadi lebih kecil dari ukuran sebenarnya. Kemiringan kaleng saat dipegang juga dapat memengaruhi hasil pengukuran.

3. Pengukuran Jarak Orang ke Kamera (207,0 cm vs 242,1 cm, error 16,9%)

   Hasil pengukuran jarak orang menunjukkan selisih sebesar 35,1 cm dibandingkan pengukuran manual. Perbedaan ini dapat dipengaruhi oleh ketidakakuratan perhitungan disparity, terutama ketika objek berada cukup jauh dari kamera. Selain itu, pengambilan nilai kedalaman dari area torso masih memungkinkan adanya piksel yang berasal dari bagian tubuh lain atau latar belakang. Perbedaan posisi subjek antara pengukuran manual dan saat perekaman video juga dapat menjadi salah satu penyebab munculnya selisih jarak tersebut.

4. Sensitivitas Kedalaman terhadap Nilai Disparity

   Perhitungan kedalaman pada sistem stereo sangat bergantung pada nilai disparity yang diperoleh dari perbedaan posisi objek pada kamera kiri dan kanan. Semakin jauh objek dari kamera, semakin kecil nilai disparity yang dihasilkan sehingga kesalahan beberapa piksel saja dapat memberikan pengaruh cukup besar terhadap hasil pengukuran jarak.

5. Pengaruh Kondisi Lingkungan dan Penggunaan Dua Webcam

   Kondisi lingkungan saat pengambilan video juga dapat memengaruhi hasil pengukuran. Perubahan pencahayaan, aktivitas di belakang subjek, serta latar belakang yang tidak sepenuhnya statis dapat menyebabkan gangguan pada proses segmentasi MOG2. Selain itu, penggunaan dua webcam USB yang terpisah berpotensi menimbulkan sedikit perbedaan waktu pengambilan frame. Kondisi tersebut dapat menghasilkan ketidaksesuaian posisi objek pada kedua gambar sehingga perhitungan disparity menjadi kurang stabil. Untuk mengurangi pengaruh kesalahan tersebut, program menggunakan metode median dari beberapa frame yang berhasil dideteksi agar hasil pengukuran tidak terlalu dipengaruhi oleh satu frame yang memiliki nilai menyimpang.

## 8. Kesimpulan
Dapat disimpulkan beberapa hal berikut:

1. Pengukuran tinggi badan menghasilkan nilai sebesar 149,9 cm dari ukuran sebenarnya 149,0 cm, dengan error hanya 0,6%. Hasil ini menunjukkan bahwa sistem mampu mengukur tinggi badan dengan cukup akurat melalui proses segmentasi subjek dan perhitungan kedalaman.

2. Pengukuran dimensi objek menghasilkan panjang sebesar 17,9 cm dan tinggi sebesar 16,9 cm, dibandingkan ukuran sebenarnya masing-masing 16,0 cm dan 23,5 cm. Nilai error yang diperoleh adalah 12,1% untuk panjang dan 28,0% untuk tinggi. Perbedaan ini dipengaruhi oleh proses segmentasi warna HSV, bagian objek yang tertutup jari, serta batas objek yang tidak seluruhnya terdeteksi.

3. Pengukuran jarak orang ke kamera menghasilkan nilai 242,1 cm, sedangkan pengukuran manual menunjukkan 207,0 cm, dengan error sebesar 16,9%. Selisih tersebut dapat dipengaruhi oleh ketidakakuratan disparity, kondisi pengambilan video, dan perbedaan posisi subjek saat pengukuran.

4. Perhitungan kedalaman menggunakan StereoSGBM menunjukkan bahwa ketelitian disparity sangat berpengaruh terhadap hasil estimasi jarak. Semakin jauh objek dari kamera, semakin besar pengaruh kesalahan disparity terhadap hasil pengukuran kedalaman.

5. Penggunaan median dari beberapa frame membantu mengurangi pengaruh noise dan hasil deteksi yang menyimpang. Dengan demikian, hasil pengukuran menjadi lebih stabil dibandingkan jika hanya menggunakan satu frame.

Secara keseluruhan, program telah berhasil menerapkan metode stereo vision untuk mengestimasi jarak dan dimensi subjek maupun objek. Hasil pengujian menunjukkan bahwa pengukuran tinggi badan memiliki akurasi paling baik, sedangkan pengukuran tinggi objek dan jarak orang ke kamera masih memerlukan perbaikan. Peningkatan kualitas segmentasi, kalibrasi kamera, dan perhitungan disparity diperlukan agar hasil pengukuran berikutnya lebih akurat dan konsisten.