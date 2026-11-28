# Bahan laporan Linear Regression

## §2.3.5 Implementasi Linear Regression

Regresi linear berganda memprediksi rating keseluruhan pemain dengan $\hat y_i=x_i^\top w+b$. Vektor $x_i$ berisi fitur pemain setelah preprocessing, $w$ berisi koefisien dan $b$ adalah intercept. `id` disimpan untuk mencocokkan prediksi dengan baris submission, sedangkan `target` menjadi label saat pelatihan.

### Data dan preprocessing

`train.csv` berisi 12.883 pemain, 48 fitur (45 numerik dan 3 kategorikal), satu ID, dan satu target. `test.csv` berisi 5.522 pemain dengan fitur dan ID yang sama skemanya. Kedua CSV memiliki ID unik dan tidak mengandung baris duplikat. Seluruh data latih berlabel dipertahankan setelah pembersihan. Rating aktual berada di rentang 47–91, dengan rata-rata 65,73, simpangan baku 6,99, median 66 dan kuartil 61 serta 70. Nilai kosong paling banyak terdapat pada `nilai_pasar` (1.866 baris latih, 822 baris test), `tipe_badan` (1.427 dan 622), serta `klausul_pelepasan` (992 dan 442). Nama kolom, tipe, jumlah nilai kosong per kolom, dan frekuensi target tersaji di `output/linear_regression/data_audit.json`.

Aturan pembersihan kelompok memeriksa ID, format uang, nilai numerik di luar batas yang digunakan kelompok, dan nilai kategorikal kosong. Pembersihan ulang `train.csv` menghasilkan nilai yang sama dengan `train_clean.csv` dalam presisi pembacaan CSV. `train_clean.csv` berasal dari tahap pembersihan per baris. Imputasi, clipping, scaling, dan encoding berada pada tahap transformasi berikutnya. Setelah pembersihan, 10.306 pemain masuk ke bagian latihan dan 2.577 ke validasi (80:20, seed 42, sesuai split bola pada notebook kelompok).

Transformasi kelompok menambah indeks massa tubuh dari berat dan tinggi, serta memakai `log1p` pada nilai pasar, gaji, dan klausul pelepasan untuk memampatkan rentang nilai. Median digunakan untuk imputasi numerik. Tinggi, berat, dan indeks massa tubuh dibatasi dengan pagar $Q_1-1{,}5\operatorname{IQR}$ dan $Q_3+1{,}5\operatorname{IQR}$. Setelah itu, fitur numerik distandarkan satu kali dengan $z=(x-\mu)/\sigma$. Posisi utama, kaki dominan, dan tipe badan diisi dengan modus lalu dikodekan sebagai indikator 0/1. Kategori baru direpresentasikan oleh semua indikator nol untuk atribut tersebut. Median, kuartil, rerata, simpangan baku, modus, dan daftar kolom diperoleh dari bagian latihan lalu diterapkan pada validasi. Regresi memakai 70 fitur yang bervariasi, termasuk 24 indikator. Pemilihan fitur dibatasi pada pembuangan kolom konstan agar koefisien tetap terkait dengan fitur hasil transformasi dan informasi dari fitur dengan varians rendah dapat dipertahankan. Notebook juga memuat eksplorasi top-20 dan PCA kelompok.

### Fungsi objektif dan optimisasi

Untuk $n$ baris latihan dan residual pelatihan $r=Xw+b\mathbf 1-y$, fungsi objektifnya adalah

$$
J(w,b)=\frac{r^\top r}{2n}+P(w),\qquad
P(w)=\begin{cases}
0 & \text{tanpa regularisasi},\\
\frac{\alpha}{2}\sum_j w_j^2 & \text{L2},\\
\alpha\sum_j |w_j| & \text{L1}.
\end{cases}
$$

Intercept tidak dikenai penalti. $\alpha$ mengatur kekuatan regularisasi. Dalam setiap iterasi, gradien bagian kuadrat memakai seluruh baris latihan. Gradien bobot adalah $X^\top r/n$ dan gradien bias adalah $\mathbf{1}^\top r/n$. Untuk L2, gradien bobot mendapat tambahan $\alpha w$. Untuk L1, setelah langkah gradien diperoleh bobot sementara $v$, kemudian setiap koefisien diperbarui dengan *soft-thresholding*, yaitu $w_j\leftarrow\operatorname{sign}(v_j)\max(|v_j|-\eta\alpha,0)$. Langkah proximal gradient ini menangani titik tak terdiferensialkan pada nol dan dapat menghasilkan bobot tepat nol. [Parikh dan Boyd, *Proximal Algorithms*, §6.5.2 dan §7.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf)

Kode menginisialisasi bobot ke nol dan intercept ke rata-rata target latihan. Dengan matriks fitur yang diperluas $D=[X,\mathbf{1}]$, kode menghitung $D^\top D/n$ dan $D^\top(y-\bar y)/n$ sekali untuk mempercepat gradien batch. Laju belajar $\eta$ adalah kebalikan eigenvalue terbesar Hessian bagian halus. Langkah berhenti ketika $\max_k|\Delta\theta_k|/\eta\leq 10^{-7}$, dengan $\theta$ gabungan bobot dan parameter bias, atau mencapai 250.000 iterasi. Nilai objektif dicatat dari inisialisasi hingga iterasi terakhir. Seluruh perhitungan model buatan dilakukan dengan NumPy. [Parikh dan Boyd, §7.1.1](https://web.stanford.edu/~boyd/papers/pdf/prox_algs.pdf)

## §2.4.2 Evaluasi regresi

Evaluasi memakai 2.577 pemain pada split validasi yang sama untuk keenam model. MAE adalah rata-rata $|y_i-\hat y_i|$, dalam poin rating. RMSE adalah akar rata-rata $(y_i-\hat y_i)^2$ dan memberi bobot lebih besar pada galat besar. $R^2=1-\sum_i(y_i-\hat y_i)^2/\sum_i(y_i-\bar y)^2$, dengan $\bar y$ rerata target validasi. Sebagai acuan, prediksi konstan berupa rerata target latihan menghasilkan MAE 5,495895, RMSE 6,989477 dan $R^2=-0{,}001097$.

| Model | $\alpha$ pada objektif lokal | MAE | RMSE | $R^2$ | Waktu `fit` (detik) |
|---|---:|---:|---:|---:|---:|
| From scratch tanpa regularisasi | 0 | 1,048806 | 1,388597 | 0,960487 | 0,4294 |
| scikit-learn LinearRegression | 0 | 1,048806 | 1,388597 | 0,960487 | 0,0165 |
| From scratch L2 | 0,01 | 1,047334 | 1,387253 | 0,960564 | 0,2990 |
| scikit-learn Ridge | 0,01 | 1,047334 | 1,387253 | 0,960564 | 0,0862 |
| From scratch L1 | 0,001 | 1,047328 | 1,388085 | 0,960516 | 0,8824 |
| scikit-learn Lasso | 0,001 | 1,047329 | 1,388085 | 0,960516 | 0,0061 |

Waktu diukur sekali untuk `fit` pada mesin lokal dengan Python 3.11.9, NumPy 2.4.6 dan scikit-learn 1.9.1. Pengukuran ini mengecualikan preprocessing, prediksi, pembuatan grafik, dan pencarian $\alpha$. Waktu dapat berubah saat dijalankan ulang. Angka presisi penuh tersedia di `output/linear_regression/metrics.csv`.

## §2.4.3 Perbandingan dengan scikit-learn

Ketiga pasangan menerima baris, target, dan matriks fitur identik. Ridge scikit-learn menggunakan $\|r\|^2+\alpha_{\mathrm{sk}}\|w\|^2$ sehingga $\alpha_{\mathrm{sk}}=n\alpha=103{,}06$ pada split ini. Lasso scikit-learn menggunakan $\|r\|^2/(2n)+\alpha_{\mathrm{sk}}\|w\|_1$ sehingga $\alpha_{\mathrm{sk}}=\alpha=0{,}001$. `LinearRegression` menyelesaikan least squares, Ridge memakai solver SVD, dan Lasso memakai coordinate descent dengan Gram matrix yang dihitung di awal. Model buatan menggunakan langkah gradien batch atau proximal gradient dan toleransi berhenti yang berbeda. Presisi numerik dan perbedaan solver dapat menghasilkan prediksi yang sedikit berbeda walaupun objektifnya setara. [Dokumentasi LinearRegression](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LinearRegression.html), [Ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html), dan [Lasso](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Lasso.html)

Grids $\alpha$ terlebih dahulu diuji pada varian buatan. Kandidat L2 adalah $\{0{,}0001,0{,}001,0{,}01,0{,}1,1\}$ dan kandidat L1 adalah $\{0{,}0001,0{,}001,0{,}01,0{,}05,0{,}1\}$. Perbandingan dengan scikit-learn menggunakan kandidat dengan MAE terendah di tiap keluarga. L1 buatan dengan $\alpha=0{,}001$ mencapai MAE terendah di antara model buatan, sedangkan L2 dengan $\alpha=0{,}01$ mencapai RMSE terendah dan $R^2$ tertinggi. Selisih MAE L1 dan L2 hanya sekitar 0,0000056 poin, sehingga peringkat dapat berubah pada sampel lain. Split ini juga dipakai untuk pemilihan $\alpha$, sehingga estimasi kinerja model terpilih dapat optimistis. Kandidat L1 dan L2 dengan $\alpha=0{,}0001$ mencapai batas iterasi. Ketiga model buatan dalam tabel mencapai toleransi berhenti. Hasil semua kandidat tersedia di `output/linear_regression/tuning.csv`.

## §2.4.4 Analisis hasil dan submission

Grafik `output/linear_regression/actual_vs_predicted.png` memperlihatkan prediksi L1 terpilih di sekitar diagonal $\hat y=y$. Beberapa pemain dengan rating aktual tinggi mempunyai prediksi jauh lebih rendah dari rating aktual. Grafik `output/linear_regression/residuals.png` menunjukkan residual $y-\hat y$ berpusat dekat nol, dengan rata-rata −0,009 poin dan persentil ke-5 hingga ke-95 sekitar −2,219 hingga 2,146. Garis diagonal paralel muncul karena rating aktual berupa bilangan bulat dan prediksinya kontinu.

MAE untuk pemain dengan rating aktual di bawah 55 adalah 1,298 pada 151 sampel, dibanding 1,010 pada 2.143 sampel berating 55–74 dan 1,195 pada 283 sampel berating 75 ke atas. Pada kelompok di bawah 55, rata-rata residual −0,785 menunjukkan prediksi cenderung terlalu tinggi. Galat berbeda antar rentang rating dan sampel pada kedua ujung rentang lebih sedikit. Model linear memperkirakan efek fitur secara aditif. Dalam eksperimen ini, evaluasi dilakukan dengan satu pemisahan acak dan tanpa uji terpisah untuk liga, musim, atau populasi lain.

Grafik `output/linear_regression/convergence.png` memperlihatkan penurunan objektif yang cepat pada iterasi awal dan perubahan yang kecil di bagian akhir. Varian dalam tabel berhenti pada 43.065 iterasi tanpa regularisasi, 30.020 iterasi L2 dan 59.992 iterasi L1. Nilai objektif akhir antarvarian mencakup penalti yang berbeda. L1 terpilih menyisakan 64 dari 70 koefisien yang bukan nol pada split validasi.

Berdasarkan MAE validasi, pipeline L1 terpilih dilatih ulang dengan seluruh 12.883 baris berlabel dan memenuhi toleransi setelah 120.586 iterasi. Data Kaggle hanya ditransformasi menggunakan parameter pelatihan final. Bundle `output/linear_regression/player_rating_model.pkl` menyimpan model, statistik transformasi, dan urutan fitur. Prediksi atas `test.csv` setelah bundle dimuat kembali identik dengan prediksi sebelum penyimpanan. Submission berisi 5.522 prediksi numerik hingga dalam urutan ID `sample_submission.csv` dan `test.csv`, dengan nilai sekitar 45,360–90,600. Rating prediksi bersifat kontinu dan tiga nilai berada di bawah minimum rating pada data latih. CSV yang digunakan adalah `output/linear_regression/submission_linear_regression.csv`. Skor pada tabel adalah skor validasi lokal. Skor Kaggle baru tersedia setelah CSV diunggah.

### Gambar untuk laporan

- `actual_vs_predicted.png` dan `residuals.png` untuk §2.4.4.
- `convergence.png` untuk §2.3.5 atau lampiran analisis optimisasi.

## Catatan untuk review dan form penggunaan AI

- Codex membantu mengaudit repo dan dataset, merancang serta menulis model NumPy, mengekstrak parameter preprocessing yang dapat disimpan dari utilitas kelompok, mengintegrasikan notebook, dan membuat pengujian, artefak, serta draf laporan. Codex menjalankan evaluasi, memeriksa grafik dan memverifikasi bahwa dua run CLI serta sel notebook menghasilkan submission yang identik byte demi byte. SHA-256 CSV adalah `9d76193bb464a3519756c4335f6fc6776eac8d48fd7b522fea2e777ce534ca69`.
- Sumber eksternal yang dipakai adalah Parikh dan Boyd untuk pembaruan proximal dan efisiensi Gram matrix, serta dokumentasi scikit-learn untuk penyetaraan objektif dan solver. Pembersihan dan transformasi diadaptasi dari utilitas kelompok yang sudah ada di repo.
- Cocokkan dengan spesifikasi v1.2 halaman 12–13 sebelum finalisasi, terutama granularitas metode L1 yang diperbolehkan, ketentuan seleksi fitur/PCA, metrik wajib, format sitasi, form AI, dan konvensi lokasi artefak submission. PDF spesifikasi dan laporan kelompok tidak tersedia di workspace saat pekerjaan ini dijalankan. Masukkan naskah dan gambar ke laporan kelompok serta unggah CSV melalui akun Kaggle kelompok.
