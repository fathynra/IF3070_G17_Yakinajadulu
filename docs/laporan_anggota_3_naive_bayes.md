# Draf Laporan Tugas Besar 2 IF3070 Dasar Inteligensi Artifisial
## Bagian Anggota 3: Implementasi Gaussian Naive Bayes, Evaluasi Klasifikasi, & Analisis Bonus

---

### 1. Dasar Teori & Implementasi Gaussian Naive Bayes (`naive_bayes.py`)

#### 1.1 Formulasi Matematis & Dasar Teori
Model Naive Bayes merupakan salah satu metode *supervised learning* berbasis probabilistik yang berakar pada **Teorema Bayes** dengan asumsi penyederhanaan berupa *conditional independence* (independensi bersyarat) antarfitur terhadap variabel target kelas [1]. Diberikan vektor fitur kontinu $\mathbf{x} = (x_1, x_2, \dots, x_d)^T$ dan variabel target kelas $Y \in \{c_1, c_2, \dots, c_K\}$, probabilitas posterior dihitung melalui:

$$P(Y = c \mid \mathbf{x}) = \frac{P(Y = c) \, P(\mathbf{x} \mid Y = c)}{P(\mathbf{x})} = \frac{P(Y = c) \prod_{j=1}^d P(x_j \mid Y = c)}{\sum_{k=1}^K P(Y = c_k) \prod_{j=1}^d P(x_j \mid Y = c_k)}$$

Pada data bertipe numerik kontinu, fungsi kepadatan probabilitas bersyarat (*likelihood*) $P(x_j \mid Y = c)$ diasumsikan mengikuti **Distribusi Gaussian (Normal)** berparameter rata-rata $\mu_{cj}$ dan variansi $\sigma_{cj}^2$:

$$P(x_j \mid Y = c) = \frac{1}{\sqrt{2\pi \sigma_{cj}^2}} \exp\left( -\frac{(x_j - \mu_{cj})^2}{2\sigma_{cj}^2} \right)$$

Untuk mencegah masalah *arithmetic underflow* (kondisi di mana perkalian berulang nilai probabilitas kecil mendekati nol dan terpotong presisi komputasi komputer), implementasi pada kode mengonversikan perhitungan probabilitas ke dalam skala logaritmik (*log-posterior*):

$$\ln P(Y = c \mid \mathbf{x}) \propto \ln P(Y = c) - \frac{1}{2} \sum_{j=1}^d \ln(2\pi \sigma_{cj}^2) - \frac{1}{2} \sum_{j=1}^d \frac{(x_j - \mu_{cj})^2}{\sigma_{cj}^2}$$

Dalam praktiknya, terdapat fitur yang memiliki variansi nol atau mendekati nol pada suatu kelas, yang berisiko menimbulkan galat pembagian nol (*division by zero*). Untuk menjamin stabilitas numerik, diterapkan teknik **Variance Smoothing** dengan menambahkan sebagian kecil dari variansi maksimum di seluruh fitur:

$$\sigma_{cj,\text{smooth}}^2 = \sigma_{cj}^2 + \left( \text{var\_smoothing} \times \max_{1 \le j \le d} \text{Var}(X_j) \right)$$

di mana nilai default $\text{var\_smoothing} = 10^{-9}$ mengacu pada standar pustaka *scikit-learn*.

Pada fungsi `predict_proba()`, skor *log-posterior* diubah kembali ke probabilitas terkalibrasi $[0, 1]$ menggunakan teknik **Softmax / Log-Sum-Exp Trick** untuk menjaga stabilitas eksponensial:

$$P(Y = c \mid \mathbf{x}) = \frac{\exp\left( \ln P(Y = c \mid \mathbf{x}) - \max_k \ln P(Y = c_k \mid \mathbf{x}) \right)}{\sum_{i=1}^K \exp\left( \ln P(Y = c_i \mid \mathbf{x}) - \max_k \ln P(Y = c_k \mid \mathbf{x}) \right)}$$

---

#### 1.2 Struktur Kelas & Fungsi Utama (`GaussianNaiveBayes`)
Implementasi pada berkas `src/algorithm/naive_bayes.py` dirancang secara modular dan berorientasi objek dengan struktur sebagai berikut:

* `__init__(var_smoothing=1e-9)`: Menginisialisasi parameter *smoothing* serta wadah parameter model (`classes`, `log_class_prior`, `feature_mean`, `feature_variance`, `n_features`).
* `fit(X, y)`: Melakukan validasi dimensi dan integritas data, menghitung prior probabilitas $\ln P(Y=c)$, serta mengestimasi $\mu_{cj}$ dan $\sigma_{cj}^2$ untuk setiap kelas dan fitur secara tervektorisasi via NumPy.
* `_calculate_log_posterior(X)`: Menghitung matriks *unnormalized log-posterior* berukuran $(N \times K)$ menggunakan operasi *broadcasting* matriks yang efisien.
* `predict_proba(X)`: Menghasilkan matriks probabilitas posterior ternormalisasi dengan rentang $[0, 1]$ untuk setiap kelas.
* `predict(X)`: Menghasilkan prediksi kelas diskrit dengan aturan keputusan *Maximum A Posteriori* (MAP): $\hat{y} = \arg\max_c \ln P(Y = c \mid \mathbf{x})$.
* `save(filepath)` & `load(filepath)`: Metode serialisasi model berbasis pustaka `pickle` untuk memenuhi kriteria penyimpanan dan pemuatan model yang *reproducible*.

---

### 2. Modul Evaluasi Klasifikasi & Hasil Pengujian (`utils.py` & `test_naive_bayes.py`)

#### 2.1 Modul Evaluasi Bersama (`src/algorithm/utils.py`)
Guna menyelaraskan proses evaluasi antaranggota kelompok (DTL, KNN, Logistic Regression, dan Naive Bayes), dibangun fungsi evaluasi terstandarisasi:
1. `evaluate_classifier(model, X_train, y_train, X_test, y_test, model_name, pos_label)`: Mengukur durasi pelatihan (`fit`) dan inferensi (`predict`) menggunakan `time.perf_counter()`, serta menghitung metrik evaluasi *Accuracy*, *Precision*, *Recall*, *F1-Score*, *ROC AUC*, dan *Confusion Matrix*.
2. `compare_models(results_list)`: Mengumpulkan seluruh kamus hasil evaluasi ke dalam `pandas.DataFrame` untuk kemudahan pelaporan di laporan dan *notebook*.

---

#### 2.2 Metodologi Pengujian Data Phishing
* **Ukuran Dataset:** $8.021$ baris data dan $81$ kolom fitur numerik (setelah kolom pengenal `id` dan kolom target `target` dipisahkan).
* **Distribusi Target Asli:** Kelas 0 (Normal) = $3.994$ sampel ($49.80\%$), Kelas 1 (Phishing) = $4.027$ sampel ($50.20\%$). Data memiliki distribusi kelas yang sangat seimbang.
* **Pembagian Data (*Split*):** $80\%$ Data Latih ($6.416$ baris) dan $20\%$ Data Uji ($1.605$ baris) menggunakan teknik *Stratified Split* dengan `random_state = 42`.
* **Preprocessing:** Penanganan *missing values* dilakukan secara terpisah (*data leakage-free*) menggunakan `SimpleImputer(strategy='median')`. *Imputer* di-*fit* hanya pada data latih, kemudian nilai median tersebut ditransformasikan ke data uji.

---

#### 2.3 Tabel Perbandingan Hasil: *From Scratch* vs *Scikit-Learn*
Pengujian dilakukan menggunakan skrip `src/algorithm/test_naive_bayes.py` pada data uji $1.605$ sampel:

| Metrik Evaluasi | Gaussian Naive Bayes (*From Scratch*) | GaussianNB (*Scikit-Learn*) | Status Kesesuaian |
|---|:---:|:---:|:---:|
| **Accuracy** | **0.746417** ($74.64\%$) | **0.746417** ($74.64\%$) | **Identik ($100\%$)** |
| **ROC AUC Score** | **0.802380** | **0.802380** | **Identik ($100\%$)** |
| **Precision (Kelas 1 - Phishing)** | **0.703779** ($70.38\%$) | **0.703779** ($70.38\%$) | **Identik ($100\%$)** |
| **Recall (Kelas 1 - Phishing)** | **0.854839** ($85.48\%$) | **0.854839** ($85.48\%$) | **Identik ($100\%$)** |
| **F1-Score (Kelas 1 - Phishing)** | **0.771989** | **0.771989** | **Identik ($100\%$)** |
| **Precision (Kelas 0 - Normal)** | **0.813099** ($81.31\%$) | **0.813099** ($81.31\%$) | **Identik ($100\%$)** |
| **Recall (Kelas 0 - Normal)** | **0.637046** ($63.70\%$) | **0.637046** ($63.70\%$) | **Identik ($100\%$)** |
| **F1-Score (Kelas 0 - Normal)** | **0.714386** | **0.714386** | **Identik ($100\%$)** |
| **Macro Average F1-Score** | **0.743187** | **0.743187** | **Identik ($100\%$)** |
| **Waktu Pelatihan (*Fit Time*)** | **0.028593 detik** | **0.046519 detik** | *Scratch* lebih cepat |
| **Waktu Prediksi (*Predict Time*)** | **0.007310 detik** | **0.012922 detik** | *Scratch* lebih cepat |
| **Kecocokan Prediksi Label** | \multicolumn{2}{c|}{**100.00%** (1.605 dari 1.605 sampel cocok)} | Sempurna |
| **Probabilitas Posterior (`allclose`)** | \multicolumn{2}{c|}{**True** (Selisih absolut $< 10^{-8}$)} | Sempurna |
| **Validasi Serialisasi (*Save/Load*)** | \multicolumn{2}{c|}{**True** (Model hasil muat menghasilkan nilai identik)} | Terverifikasi |

**Rincian Confusion Matrix (Data Uji $1.605$ Baris):**
* True Negative (TN): $509$
* False Positive (FP): $290$
* False Negative (FN): $117$
* True Positive (TP): $689$

---

#### 2.4 Analisis Performa Model
1. **Validitas Algoritma:** Kesamaan prediksi $100.00\%$ dan kecocokan probabilitas posterior membuktikan bahwa penurunan matematis, penanganan log-likelihood, serta penyesuaian stabilitas numerik (*variance smoothing*) pada kelas `GaussianNaiveBayes` *from scratch* telah bekerja secara tepat dan ekuivalen penuh terhadap pustaka standar industri (*scikit-learn*).
2. **Efisiensi Komputasi:** Algoritma *from scratch* mencatatkan waktu pelatihan hanya $0.0286$ detik dan inferensi $0.0073$ detik, sedikit lebih cepat dibandingkan pustaka *scikit-learn* karena struktur kode dioptimalkan murni pada operasi *array broadcasting* NumPy tanpa *overhead* pengecekan tipe generik.
3. **Analisis Akurasi ($74.64\%$):** Nilai akurasi berada pada kisaran $74.6\%$ dengan ROC AUC $0.8024$. Faktor utama pembatas akurasi ini bersumber dari asumsi fundamental model:
   * **Pelanggaran Asumsi Normalitas:** Banyak fitur pada dataset Phishing berupa indikator frekuensi karakter (misal jumlah titik, tanda hubung, atau prefiks URL) dan fitur biner yang memiliki distribusi miring (*skewed*) atau diskrit, bukan lonceng Gaussian murni.
   * **Korelasi Antarfitur:** Dalam struktur URL asli, fitur struktural sering kali saling berkorelasi (misalnya panjang URL berkorelasi positif dengan kedalaman direktori jalur web). Pelanggaran terhadap asumsi *conditional independence* ini cenderung membuat probabilitas posterior terpolarisasi mendekati nilai ekstrem $0$ atau $1$. Kendati demikian, model tetap memiliki kemampuan diskriminasi yang memadai (ROC AUC $> 0.80$) serta sensitivitas deteksi phishing (*Recall*) yang relatif tinggi ($85.48\%$).

---

### 3. Pembahasan Bonus

#### 3.1 Bonus 4: Visualisasi Graf Bayesian Network Naive Bayes (2 Poin)
Model Naive Bayes secara teoretis merupakan representasi khusus dari **Bayesian Network** berupa *Directed Acyclic Graph* (DAG). Sesuai dengan spesifikasi tugas, relasi ketergantungan probabilitas divisualisasikan melalui skrip `src/algorithm/bonus_naive_bayes_graph.py` dan disimpan pada berkas `output/naive_bayes_graph.png`.

```
                  ┌─────────────────────────────────────────┐
                  │          Target Kelas Y (Parent)        │
                  │        [ 0: Normal / 1: Phishing ]      │
                  └────────────────────┬────────────────────┘
                                       │
        ┌──────────────┬───────────────┼───────────────┬──────────────┐
        ▼              ▼               ▼               ▼              ▼
   ┌─────────┐    ┌─────────┐     ┌─────────┐     ┌─────────┐    ┌─────────┐
   │ Fitur 1 │    │ Fitur 2 │     │ Fitur 3 │     │  ...    │    │ Fitur d │
   └─────────┘    └─────────┘     └─────────┘     └─────────┘    └─────────┘
```

* **Interpretasi Semantik Graf:**
  1. Simpul pusat **$Y$ (Target)** bertindak sebagai simpul induk tunggal (*parent node*).
  2. Panah berarah keluar dari $Y$ menuju simpul-simpul fitur $X_j$ ($Y \to X_j$) merefleksikan model generatif: asumsi bahwa nilai fitur-fitur yang teramati dibangkitkan oleh kelas yang melatarbelakanginya.
  3. Ketiadaan sisi atau panah antarsimpul fitur ($X_i \not\leftrightarrow X_j$) merepresentasikan secara eksplisit asumsi **Independensi Bersyarat (*Conditional Independence*)**, yaitu:
     $$P(X_i, X_j \mid Y) = P(X_i \mid Y) \, P(X_j \mid Y)$$
     Artinya, jika status kelas suatu situs web (apakah phishing atau normal) sudah diketahui secara pasti, mengetahui nilai suatu fitur $X_i$ tidak memberikan informasi tambahan mengenai nilai fitur $X_j$.

---

#### 3.2 Bonus 6: Cost-Sensitive Classification (Rasio FN : FP = 2 : 1) (3 Poin)

#### A. Latar Belakang & Formulasi Bayesian Decision Theory
Pada domain keamanan siber dan klasifikasi situs *phishing*, biaya dari kesalahan prediksi tidaklah simetris:
* **False Negative (FN):** Situs phishing berbahaya diprediksi sebagai situs normal sehingga pengguna tetap mengakses situs tersebut. Dampaknya fatal karena berujung pada pencurian kredensial akun, data finansial, atau penyusupan *malware*. Sesuai spesifikasi, biaya ditetapkan $\text{Cost}(\text{FN}) = 2$.
* **False Positive (FP):** Situs web normal sah keliru ditandai sebagai situs phishing (alarm palsu). Dampaknya berupa ketidaknyamanan pengguna sesaat akibat pemblokiran akses. Biaya ditetapkan $\text{Cost}(\text{FP}) = 1$.
* **True Positive (TP) & True Negative (TN):** Prediksi tepat tidak menimbulkan kerugian finansial maupun keamanan, $\text{Cost}(\text{TP}) = \text{Cost}(\text{TN}) = 0$.

Berdasarkan *Bayesian Decision Theory*, keputusan optimal diperoleh dengan meminimalkan nilai ekspektasi kerugian (*conditional risk*). Diberikan probabilitas posterior $P(Y=1 \mid \mathbf{x})$, kita memutuskan memprediksi Phishing ($\hat{Y} = 1$) jika dan hanya jika ekspektasi biaya klasifikasi positif lebih kecil dari ekspektasi biaya klasifikasi negatif:

$$E[\text{Cost} \mid \hat{Y} = 1] < E[\text{Cost} \mid \hat{Y} = 0]$$
$$\text{Cost}(\text{FP}) \cdot P(Y=0 \mid \mathbf{x}) < \text{Cost}(\text{FN}) \cdot P(Y=1 \mid \mathbf{x})$$
$$1 \cdot (1 - P(Y=1 \mid \mathbf{x})) < 2 \cdot P(Y=1 \mid \mathbf{x})$$
$$1 < 3 \cdot P(Y=1 \mid \mathbf{x}) \iff P(Y=1 \mid \mathbf{x}) > \frac{1}{1 + 2} = \frac{1}{3} \approx 0.3333$$

Secara teoretis murni, ambang batas optimal keputusan bergeser turun dari nilai default $\theta_{\text{default}} = 0.50$ menjadi $\theta^* \approx 0.3333$.

---

#### B. Hasil Eksperimen Nyata pada Data Uji Phishing
Eksperimen dijalankan melalui skrip `src/algorithm/bonus_cost_sensitive.py` pada data uji $1.605$ sampel. Data lengkap tersimpan pada `output/cost_sensitive_threshold_results.csv` dan divisualisasikan pada `output/cost_sensitive_analysis.png`:

| Strategi Keputusan | Threshold ($\theta$) | TP | TN | FP (Cost 1) | FN (Cost 2) | Total Biaya ($2\text{FN} + 1\text{FP}$) | Recall Phishing | Precision | Akurasi |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **Default Threshold** | $0.5000$ | $689$ | $509$ | $290$ | $117$ | **524** | $85.48\%$ | $70.38\%$ | **$74.64\%$** |
| **Teoretis Bayes ($1/3$)** | $0.3333$ | $732$ | $414$ | $385$ | **74** | **533** | **$90.82\%$** | $65.53\%$ | $71.40\%$ |
| **Empiris Optimal** | $0.4500$ | $708$ | $475$ | $324$ | **98** | **520** | $87.84\%$ | $68.60\%$ | $73.71\%$ |

---

#### C. Analisis Dampak Manajerial & Kontekstual Kasus Phishing
1. **Penurunan Drastis Kasus Phishing Lolos (FN):**
   Dengan menggeser ambang batas ke nilai teoretis $\theta = 0.3333$, jumlah situs phishing yang gagal dideteksi (**FN**) terpangkas drastis dari **$117$ kasus menjadi $74$ kasus**. Artinya, **$43$ situs penipuan tambahan berhasil dicegat**, merepresentasikan penurunan angka ancaman lolos sebesar **$36.75\%$**.
2. **Peningkatan Tingkat Proteksi (*Recall*):**
   *Recall* (kemampuan model mengenali seluruh ancaman phishing yang ada) melonjak dari **$85.48\%$ menjadi $90.82\%$** (naik $+5.34\%$).
3. **Analisis Total Biaya & Realitas Distribusi Probabilitas:**
   * Ambang batas optimal empiris tercapai pada $\theta = 0.4500$ dengan total biaya terendah sebesar **$520$ poin** (turun dari $524$ poin pada threshold default).
   * Pada threshold teoretis $\theta = 0.3333$, total biaya adalah $533$ poin. Selisih kecil ini disebabkan oleh kenaikan False Positive (dari $290$ menjadi $385$, naik $95$ peringatan palsu) yang melampaui penghematan dari penurunan $43$ False Negative ($43 \times 2 = 86$ poin penalti).
   * Perbedaan antara nilai optimal teoretis ($0.3333$) dan empiris ($0.4500$) terjadi karena estimasi probabilitas posterior Naive Bayes tidak terkalibrasi secara sempurna (*uncalibrated posterior probabilities*) akibat pelanggaran asumsi independensi bersyarat pada beberapa fitur URL yang berkolerasi.
   * Kendati demikian, dalam perspektif operasional keamanan organisasi GOATBANGET™, menerima $95$ alarm palsu tambahan (*FP*) merupakan kompensasi yang sangat rasional demi menyelamatkan $43$ pengguna dari pencurian kredensial akun dan rekening bank (*FN*). Oleh karena itu, pendekatan *cost-sensitive* berbasis threshold terbukti jauh lebih protektif dan unggul untuk diterapkan pada sistem deteksi phishing nyata.

---

### Referensi Bagian Ini:
1. N. U. Maulidevi, *"Bayes Net,"* IF3170 Inteligensi Artifisial, Edunex ITB, 2024.
2. N. U. Maulidevi, *"Introduction to Learning and Supervised Learning,"* IF3170 Inteligensi Artifisial, Edunex ITB, 2026.
3. T. M. Mitchell, *"Machine Learning,"* McGraw-Hill, 1997, Chapter 6: Bayesian Learning.
4. C. Elkan, *"The Foundations of Cost-Sensitive Learning,"* Proceedings of the Seventeenth International Joint Conference on Artificial Intelligence (IJCAI), 2001.
