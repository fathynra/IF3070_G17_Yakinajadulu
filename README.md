# Tugas Besar 2

# IF3070 Dasar Inteligensi Artifisial 2026/2027

## Deskripsi

Tugas Besar 2 IF3070 menerapkan **Supervised Learning** untuk
menyelesaikan permasalahan klasifikasi dan regresi menggunakan data.
Pendekatan yang digunakan adalah implementasi beberapa algoritma
*Machine learning* *from scratch* dan menggunakan *library* Scikit-learn
sebagai pembanding. Algoritma yang digunakan meliputi Decision Tree
Learning (DTL), K-Nearest Neighbors (KNN), Naive Bayes, dan Linear
Regression.

## Dataset

Terdapat dua dataset yang digunakan dalam pengerjaan tugas ini:

-   **Klasifikasi Phishing:** Digunakan untuk mengidentifikasi apakah
    suatu situs termasuk phishing berdasarkan fitur URL dan
    karakteristik halaman.
-   **Regresi Sepak Bola:** Digunakan untuk memprediksi rating pemain
    sepak bola berdasarkan profil dan atribut statistik pemain.

## Tahapan Pengerjaan

Beberapa tahapan yang dilakukan dalam pengerjaan tugas ini meliputi:

1.  **Data Cleaning**
2.  **Data Transformation**
3.  **Feature Selection**
4.  **Modeling**
5.  **Kaggle Submission**

## Struktur Repository

``` text
IF3070_G17_Yakinajadulu/
├── src/          # Source code dan notebook pengerjaan
├── docs/         # Laporan tugas besar dalam format PDF
├── output/       # Hasil eksperimen dan visualisasi
└── README.md     # Dokumentasi repository
```

## Cara Menjalankan Kode Secara Lokal

### 1. Clone Repository

``` bash
git clone https://github.com/larashtm/IF3070_G17_Yakinajadulu.git
```

### 2. Masuk ke Folder Repository

``` bash
cd IF3070_G17_Yakinajadulu
```

### 3. Install Dependencies

Pastikan Python sudah terinstal, kemudian install library yang
diperlukan:

``` bash
pip install numpy pandas scikit-learn matplotlib seaborn jupyter
```

### 4. Jalankan Notebook

Masuk ke folder `src`:

``` bash
cd src
```

Jalankan file Jupyter Notebook.


## Authors

  -----------------------------------------------------------------------
  No                Nama              NIM               Kontribusi
  ----------------- ----------------- ----------------- -----------------
  1                 **Fathimah        18223052          Implementasi dan
                    Nurhumaida                          evaluasi KNN
                    Ramadhani**                         (from scratch dan
                                                        scikit-learn),
                                                        serta Utils

  2                 **Laras Hati      18223118          Implementasi
                    Mahendra**                          Gaussian Naive
                                                        Bayes,
                                                        Cost-Sensitive
                                                        Classification,
                                                        dan Bayesian
                                                        Network

  3                 **Daniel          18224114          Data
                    Wicaksana                           preprocessing
                    Godjali**                           

  4                 **Muhammad Arkan  18224116          Implementasi dan
                    Dhaifullah**                        evaluasi Linear
                                                        Regression (from
                                                        scratch dan
                                                        scikit-learn)

  5                 **Tyara Penelope  18224122          Data
                    Lumban Gaol**                       preprocessing,
                                                        implementasi dan
                                                        evaluasi DTL
                                                        (from scratch dan
                                                        scikit-learn),
                                                        serta visualisasi
  -----------------------------------------------------------------------

------------------------------------------------------------------------

Institut Teknologi Bandung (ITB)\
IF3070 Dasar Inteligensi Artifisial\
2026/2027
