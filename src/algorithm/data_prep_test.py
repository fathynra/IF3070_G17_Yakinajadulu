import argparse
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd

from utils import (
    data_cleaning_bola,
    data_cleaning_phishing,
    prepare_data,
)


DATASET_DIR = Path(__file__).resolve().parents[1] / "dataset"


class DataPrepTest(unittest.TestCase):
    def test_phishing_training_cleaning(self):
        source = (
            "id,alamat_ip,rasio_digit_url,usia_domain,target\n"
            "001,1,0.2,12,1\n"
            "001,1,0.2,12,1\n"
            "002,2,1.5,-1,0\n"
            "003,0,?,10,2\n"
            "004,0,0.1,10,\n"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text(source, encoding="utf-8")
            original_bytes = path.read_bytes()
            cleaned = data_cleaning_phishing(path)
            exported = pd.read_csv(path.with_name("train_clean.csv"), dtype={"id": "string"})
            pd.testing.assert_frame_equal(exported, cleaned, check_dtype=False)
            data_cleaning_phishing(path)
            self.assertEqual(path.read_bytes(), original_bytes)

        self.assertEqual(cleaned["id"].tolist(), ["001", "002"])
        self.assertEqual(cleaned["target"].tolist(), [1, 0])
        self.assertEqual(cleaned.loc[0, "rasio_digit_url"], 0.2)
        features = ["alamat_ip", "rasio_digit_url", "usia_domain"]
        self.assertTrue(cleaned.loc[1, features].isna().all())

    def test_player_training_cleaning(self):
        source = (
            "id,nilai_pasar,kaki_lemah,usia,tipe_badan,target\n"
            '001,"2,116,922",5,35, Normal (185+) ,47\n'
            '001,"2,116,922",5,35, Normal (185+) ,47\n'
            "002,?,6,0, ?,91\n"
            "003,500,1,20,Kurus,92\n"
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.csv"
            path.write_text(source, encoding="utf-8")
            original_bytes = path.read_bytes()
            cleaned = data_cleaning_bola(path)
            exported = pd.read_csv(path.with_name("train_clean.csv"), dtype={"id": "string"})
            pd.testing.assert_frame_equal(
                exported.astype({"tipe_badan": "string"}), cleaned, check_dtype=False
            )
            self.assertEqual(path.read_bytes(), original_bytes)

        self.assertEqual(cleaned["id"].tolist(), ["001", "002"])
        self.assertEqual(cleaned["target"].tolist(), [47, 91])
        self.assertEqual(cleaned.loc[0, "nilai_pasar"], 2116922)
        self.assertEqual(cleaned.loc[0, "tipe_badan"], "Normal (185+)")
        features = ["nilai_pasar", "kaki_lemah", "usia", "tipe_badan"]
        self.assertTrue(cleaned.loc[1, features].isna().all())

    def test_real_test_files_keep_ids_and_order(self):
        datasets = [
            ("klasifikasi_phishing", data_cleaning_phishing),
            ("prediksi_bola", data_cleaning_bola),
        ]
        for dataset, clean in datasets:
            with self.subTest(dataset=dataset):
                path = DATASET_DIR / dataset / "test.csv"
                original_ids = pd.read_csv(path, usecols=["id"], dtype="string")
                with TemporaryDirectory() as directory:
                    copied_path = Path(directory) / path.name
                    copyfile(path, copied_path)
                    clean(copied_path)
                    cleaned = pd.read_csv(
                        copied_path.with_name("test_clean.csv"), dtype={"id": "string"}
                    )

                self.assertListEqual(cleaned["id"].tolist(), original_ids["id"].tolist())
                self.assertTrue(cleaned["id"].is_unique)
                self.assertNotIn("target", cleaned.columns)

    def test_real_data_cleaning_summary(self):
        datasets = [
            ("klasifikasi_phishing", data_cleaning_phishing),
            ("prediksi_bola", data_cleaning_bola),
        ]
        print("\nRingkasan data cleaning")
        print(f"{'Dataset/file':<36} {'Awal':>6} {'Dihapus':>8} {'Berubah':>8}")
        for dataset, clean in datasets:
            for filename in ("train.csv", "test.csv"):
                with self.subTest(dataset=dataset, filename=filename):
                    path = DATASET_DIR / dataset / filename
                    original = pd.read_csv(path, dtype={"id": "string"})
                    with TemporaryDirectory() as directory:
                        copied_path = Path(directory) / path.name
                        copyfile(path, copied_path)
                        cleaned = clean(copied_path)
                    self.assertTrue(original["id"].is_unique)
                    self.assertTrue(cleaned["id"].is_unique)

                    after = cleaned.set_index("id")
                    before = original.set_index("id").loc[after.index]
                    changed = pd.Series(False, index=after.index)
                    for column in after:
                        values = before[column]
                        comparable = values
                        if pd.api.types.is_numeric_dtype(after[column]):
                            comparable = pd.to_numeric(values, errors="coerce")
                        equal = comparable.eq(after[column]).fillna(False)
                        both_missing = values.isna() & after[column].isna()
                        changed |= ~(equal | both_missing)

                    removed = len(original) - len(cleaned)
                    print(
                        f"{dataset + '/' + filename:<36} {len(original):>6} "
                        f"{removed:>8} {changed.sum():>8}"
                    )


def main():
    datasets = {
        "phishing": data_cleaning_phishing,
        "bola": data_cleaning_bola,
    }
    parser = argparse.ArgumentParser(description="Jalankan preprocessing untuk satu CSV berlabel.")
    parser.add_argument("csv", type=Path, help="Path CSV yang memiliki kolom target")
    parser.add_argument("dataset", choices=datasets, help="Jenis dataset")
    args = parser.parse_args()

    try:
        columns = pd.read_csv(args.csv, nrows=0).columns
    except (OSError, ValueError) as error:
        parser.error(f"CSV tidak bisa dibaca: {error}")
    if "target" not in columns:
        parser.error("CSV harus memiliki kolom 'target' untuk menjalankan seleksi fitur.")

    labeled = datasets[args.dataset](args.csv)
    if args.dataset == "phishing":
        validation = labeled.groupby("target").sample(frac=0.2, random_state=42)
    else:
        validation = labeled.sample(frac=0.2, random_state=42)
    train = labeled.drop(index=validation.index)
    if train.empty or validation.empty:
        parser.error("Jumlah baris berlabel terlalu sedikit untuk pembagian train dan validasi.")

    heatmap = None
    if args.dataset == "bola":
        heatmap = args.csv.with_name(f"{args.csv.stem}_correlation_heatmap.png")
    prepared = prepare_data(train, validation, dataset=args.dataset, heatmap_path=heatmap)

    output = args.csv.with_name(f"{args.csv.stem}_clean.csv")
    print(f"\nDataset          {args.dataset}")
    print(f"Cleaning         {len(labeled)} baris berlabel")
    print(f"CSV hasil        {output}")
    print("Tahap            Train         Validasi")
    for stage, frames in (
        ("Transformasi", prepared["transformation"]),
        ("Seleksi fitur", prepared["selection"]),
        ("PCA", prepared["reduction"]),
    ):
        train_shape, val_shape = [f"{len(frame)} x {len(frame.columns)}" for frame in frames]
        print(f"{stage:<17}{train_shape:<14}{val_shape}")
    if args.dataset == "phishing":
        before = train["target"].value_counts().sort_index().to_dict()
        after = prepared["y_train"].value_counts().sort_index().to_dict()
        print(f"Kelas train      {before} -> {after} setelah oversampling")
    if heatmap is not None:
        print(f"Heatmap          {heatmap}")


if __name__ == "__main__":
    main()

# cara pemanggilan
# python -B src/algorithm/data_prep_test.py src/dataset/prediksi_bola/train.csv bola
# python -B src/algorithm/data_prep_test.py src/dataset/klasifikasi_phishing/train.csv phishing
