"""Buat CSV rating dengan interaksi posisi: python -m src.algorithm.run_linear_regression_positions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .linear_regression import LinearRegressionGD
from .run_linear_regression import (
    DATA_DIR,
    MAX_ITER,
    ROOT,
    SEED,
    VALIDATION_FRACTION,
    _fit_preprocessing,
    _matrix,
    _score,
    _validate_submission,
)
from .utils import data_cleaning_bola, fit_bola_transformation, transform_bola_features


OUTPUT_PATH = ROOT / "src" / "kaggle_submission" / "submission_linear_regression_posisi.csv"
POSITION_FEATURES = (
    "potensi", "usia", "nilai_pasar", "gaji", "klausul_pelepasan",
    "umpan_silang", "penyelesaian", "akurasi_sundulan", "umpan_pendek", "tendangan_voli",
    "skill_dribel", "lengkung_bola", "akurasi_tendangan_bebas", "umpan_panjang", "kontrol_bola",
    "akselerasi", "kecepatan_sprint", "kelincahan", "reaksi", "keseimbangan",
    "kekuatan_tembakan", "lompatan", "stamina", "kekuatan", "tembakan_jarak_jauh",
    "agresivitas", "intersepsi", "posisi_mental", "visi", "penalti", "ketenangan",
    "kesadaran_menjaga", "tekel_berdiri", "tekel_meluncur",
    "kiper_menyelam", "kiper_menangkap", "kiper_menendang", "kiper_posisi", "kiper_refleks",
)
KEEPER_SKILLS = [name for name in POSITION_FEATURES if name.startswith("kiper_")]


def _position_features(players, state):
    base = transform_bola_features(players, state)
    base = base.loc[:, ~base.columns.str.startswith("posisi_utama_")]
    missing = players.drop(columns=["id", "target"], errors="ignore").isna()
    missing = missing.astype(float).add_prefix("kosong_")

    position = players["posisi_utama"]
    keeper_skills = players[KEEPER_SKILLS].median(axis=1)
    # Isi posisi yang kosong dengan Kiper jika statistik kipernya menonjol.
    position = position.mask(position.isna() & keeper_skills.gt(30), "Kiper")
    indicators = pd.get_dummies(position.fillna("Tidak diketahui"), prefix="posisi", dtype=float)

    skills = base.loc[:, list(POSITION_FEATURES)]
    interactions = [skills.mul(indicator, axis=0).add_prefix(f"{name}__")
                    for name, indicator in indicators.items()]
    return pd.concat([base, missing, indicators, *interactions], axis=1)


def _predict(training, evaluation):
    state = fit_bola_transformation(training)
    features = _position_features(training, state)
    features = features.loc[:, features.nunique().gt(1)]
    evaluation_features = _position_features(evaluation, state).reindex(columns=features.columns, fill_value=0)
    model = LinearRegressionGD(penalty="l2", alpha=0.0001, max_iter=MAX_ITER, tol=1e-3)
    model.fit(features, training["target"])
    if not model.converged_:
        raise RuntimeError("Regresi dengan interaksi posisi belum mencapai toleransi gradien.")
    return model.predict(evaluation_features)


def _compare(training, validation):
    X, state, columns = _fit_preprocessing(training)
    baseline = LinearRegressionGD(penalty="l1", alpha=0.001, max_iter=MAX_ITER).fit(X, training["target"])
    original = baseline.predict(_matrix(validation, state, columns))
    positions = _predict(training, validation)
    return pd.DataFrame.from_dict({
        "L1 lama": _score(validation["target"], original),
        "L2 interaksi posisi": _score(validation["target"], positions),
    }, orient="index")


def _evaluate(labeled):
    validation = labeled.sample(frac=VALIDATION_FRACTION, random_state=SEED)
    print("Split 80/20 (seed 42)", flush=True)
    print(_compare(labeled.drop(index=validation.index), validation).round(6).to_string(), flush=True)

    folds = []
    for fold, (train_indices, validation_indices) in enumerate(
        KFold(n_splits=5, shuffle=True, random_state=3070).split(labeled), start=1
    ):
        scores = _compare(labeled.iloc[train_indices], labeled.iloc[validation_indices])
        print(f"Fold {fold}\n{scores.round(6).to_string()}", flush=True)
        folds.append(scores)
    mean_scores = pd.concat(folds).groupby(level=0, sort=False).mean()
    print(f"Rata-rata 5 fold\n{mean_scores.round(6).to_string()}", flush=True)


def run(output_path=OUTPUT_PATH, *, evaluate=False):
    labeled = data_cleaning_bola(DATA_DIR / "train.csv", write=False)
    test = data_cleaning_bola(DATA_DIR / "test.csv", write=False)
    sample = pd.read_csv(DATA_DIR / "sample_submission.csv", dtype={"id": "string"})
    with threadpool_limits(limits=1, user_api="blas"):
        if evaluate:
            _evaluate(labeled)
        predictions = _predict(labeled, test)

    submission = pd.DataFrame({"id": test["id"], "target": predictions})
    submission = submission.set_index("id").reindex(sample["id"]).reset_index()
    _validate_submission(submission, sample, test["id"])
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False, float_format="%.17g", lineterminator="\n")
    saved = pd.read_csv(output_path, dtype={"id": "string"})
    _validate_submission(saved, sample, test["id"])
    np.testing.assert_allclose(saved["target"], submission["target"], rtol=1e-15, atol=0)
    print(f"CSV terverifikasi di {output_path} ({len(saved):,} baris).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--evaluate", action="store_true", help="Bandingkan dengan L1 lama pada split 80/20 dan 5 fold.")
    args = parser.parse_args()
    run(args.output, evaluate=args.evaluate)
