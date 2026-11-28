import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd


def _write_cleaned_csv(data, filepath):
    source = Path(filepath)
    output = source.with_name(f"{source.stem}_clean.csv")
    with TemporaryDirectory(dir=output.parent) as directory:
        temporary_output = Path(directory) / output.name
        data.to_csv(temporary_output, index=False, encoding="utf-8")
        temporary_output.replace(output)


def save_model(model, filepath):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "wb") as file:
        pickle.dump(model, file)


def load_model(filepath):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"File model tidak ditemukan: {filepath}")

    with open(filepath, "rb") as file:
        return pickle.load(file)


def data_cleaning_phishing(filepath):
    df = pd.read_csv(filepath, dtype={"id": "string"}, na_values=["?"])

    binary_columns = {
        "alamat_ip", "token_https", "domain_punycode", "port_nonstandar",
        "tld_di_path", "tld_di_subdomain", "subdomain_abnormal",
        "awalan_akhiran", "domain_acak", "layanan_pemendek", "ekstensi_path",
        "domain_di_merek", "merek_di_subdomain", "merek_di_path",
        "tld_mencurigakan", "laporan_statistik", "formulir_login",
        "favicon_eksternal", "penggunaan_iframe", "jendela_popup",
        "event_onmouseover", "klik_kanan", "judul_kosong",
        "domain_di_judul", "domain_dengan_copyright",
        "domain_terdaftar_whois", "catatan_dns", "indeks_google",
    }

    ratio_columns = {
        "rasio_digit_url", "rasio_digit_host",
        "rasio_hyperlink_internal", "rasio_hyperlink_eksternal",
        "rasio_redirect_eksternal", "rasio_error_eksternal",
    }

    percentage_columns = {
        "tautan_dalam_tag", "rasio_media_internal",
        "rasio_media_eksternal", "anchor_aman",
    }

    average_columns = {"rata_kata_mentah", "rata_kata_host", "rata_kata_path"}

    for column in df.columns.drop(["id", "target"], errors="ignore"):
        values = pd.to_numeric(df[column], errors="coerce")
        values = values.replace([float("inf"), float("-inf")], float("nan"))

        if column in binary_columns:
            valid = values.isin([0, 1])
        elif column in ratio_columns:
            valid = values.between(0, 1)
        elif column in percentage_columns:
            valid = values.between(0, 100)
        elif column in average_columns:
            valid = values.ge(0)
        else:
            valid = values.ge(0) & values.mod(1).eq(0)

        df[column] = values.where(valid)

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        df = df.loc[target.isin([0, 1])].copy()
        df["target"] = target.loc[df.index].astype(int)
        df = df.drop_duplicates()
    else:
        if "id" not in df.columns:
            raise ValueError("Kolom 'id' tidak ditemukan.")
        if df["id"].isna().any() or df["id"].duplicated().any():
            raise ValueError("Terdapat 'id' duplikat.")

    df = df.reset_index(drop=True)
    _write_cleaned_csv(df, filepath)
    return df


def data_cleaning_bola(filepath, *, write=True):
    df = pd.read_csv(
        filepath,
        dtype={"id": "string"},
        na_values=["?"],
    )

    if "id" not in df.columns:
        raise ValueError("Kolom 'id' tidak ditemukan.")

    df["id"] = df["id"].str.strip()
    if df["id"].isna().any() or df["id"].isin(["", "?"]).any():
        raise ValueError("Setiap pemain harus memiliki 'id'.")

    categorical_columns = {"posisi_utama", "kaki_dominan", "tipe_badan"}
    money_columns = {"nilai_pasar", "gaji", "klausul_pelepasan"}
    rating_columns = {"kaki_lemah", "gerakan_skill", "reputasi_internasional"}

    for column in df.columns.drop(["id", "target"], errors="ignore"):
        if column in categorical_columns:
            values = df[column].astype("string").str.strip()
            df[column] = values.replace(["", "?"], pd.NA)
            continue

        values = df[column]
        if column in money_columns:
            values = values.astype("string").str.strip()
            # Ubah "2,116,922" menjadi "2116922" jika format ribuannya valid.
            grouped = values.str.fullmatch(r"\d{1,3}(,\d{3})+(\.\d+)?", na=False)
            values = values.where(~grouped, values.str.replace(",", "", regex=False))

        values = pd.to_numeric(values, errors="coerce")
        values = values.replace([float("inf"), float("-inf")], float("nan"))

        if column in rating_columns:
            valid = values.isin([1, 2, 3, 4, 5])
        elif column in {"usia", "tinggi_cm", "berat_kg", "level_liga"}:
            valid = values.gt(0)
        else:
            valid = values.ge(0)

        df[column] = values.where(valid)

    if "target" in df.columns:
        target = pd.to_numeric(df["target"], errors="coerce")
        valid_target = target.between(47, 91)
        df = df.loc[valid_target].copy()
        df["target"] = target.loc[df.index]
        df = df.drop_duplicates()

    if df["id"].duplicated().any():
        raise ValueError("Terdapat 'id' duplikat.")

    df = df.reset_index(drop=True)
    if write:
        _write_cleaned_csv(df, filepath)
    return df


def _fit_numeric(train, clip_columns):
    columns = train.columns.drop(["id", "target"], errors="ignore")
    numeric = train[columns]
    medians = numeric.median().fillna(0)
    filled = numeric.fillna(medians)
    candidates = numeric.loc[:, numeric.columns.intersection(clip_columns)]
    quartiles = candidates.quantile([0.25, 0.75])
    q1, q3 = quartiles.loc[0.25], quartiles.loc[0.75]
    iqr = (q3 - q1).loc[lambda values: values.gt(0)]
    lower = q1[iqr.index] - 1.5 * iqr
    upper = q3[iqr.index] + 1.5 * iqr
    filled[iqr.index] = filled[iqr.index].clip(lower, upper, axis=1)
    means = filled.mean()
    scales = filled.std(ddof=0).replace(0, 1)

    return medians, lower, upper, means, scales


def _apply_numeric(frame, state, scale):
    medians, lower, upper, means, scales = state
    values = frame.loc[:, medians.index].fillna(medians).astype(float)
    values[lower.index] = values[lower.index].clip(lower, upper, axis=1)
    return (values - means) / scales if scale else values


def _transform_numeric(train, evaluation, scale, clip_columns):
    state = _fit_numeric(train, clip_columns)
    return tuple(_apply_numeric(frame, state, scale) for frame in (train, *evaluation))


def data_transformation_phishing(train, *evaluation, scale=True):
    """Engineer URL features, impute, clip outliers, and optionally scale."""
    frames = []
    for frame in (train, *evaluation):
        if {"panjang_hostname", "panjang_url"}.issubset(frame.columns):
            url_length = frame["panjang_url"].where(frame["panjang_url"].gt(0))
            frame = frame.assign(rasio_hostname_url=frame["panjang_hostname"] / url_length)
        frames.append(frame)
    numeric_train, *numeric_evaluation = frames
    clip_columns = ["panjang_url", "panjang_hostname", "jumlah_hyperlink"]
    return _transform_numeric(numeric_train, numeric_evaluation, scale, clip_columns)


BOLA_CATEGORIES = ["posisi_utama", "kaki_dominan", "tipe_badan"]


def _bola_numeric_features(frame):
    features = frame.drop(columns=BOLA_CATEGORIES)
    if {"tinggi_cm", "berat_kg"}.issubset(features.columns):
        height_metres = features["tinggi_cm"].where(features["tinggi_cm"].gt(0)) / 100
        features["indeks_massa_tubuh"] = features["berat_kg"] / height_metres.pow(2)
    monetary = features.columns.intersection(["nilai_pasar", "gaji", "klausul_pelepasan"])
    features[monetary] = np.log1p(features[monetary])
    return features


def _encode_bola(frame, fill_values):
    values = frame[BOLA_CATEGORIES].astype("string").fillna(fill_values)
    values = ("nilai:" + values).fillna("kosong")
    return pd.get_dummies(values, dtype=float)


def fit_bola_transformation(train):
    """Learn numeric statistics, category modes, and feature order from training rows."""
    clip_columns = ["tinggi_cm", "berat_kg", "indeks_massa_tubuh"]
    numeric = _fit_numeric(_bola_numeric_features(train), clip_columns)
    modes = train[BOLA_CATEGORIES].astype("string").mode()
    fill_values = (
        modes.iloc[0].dropna() if not modes.empty else pd.Series(dtype="string")
    )
    return numeric, fill_values, _encode_bola(train, fill_values).columns


def transform_bola_features(frame, state, *, scale=True):
    """Transform a cleaned frame with training statistics and one-hot columns."""
    numeric, fill_values, category_columns = state
    numbers = _apply_numeric(_bola_numeric_features(frame), numeric, scale)
    indicators = _encode_bola(frame, fill_values).reindex(columns=category_columns, fill_value=0)
    return pd.concat([numbers, indicators], axis=1)


def data_transformation_bola(train, *evaluation, scale=True):
    """Transform numeric features and one-hot encode player categories."""
    state = fit_bola_transformation(train)
    return tuple(
        transform_bola_features(frame, state, scale=scale) for frame in (train, *evaluation)
    )


def _select_features(X_train, y_train, evaluation, top_k):
    if not X_train.index.equals(y_train.index):
        raise ValueError("Indeks X_train dan y_train harus sama.")
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError("top_k harus berupa bilangan bulat positif.")
    columns = X_train.columns[X_train.nunique().gt(1)]
    if columns.empty:
        raise ValueError("Data latih tidak memiliki fitur yang bervariasi.")
    if top_k is not None:
        scores = X_train[columns].corrwith(y_train).abs().fillna(0)
        columns = scores.sort_values(ascending=False, kind="stable").index[:top_k]
    return tuple(frame.loc[:, columns].copy() for frame in (X_train, *evaluation))


def feature_selection_phishing(X_train, y_train, *evaluation, top_k=None):
    """Remove constants and optionally rank features by point-biserial correlation."""
    return _select_features(X_train, y_train, evaluation, top_k)


def feature_selection_bola(X_train, y_train, *evaluation, top_k=None):
    """Remove constants and optionally rank features by Pearson correlation."""
    return _select_features(X_train, y_train, evaluation, top_k)


def _reduce_dimensions(X_train, evaluation, variance):
    if not 0 < variance <= 1:
        raise ValueError("variance harus lebih dari 0 dan maksimal 1.")
    matrix = X_train.to_numpy(dtype=float)
    if matrix.size == 0:
        raise ValueError("PCA memerlukan baris dan fitur pada data latih.")
    mean = matrix.mean(axis=0)
    _, singular_values, directions = np.linalg.svd(matrix - mean, full_matrices=False)
    explained = singular_values ** 2
    if not explained.sum():
        raise ValueError("PCA memerlukan fitur yang bervariasi.")
    cumulative = np.cumsum(explained) / explained.sum()
    count = min(len(directions), np.searchsorted(cumulative, variance) + 1)
    components = directions[:count]
    columns = [f"PC{i}" for i in range(1, count + 1)]
    return tuple(
        pd.DataFrame(
            (frame[X_train.columns].to_numpy(dtype=float) - mean) @ components.T,
            index=frame.index,
            columns=columns,
        )
        for frame in (X_train, *evaluation)
    )


def dimensionality_reduction_phishing(X_train, *evaluation, variance=0.95):
    """Fit PCA on phishing training features and project each split."""
    return _reduce_dimensions(X_train, evaluation, variance)


def dimensionality_reduction_bola(X_train, *evaluation, variance=0.95):
    """Fit PCA on player training features and project each split."""
    return _reduce_dimensions(X_train, evaluation, variance)


def balance_training_phishing(X_train, y_train, *, seed=42):
    """Randomly oversample the minority class in the training split."""
    if not X_train.index.equals(y_train.index) or y_train.empty or y_train.isna().any():
        raise ValueError("X_train dan y_train harus sejajar dan target harus terisi.")
    groups = y_train.groupby(y_train).indices.values()
    largest = max(map(len, groups))
    rng = np.random.default_rng(seed)
    positions = list(range(len(y_train)))
    for group in groups:
        positions.extend(rng.choice(group, size=largest - len(group), replace=True))
    positions = rng.permutation(positions)
    return (
        X_train.iloc[positions].reset_index(drop=True),
        y_train.iloc[positions].reset_index(drop=True),
    )


def _save_player_correlation_heatmap(train, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    numeric = train.drop(columns="id", errors="ignore").select_dtypes(include="number")
    correlation = numeric.corr(method="pearson")
    values = correlation.to_numpy()
    mask = np.triu(np.ones(values.shape, dtype=bool), k=1)
    matrix = np.ma.array(values, mask=mask | ~np.isfinite(values))

    figure = Figure(figsize=(16, 14), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    heatmap = axis.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1)
    ticks = range(len(correlation.columns))
    axis.set_xticks(ticks, correlation.columns, rotation=90, fontsize=8)
    axis.set_yticks(ticks, correlation.index, fontsize=8)
    axis.set_title("Korelasi Pearson pada data latih pemain bola")
    figure.colorbar(heatmap, ax=axis, shrink=0.75, label="Korelasi Pearson")
    figure.savefig(output, dpi=160)


def prepare_data(
    train, *evaluation, dataset, top_k=20, variance=0.95, seed=42, heatmap_path=None
):
    """Prepare cleaned splits together and return each stage and final train labels."""
    stages = {
        "phishing": (
            data_transformation_phishing,
            feature_selection_phishing,
            dimensionality_reduction_phishing,
        ),
        "bola": (
            data_transformation_bola,
            feature_selection_bola,
            dimensionality_reduction_bola,
        ),
    }
    if dataset not in stages:
        raise ValueError("dataset harus 'phishing' atau 'bola'.")
    transform, select, reduce = stages[dataset]
    y_train = train["target"]
    transformed = transform(train, *evaluation)
    selected = select(transformed[0], y_train, *transformed[1:], top_k=top_k)
    reduced = reduce(*selected, variance=variance)
    X_train = reduced[0]
    if dataset == "phishing":
        X_train, y_train = balance_training_phishing(X_train, y_train, seed=seed)
    if dataset == "bola" and heatmap_path is not None:
        _save_player_correlation_heatmap(train, heatmap_path)
    return {
        "transformation": transformed,
        "selection": selected,
        "reduction": reduced,
        "X_train": X_train,
        "y_train": y_train,
    }
