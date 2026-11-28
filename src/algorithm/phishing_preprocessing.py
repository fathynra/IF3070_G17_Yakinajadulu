from typing import TypedDict

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from pandas.api.types import is_numeric_dtype

DOMAIN_SENTINEL_COLUMNS: tuple[str, ...] = (
    "usia_domain", "durasi_registrasi_domain", "lalu_lintas_web", "peringkat_halaman",
)

DOCUMENTED_BINARY_COLUMNS: tuple[str, ...] = (
    "alamat_ip", "token_https", "domain_punycode", "port_nonstandar", "tld_di_path",
    "tld_di_subdomain", "subdomain_abnormal", "awalan_akhiran", "domain_acak",
    "layanan_pemendek", "ekstensi_path", "domain_di_merek", "merek_di_subdomain",
    "merek_di_path", "tld_mencurigakan", "laporan_statistik", "formulir_login",
    "favicon_eksternal", "penggunaan_iframe", "jendela_popup", "event_onmouseover",
    "klik_kanan", "judul_kosong", "domain_di_judul", "domain_dengan_copyright",
    "domain_terdaftar_whois", "catatan_dns", "indeks_google",
)


class PhishingPreprocessingParameters(TypedDict):
    feature_columns: tuple[str, ...]
    zero_one_columns: tuple[str, ...]
    fill_values: dict[str, float]


def validate_phishing_numeric_features(features: pd.DataFrame) -> None:
    """Validate numeric feature data without changing its values or column order."""
    if features.empty:
        raise ValueError("Fitur phishing kosong; berikan setidaknya satu sampel dan satu fitur.")
    if not features.columns.is_unique:
        raise ValueError("Nama kolom fitur phishing berulang; setiap fitur harus memiliki nama unik.")
    non_numeric: list[str] = [
        column for column in features.columns if not is_numeric_dtype(features[column])
    ]
    if non_numeric:
        raise TypeError(
            f"Baseline preprocessing ini menerima fitur numerik; kolom non-numerik: {non_numeric}. "
            "Tentukan representasi kategori sebelum menggunakan baseline ini."
        )
    matrix: NDArray[np.float64] = features.to_numpy(dtype=np.float64, na_value=np.nan)
    infinite_columns: list[str] = features.columns[np.isinf(matrix).any(axis=0)].tolist()
    if infinite_columns:
        raise ValueError(
            f"Fitur mengandung infinity pada kolom {infinite_columns}; periksa nilai sumbernya."
        )


def fit_phishing_preprocessing(training_features: pd.DataFrame) -> PhishingPreprocessingParameters:
    """Return median/mode parameters learned exclusively from numeric training features."""
    validate_phishing_numeric_features(training_features)
    empty_columns: list[str] = training_features.columns[
        training_features.isna().all()
    ].tolist()
    if empty_columns:
        raise ValueError(
            f"Kolom training seluruhnya kosong: {empty_columns}. "
            "Tentukan penanganan kolom sebelum menghitung imputasi."
        )

    zero_one_columns: tuple[str, ...] = tuple(
        column for column in training_features.columns
        if training_features[column].dropna().isin([0, 1]).all()
    )
    fill_values: dict[str, float] = {
        column: training_fill_statistic(
            training_features[column].dropna().to_numpy(dtype=np.float64)
        )
        for column in training_features.columns
    }
    return {
        "feature_columns": tuple(training_features.columns),
        "zero_one_columns": zero_one_columns,
        "fill_values": fill_values,
    }


def transform_phishing_features(
    features: pd.DataFrame,
    parameters: PhishingPreprocessingParameters,
) -> pd.DataFrame:
    """Return a filled feature matrix using saved training statistics, preserving its index."""
    validate_phishing_numeric_features(features)
    if tuple(features.columns) != parameters["feature_columns"]:
        raise ValueError(
            "Nama atau urutan fitur berbeda dari training. "
            f"Diharapkan {parameters['feature_columns']}; ditemukan {tuple(features.columns)}."
        )
    if set(parameters["fill_values"]) != set(parameters["feature_columns"]):
        raise ValueError("Parameter imputasi tidak lengkap; hitung ulang dari training split.")

    transformed: pd.DataFrame = features.fillna(parameters["fill_values"]).astype(np.float64)
    if not np.isfinite(transformed.to_numpy()).all():
        raise ValueError("Hasil preprocessing masih mengandung NaN atau infinity; periksa parameter imputasi.")
    return transformed


def clean_domain_sentinels(features: pd.DataFrame) -> pd.DataFrame:
    """Replace the four documented unavailable -1 codes with NaN in a new dataframe."""
    replacements: dict[str, pd.Series] = {
        column: features[column].mask(features[column].eq(-1))
        for column in DOMAIN_SENTINEL_COLUMNS
    }
    return features.assign(**replacements)


def clean_documented_binary_codes(features: pd.DataFrame) -> pd.DataFrame:
    """Mark values outside documented 0/1 codes as missing, without guessing their meaning."""
    replacements: dict[str, pd.Series] = {
        column: features[column].where(features[column].isin([0, 1]))
        for column in DOCUMENTED_BINARY_COLUMNS
    }
    return features.assign(**replacements)


def prepare_all_cleaned(features: pd.DataFrame) -> pd.DataFrame:
    """Apply both documented sentinel handling and explicit binary-domain cleaning."""
    return clean_documented_binary_codes(clean_domain_sentinels(features))


def training_fill_statistic(values: NDArray[np.float64]) -> float:
    """Return the DTL binary mode or numeric median from nonmissing training values."""
    if values.size == 0:
        raise ValueError("Kolom training seluruhnya kosong; imputasi tidak dapat dipelajari.")
    if not np.isfinite(values).all():
        raise ValueError("Statistik imputasi menerima nilai training finite tanpa NaN saja.")
    if np.isin(values, [0.0, 1.0]).all():
        unique_values: NDArray[np.float64]
        counts: NDArray[np.int64]
        unique_values, counts = np.unique(values, return_counts=True)
        return float(unique_values[np.argmax(counts)])
    return float(np.median(values))


def signed_log1p(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compress magnitudes with a fixed monotone transform, preserving finite signs."""
    if not np.isfinite(values).all():
        raise ValueError("Transformasi signed log1p memerlukan nilai finite tanpa NaN.")
    return np.sign(values) * np.log1p(np.abs(values))
