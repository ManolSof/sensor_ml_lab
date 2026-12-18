from typing import List
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.sensor_sim import apply_imperfections, compute_channel_bounds


def _make_models(random_state: int = 42) -> dict:
    """Δημιουργεί τα Pipelines για KNN και Random Forest (αποφυγή data leakage)."""
    return {
        # Ο KNN χρειάζεται StandardScaler γιατί βασίζεται σε αποστάσεις
        "KNN": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100, random_state=random_state, n_jobs=-1
                    ),
                ),
            ]
        ),
    }


def compare_knn_rf(
    df: pd.DataFrame,
    sensor_cols: List[str],
    target_col: str,
    use_noise: bool,
    snr_db: float,
    use_adc: bool,
    adc_bits: int,
    degrade_train: bool = False,
    test_size: float = 0.2,
    random_state: int = 42,
) -> pd.DataFrame:
    """Συγκρίνει KNN και Random Forest πριν (Αρχικά) και μετά (Τροποποιημένα)."""
    # Προετοιμασία X (αισθητήρες) και y (κλάση)
    clean_df = df[sensor_cols + [target_col]].dropna(subset=[target_col]).copy()
    X = clean_df[sensor_cols]
    y = clean_df[target_col]

    # Κοινός διαχωρισμός Train/Test (80/20) με διατήρηση αναλογίας κλάσεων όπου γίνεται
    class_counts = y.value_counts()
    can_stratify = (class_counts.min() >= 2) and (
        int(len(y) * test_size) >= len(class_counts)
    )
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if can_stratify else None,
    )

    # Όρια ADC μόνο από το Train set και εφαρμογή ατελειών στο Test (και προαιρετικά στο Train)
    bounds = compute_channel_bounds(X_train, sensor_cols)
    X_test_deg = apply_imperfections(
        X_test,
        sensor_cols=sensor_cols,
        use_noise=use_noise,
        snr_db=snr_db,
        use_adc=use_adc,
        adc_bits=adc_bits,
        bounds=bounds,
        random_state=random_state + 1,
    )

    if degrade_train:
        X_train_deg = apply_imperfections(
            X_train,
            sensor_cols=sensor_cols,
            use_noise=use_noise,
            snr_db=snr_db,
            use_adc=use_adc,
            adc_bits=adc_bits,
            bounds=bounds,
            random_state=random_state,
        )
    else:
        X_train_deg = X_train.copy()

    rows = []

    # 1. Αξιολόγηση ΠΡΙΝ (Αρχικά / Baseline)
    for name, model in _make_models(random_state).items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rows.append(
            {
                "Αλγόριθμος": name,
                "Δεδομένα": "Πριν (Αρχικά)",
                "Accuracy": accuracy_score(y_test, preds),
                "F1-score": f1_score(y_test, preds, average="weighted", zero_division=0),
            }
        )

    # 2. Αξιολόγηση ΜΕΤΑ (Τροποποιημένα με θόρυβο/ADC)
    for name, model in _make_models(random_state).items():
        model.fit(X_train_deg, y_train)
        preds = model.predict(X_test_deg)
        rows.append(
            {
                "Αλγόριθμος": name,
                "Δεδομένα": "Μετά (Τροποποιημένα)",
                "Accuracy": accuracy_score(y_test, preds),
                "F1-score": f1_score(y_test, preds, average="weighted", zero_division=0),
            }
        )

    return pd.DataFrame(rows)