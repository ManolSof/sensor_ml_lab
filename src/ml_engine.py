import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.sensor_sim import apply_imperfections, compute_channel_bounds


def build_models(random_state=42):
    # StandardScaler μόνο στον KNN επειδή βασίζεται σε αποστάσεις
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, random_state=random_state
        ),
    }


def compare_knn_rf(
    df,
    sensor_cols,
    target_col,
    use_noise,
    snr_db,
    use_adc,
    adc_bits,
    degrade_train=False,
    test_size=0.2,
    random_state=42,
):
    clean_df = df[sensor_cols + [target_col]].dropna().copy()
    X = clean_df[sensor_cols]
    y = clean_df[target_col]

    stratify_target = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify_target
    )

    # Όρια ADC μόνο από το train set
    bounds = compute_channel_bounds(X_train, sensor_cols)
    X_test_deg = apply_imperfections(
        X_test,
        sensor_cols,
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
            sensor_cols,
            use_noise=use_noise,
            snr_db=snr_db,
            use_adc=use_adc,
            adc_bits=adc_bits,
            bounds=bounds,
            random_state=random_state,
        )
    else:
        X_train_deg = X_train

    rows = []
    for label, train_data, test_data in [
        ("Πριν (Αρχικά)", X_train, X_test),
        ("Μετά (Τροποποιημένα)", X_train_deg, X_test_deg),
    ]:
        for name, model in build_models(random_state).items():
            model.fit(train_data, y_train)
            preds = model.predict(test_data)
            rows.append({
                "Αλγόριθμος": name,
                "Δεδομένα": label,
                "Accuracy": accuracy_score(y_test, preds),
                "F1-score": f1_score(y_test, preds, average="weighted", zero_division=0),
            })

    return pd.DataFrame(rows)