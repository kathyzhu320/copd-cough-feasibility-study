"""Small, inspectable baseline for the public Cough-COPD dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


SEED = 42
AUDIO_SUFFIXES = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
POSITIVE_DIRS = {"copd"}
NEGATIVE_DIRS = {"healthy", "health", "control", "normal", "non-copd"}
TRAIN_DIRS = {"train", "training"}
TEST_DIRS = {"test", "testing"}


def _normalized_part(part: str) -> str:
    return part.casefold().replace("_", "-").replace(" ", "-")


def _match_path(path: Path, names: set[str]) -> bool:
    return any(_normalized_part(part) in names for part in path.parts[:-1])


def scan_dataset(data_dir: Path) -> pd.DataFrame:
    """Index recordings using only explicit class and split directory names."""
    paths = sorted(
        path for path in data_dir.rglob("*")
        if path.is_file() and path.suffix.casefold() in AUDIO_SUFFIXES
    )
    if not paths:
        raise FileNotFoundError(f"No supported audio files found under {data_dir}")

    rows = []
    unresolved = []
    for path in paths:
        relative = path.relative_to(data_dir)
        positive = _match_path(relative, POSITIVE_DIRS)
        negative = _match_path(relative, NEGATIVE_DIRS)
        train = _match_path(relative, TRAIN_DIRS)
        test = _match_path(relative, TEST_DIRS)
        if positive == negative or train == test:
            unresolved.append(str(relative))
            continue
        rows.append({
            "path": path,
            "relative_path": str(relative),
            "label": int(positive),
            "split": "train" if train else "test",
        })

    if unresolved:
        examples = "\n".join(unresolved[:8])
        raise ValueError(
            "Could not infer a unique class and official split from every path. "
            "Inspect the archive before changing the directory mapping.\n" + examples
        )

    manifest = pd.DataFrame(rows)
    counts = manifest.groupby(["split", "label"]).size()
    if any(counts.get((split, label), 0) == 0 for split in ("train", "test") for label in (0, 1)):
        raise ValueError(f"Both classes are required in both splits. Found:\n{counts}")
    return manifest


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _mean_std(values: np.ndarray, name: str) -> dict[str, float]:
    return {f"{name}_mean": float(np.mean(values)), f"{name}_std": float(np.std(values))}


def extract_recording(path: Path, target_sr: int = 16_000) -> dict[str, float | str]:
    """Extract clip-level summaries without adding recording duration to the audio model."""
    signal, sr = librosa.load(path, sr=target_sr, mono=True)
    if signal.size == 0 or not np.all(np.isfinite(signal)):
        raise ValueError("empty or non-finite audio")

    features: dict[str, float | str] = {
        "duration_s": float(signal.size / sr),
        "sha256": file_sha256(path),
    }
    mfcc = librosa.feature.mfcc(y=signal, sr=sr, n_mfcc=13)
    for index, coefficient in enumerate(mfcc, start=1):
        features.update(_mean_std(coefficient, f"mfcc_{index:02d}"))
    features.update(_mean_std(librosa.feature.spectral_centroid(y=signal, sr=sr), "centroid"))
    features.update(_mean_std(librosa.feature.spectral_rolloff(y=signal, sr=sr), "rolloff"))
    features.update(_mean_std(librosa.feature.rms(y=signal), "rms"))
    features.update(_mean_std(librosa.feature.zero_crossing_rate(y=signal), "zcr"))
    return features


def extract_features(manifest: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep failures visible so exclusions can be reported rather than hidden."""
    rows = []
    failures = []
    for row in manifest.itertuples(index=False):
        try:
            rows.append({
                "relative_path": row.relative_path,
                "label": row.label,
                "split": row.split,
                **extract_recording(row.path),
            })
        except Exception as error:
            failures.append({"relative_path": row.relative_path, "error": str(error)})
    return pd.DataFrame(rows), pd.DataFrame(failures, columns=["relative_path", "error"])


def remove_exact_duplicates(features: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Retain one copy per waveform hash and keep the official test partition intact."""
    if features.groupby("sha256")["label"].nunique().max() > 1:
        raise ValueError("Identical files have conflicting class labels.")

    test = features.loc[features.split == "test"].copy()
    train = features.loc[features.split == "train"].copy()
    cross_split_hashes = set(train.sha256) & set(test.sha256)
    train = train.loc[~train.sha256.isin(cross_split_hashes)]
    train_before = len(train)
    test_before = len(test)
    train = train.drop_duplicates("sha256")
    test = test.drop_duplicates("sha256")
    cleaned = pd.concat([train, test], ignore_index=True)
    counts = {
        "cross_split_train_files_removed": len(features.loc[(features.split == "train") & features.sha256.isin(cross_split_hashes)]),
        "within_train_files_removed": train_before - len(train),
        "within_test_files_removed": test_before - len(test),
    }
    return cleaned, counts


def feature_columns(features: pd.DataFrame) -> list[str]:
    return [column for column in features if column.startswith(("mfcc_", "centroid_", "rolloff_", "rms_", "zcr_"))]


def _logistic_model():
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2_000, class_weight="balanced", random_state=SEED),
    )


def cross_validate_training(features: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Estimate training stability without using the held-out test recordings."""
    train = features.loc[features.split == "train"]
    y = train.label.to_numpy()
    folds = min(5, int(np.bincount(y).min()))
    if folds < 2:
        raise ValueError("At least two recordings per class are required for cross-validation.")
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    result = {}
    for name, columns in {
        "acoustic": feature_columns(features),
        "duration_only": ["duration_s"],
    }.items():
        scores = cross_val_score(
            _logistic_model(), train[columns], y, cv=cv, scoring="balanced_accuracy"
        )
        result[name] = {
            "folds": folds,
            "balanced_accuracy_mean": float(scores.mean()),
            "balanced_accuracy_std": float(scores.std()),
        }
    return result


def _metrics(y_true: np.ndarray, predictions: np.ndarray, scores: np.ndarray) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "n": int(len(y_true)),
        "copd_n": int(np.sum(y_true)),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "sensitivity": float(tp / (tp + fn)),
        "specificity": float(tn / (tn + fp)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }


def evaluate_test(features: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Fit on the official training partition and score the test partition once."""
    train = features.loc[features.split == "train"]
    test = features.loc[features.split == "test"]
    result = {}
    for name, columns in {
        "acoustic": feature_columns(features),
        "duration_only": ["duration_s"],
    }.items():
        model = _logistic_model()
        model.fit(train[columns], train.label)
        scores = model.predict_proba(test[columns])[:, 1]
        result[name] = _metrics(test.label.to_numpy(), (scores >= 0.5).astype(int), scores)

    dummy = DummyClassifier(strategy="most_frequent")
    dummy.fit(train[["duration_s"]], train.label)
    predictions = dummy.predict(test[["duration_s"]])
    scores = dummy.predict_proba(test[["duration_s"]])[:, list(dummy.classes_).index(1)]
    result["majority_class"] = _metrics(test.label.to_numpy(), predictions, scores)
    return result
