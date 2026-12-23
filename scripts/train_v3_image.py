"""BioDiscover AI V3: train-only masked-embedding learning and fresh image evaluation.

Run at project root: python scripts/train_v3_image.py
Optional inference: python scripts/train_v3_image.py --predict path/to/image.jpg
Existing V1/V2 files are never modified. No automatic model promotion.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "datasets/splits_v3"
MODELS = ROOT / "backend/storage/models/v3"
REPORTS = ROOT / "backend/storage/evaluation/v3"
SEED = 42
sys.path.insert(0, str(ROOT / "backend"))


def image_path(value):
    p = Path(str(value).replace("\\", "/"))
    return p if p.is_absolute() else ROOT / p


def image_features(path):
    from services.advanced_feature_service import extract_advanced_features
    x = np.asarray(extract_advanced_features(path, "image"), dtype=np.float32).ravel()
    if x.size != 576 or not np.isfinite(x).all():
        raise ValueError(f"Expected 576 finite MobileNet features: {path}")
    return x


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def clean_id(value):
    return str(value).strip().removesuffix(".0")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perceptual_hash(path):
    # Approximate near-duplicate detection; not proof of independence.
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img).convert("L").resize((9, 8))
        a = np.asarray(img)
    bits = (a[:, 1:] > a[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def observer(row):
    s = str(row.get("attribution", "")).strip().lower()
    s = re.sub(r"^\s*(\(c\)|©)\s*", "", s).split(",")[0].strip()
    if s and not any(k in s for k in ("rights reserved", "unknown", "anonymous", "creative commons")) and s not in ("cc0", "cc-by"):
        return s
    return ""


def old_images():
    paths = [ROOT / "datasets/splits/master_manifest.csv",
             ROOT / "datasets/splits_v2_backup/master_manifest.csv"]
    old = []
    for path in paths:
        if path.exists():
            df = read_csv(path)
            if "modality" not in df:
                raise ValueError(f"Missing modality column in {path}")
            old.append(df[df.modality == "image"])
    if not old:
        raise FileNotFoundError("Original pilot master_manifest.csv needed to exclude previously evaluated images.")
    return pd.concat(old, ignore_index=True).drop_duplicates("file_path")


def group_images(df):
    # Connect same photographer, observation, or similar dHash.
    df = df.reset_index(drop=True).copy()
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a

    seen = {}
    hashes = df["dhash"].tolist()
    for i, row in df.iterrows():
        for key in (("observer", observer(row)), ("obs", clean_id(row["observation_id"]))):
            if key[1]:
                if key in seen:
                    union(i, seen[key])
                else:
                    seen[key] = i
        for j in range(i):
            if (hashes[i] ^ hashes[j]).bit_count() <= 4:
                union(i, j)
    df["group"] = [str(find(i)) for i in range(len(df))]
    return df


def known_split(df):
    # Select group-disjoint partitions solely using class balance, not model results.
    target = np.array([0.70, 0.15, 0.15])
    classes = sorted(df.label.unique())
    totals = df.label.value_counts().reindex(classes).to_numpy()
    best = None
    for seed in range(SEED, SEED + 100):
        i, rest = next(GroupShuffleSplit(n_splits=1, test_size=0.30,
                        random_state=seed).split(df, groups=df.group))
        remain = df.iloc[rest]
        if remain.group.nunique() < 2:
            continue
        j, k = next(GroupShuffleSplit(n_splits=1, test_size=0.5,
                        random_state=seed + 1000).split(remain, groups=remain.group))
        pieces = [df.iloc[i], remain.iloc[j], remain.iloc[k]]
        counts = np.array([p.label.value_counts().reindex(classes, fill_value=0).to_numpy()
                           for p in pieces])
        if (counts < 2).any():
            continue
        error = float(np.abs(counts / totals - target[:, None]).mean())
        if best is None or error < best[0]:
            best = (error, pieces)
    if best is None:
        raise ValueError("Could not create group-disjoint splits with at least two observations of each known species. Keep original models.")
    return {name: part.copy() for name, part in zip(("train", "validation", "test"), best[1])}


def prepare_splits():
    raw = read_csv(ROOT / "datasets/raw/metadata/image_manifest.csv")
    required = {"observation_id", "photo_id", "species", "category", "file_path"}
    if not required.issubset(raw):
        raise ValueError(f"Missing manifest columns: {required - set(raw)}")
    old = old_images()
    old_obs = {clean_id(x) for x in old.observation_id if clean_id(x)}
    old_photo = {clean_id(x) for x in old.photo_id if clean_id(x)}
    old_sha = set(old.sha256) - {""}
    old_perceptual = []
    missing_old = 0
    for p in old.file_path:
        path = image_path(p)
        if path.is_file():
            old_perceptual.append(perceptual_hash(path))
        else:
            missing_old += 1
    rows = []
    excluded_prior = 0
    for _, row in raw.iterrows():
        path = image_path(row.file_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        digest = sha256(path)
        dh = perceptual_hash(path)
        if (clean_id(row.observation_id) in old_obs or clean_id(row.photo_id) in old_photo
                or digest in old_sha or any((dh ^ h).bit_count() <= 4 for h in old_perceptual)):
            excluded_prior += 1
            continue
        r = row.to_dict()
        r.update(sha256=digest, dhash=dh, label=row.species, modality="image")
        rows.append(r)
    if not rows:
        raise ValueError("No fresh images remain; check that original pilot splits were preserved.")
    df = pd.DataFrame(rows)
    if (df.groupby("sha256").label.nunique() > 1).any():
        raise ValueError("Conflicting labels for identical images.")
    before_dedup = len(df)
    df = group_images(df.drop_duplicates("sha256"))
    if set(df.category) != {"known", "unknown"}:
        raise ValueError("Both known and unknown images required.")
    known = df[df.category == "known"].copy()
    unknown = df[df.category == "unknown"].copy()
    if known.label.nunique() != 5 or unknown.label.nunique() < 2:
        raise ValueError("Expected five known and at least two fresh unknown species.")
    if set(known.label) & set(unknown.label):
        raise ValueError("Known and unknown species overlap.")

    parts = known_split(known)
    # Unknown validation and test use different species, and no group overlap
    # with the known data or with one another.
    unknown = unknown[~unknown.group.isin(known.group)]
    taxa = sorted(unknown.label.unique())
    if len(taxa) < 2:
        raise ValueError("Not enough independent unknown taxa for validation and test.")
    uv = unknown[unknown.label == taxa[0]].copy()
    ut = unknown[(unknown.label != taxa[0]) & ~unknown.group.isin(uv.group)].copy()
    if min(len(uv), len(ut)) < 5:
        raise ValueError("Too few group-disjoint unknown samples for honest evaluation.")
    parts.update(unknown_validation=uv, unknown_test=ut)

    for name, p in parts.items():
        p["split"] = name
    master = pd.concat(parts.values(), ignore_index=True)
    for column in ("sha256", "group"):
        if (master.groupby(column).split.nunique() > 1).any():
            raise RuntimeError(f"Leakage detected: {column}")
    SPLITS.mkdir(parents=True, exist_ok=True)
    master.drop(columns=["dhash"]).to_csv(SPLITS / "master_manifest.csv", index=False)
    for name, p in parts.items():
        p.drop(columns=["dhash"]).to_csv(SPLITS / f"{name}.csv", index=False)
    stats = {
        "raw_images": len(raw),
        "prior_or_near_duplicate_excluded": excluded_prior,
        "exact_duplicates_removed": before_dedup - len(df),
        "unknown_group_overlap_excluded": int(len(df) - len(master)),
        "prior_files_missing_for_perceptual_check": missing_old,
        "split_counts": {name: len(p) for name, p in parts.items()},
        "species_counts": {name: {str(k): int(v) for k, v in p.label.value_counts().items()}
                           for name, p in parts.items()},
        "unknown_validation_taxa": sorted(uv.label.unique()),
        "unknown_test_taxa": sorted(ut.label.unique()),
    }
    return parts, stats


def features(part, name):
    vectors = []
    for i, path in enumerate(part.file_path, 1):
        vectors.append(image_features(image_path(path)))
        if i % 20 == 0 or i == len(part):
            print(f"  {name}: {i}/{len(part)}", flush=True)
    return np.stack(vectors)


def train_ssl(x):
    # Train a denoising autoencoder on TRAIN embeddings only, without labels.
    # Randomly masked coordinates are inputs; original embeddings are targets.
    scaler = StandardScaler().fit(x)
    clean = scaler.transform(x)
    rng = np.random.default_rng(SEED)
    ae = MLPRegressor(hidden_layer_sizes=(128,), activation="relu", solver="adam",
                      batch_size=32, learning_rate_init=0.001, max_iter=1,
                      random_state=SEED, shuffle=True)
    losses = []
    for epoch in range(30):
        corrupted = clean * (rng.random(clean.shape) >= 0.20)
        ae.partial_fit(corrupted, clean)
        losses.append(float(ae.loss_))
        if (epoch + 1) % 10 == 0:
            print(f"  SSL epoch {epoch+1}/30 loss={losses[-1]:.4f}", flush=True)
    return {"scaler": scaler, "weight": ae.coefs_[0], "bias": ae.intercepts_[0]}, losses


def representation(x, encoder, mode):
    if mode == "frozen":
        return x
    z = np.maximum(encoder["scaler"].transform(x) @ encoder["weight"] + encoder["bias"], 0)
    return np.concatenate([x, z], axis=1)


def scores(model, x):
    p = model.predict_proba(x)
    order = np.argsort(p, axis=1)
    rows = np.arange(len(p))
    return model.classes_[order[:, -1]], p[rows, order[:, -1]], p[rows, order[:, -1]] - p[rows, order[:, -2]]


def evaluate(known, y, unknown, threshold, margin):
    kp, kc, km = known
    _, uc, um = unknown
    accept = (kc >= threshold) & (km >= margin)
    unknown_accept = (uc >= threshold) & (um >= margin)
    right = kp == y
    return {
        "candidate_accuracy": float(accuracy_score(y, kp)),
        "macro_f1": float(f1_score(y, kp, average="macro", zero_division=0)),
        "known_species_recognition_rate": float(np.mean(accept & right)),
        "wrong_known_species_acceptance_rate": float(np.mean(accept & ~right)),
        "known_review_rate": float(np.mean(~accept)),
        "unknown_rejection_rate": float(np.mean(uc < threshold)),
        "unknown_review_rate": float(np.mean(~unknown_accept)),
        "unknown_false_acceptance_rate": float(np.mean(unknown_accept)),
        "known_samples": len(y),
        "unknown_samples": len(uc),
    }


def tune(model, kv, y, uv):
    best = None
    for threshold in np.arange(0.20, 1.001, 0.05):
        for margin in (0.02, 0.05, 0.10, 0.15, 0.20, 0.30):
            m = evaluate(kv, y, uv, float(threshold), margin)
            # Pilot validation targets, not guarantees of field performance.
            safe = m["unknown_false_acceptance_rate"] <= 0.20 and m["wrong_known_species_acceptance_rate"] <= 0.10
            meets = safe and m["known_species_recognition_rate"] >= 0.40
            score = (int(meets), int(safe), m["known_species_recognition_rate"],
                     -m["unknown_false_acceptance_rate"], -m["wrong_known_species_acceptance_rate"],
                     m["macro_f1"])
            if best is None or score > best[0]:
                best = (score, float(threshold), margin, m, bool(meets))
    return best


def train():
    print("BIODISCOVER AI - FRESH IMAGE V3", flush=True)
    parts, stats = prepare_splits()
    print(json.dumps(stats, indent=2), flush=True)
    # Test embeddings are extracted only after model and thresholds are selected.
    x = {name: features(parts[name], name) for name in ("train", "validation", "unknown_validation")}
    y = parts["train"].label.to_numpy()
    yv = parts["validation"].label.to_numpy()
    encoder, losses = train_ssl(x["train"])
    candidates = []
    winner = None
    for mode in ("frozen", "frozen_plus_ssl"):
        xt, xv, xu = [representation(x[n], encoder, mode)
                        for n in ("train", "validation", "unknown_validation")]
        models = [
            ("Logistic Regression C=0.1", make_pipeline(StandardScaler(),
                LogisticRegression(C=0.1, max_iter=1500, random_state=SEED))),
            ("Logistic Regression C=1", make_pipeline(StandardScaler(),
                LogisticRegression(C=1, max_iter=1500, random_state=SEED))),
            ("Random Forest", RandomForestClassifier(n_estimators=150, n_jobs=2, random_state=SEED)),
        ]
        for name, model in models:
            model.fit(xt, y)
            result = tune(model, scores(model, xv), yv, scores(model, xu))
            rank, threshold, margin, metric, meets = result
            config = {"algorithm": name, "representation": mode, "confidence_threshold": threshold,
                      "margin_threshold": margin, "validation_constraints_satisfied": meets,
                      "validation_metrics": metric}
            print(f"  {mode} | {name}: F1={metric['macro_f1']:.3f}, recognized={metric['known_species_recognition_rate']:.3f}, unknown false accept={metric['unknown_false_acceptance_rate']:.3f}", flush=True)
            candidates.append(config)
            if winner is None or rank > winner[0]:
                winner = (rank, model, config)

    _, model, config = winner
    mode = config["representation"]
    threshold, margin = config["confidence_threshold"], config["margin_threshold"]
    kt = scores(model, representation(features(parts["test"], "test"), encoder, mode))
    ut = scores(model, representation(features(parts["unknown_test"], "unknown_test"), encoder, mode))
    yt = parts["test"].label.to_numpy()
    metrics = evaluate(kt, yt, ut, threshold, margin)
    classes = list(model.classes_)
    report = {
        "success": True, "model_version": "3.0", "modality": "image",
        "deployment_status": "experimental_candidate_not_promoted",
        "dataset": stats, "selected": config, "validation_candidates": candidates,
        "self_supervised_learning": {"method": "Masked MobileNet embedding reconstruction",
            "training_labels_used": False, "train_only": True, "epochs": 30,
            "latent_dimension": 128, "initial_training_loss": losses[0],
            "last_training_loss": losses[-1], "selected_in_final_model": mode == "frozen_plus_ssl"},
        "fresh_test_metrics": metrics, "classes": classes,
        "confusion_matrix": confusion_matrix(yt, kt[0], labels=classes).tolist(),
        "test_data_used_for_training_or_threshold_selection": False,
        "limitations": [
            "Small pilot, no real-world field validation; confidence is not calibrated probability.",
            "Exact pilot IDs and hashes excluded; dHash is an approximate duplicate check.",
            "Photographer grouping only where identifiable; unrecognized source overlap may remain.",
            "Unknown validation and test taxa differ but are only a small sample of possible unknown taxa.",
            "Only image V3 is developed; audio, legacy APIs and model promotion are unchanged."
        ]
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "encoder": encoder, "configuration": config},
                MODELS / "image_bundle.joblib", compress=3)
    save_json(MODELS / "image_metrics.json", report)
    save_json(REPORTS / "image_evaluation.json", report)
    prediction_rows = []
    for name, result in (("test", kt), ("unknown_test", ut)):
        labels, conf, margins = result
        p = parts[name][["observation_id", "file_path", "label", "split"]].copy()
        p["candidate_species"] = labels
        p["confidence"] = conf
        p["confidence_margin"] = margins
        p["status"] = np.where(conf < threshold, "unknown_candidate",
                         np.where(margins < margin, "ambiguous", "known_species"))
        prediction_rows.append(p)
    pd.concat(prediction_rows).to_csv(REPORTS / "image_predictions.csv", index=False)
    print(json.dumps({"selected": config, "fresh_test_metrics": metrics,
                      "self_supervised_learning": report["self_supervised_learning"],
                      "deployment_status": report["deployment_status"]}, indent=2))
    print(f"Reports: {REPORTS}")
    print("V3 IMAGE EXPERIMENT COMPLETED")


def predict(path):
    # Load only locally generated, trusted joblib artifacts.
    bundle = joblib.load(MODELS / "image_bundle.joblib")
    config = bundle["configuration"]
    x = representation(image_features(image_path(path)).reshape(1, -1),
                       bundle["encoder"], config["representation"])
    pred, confidence, margin = scores(bundle["model"], x)
    c, m = float(confidence[0]), float(margin[0])
    status = ("unknown_candidate" if c < config["confidence_threshold"] else
              "ambiguous" if m < config["margin_threshold"] else "known_species")
    print(json.dumps({"model_version": "3.0", "status": status,
                      "candidate_species": str(pred[0]), "confidence": c,
                      "confidence_margin": m, "review_required": True,
                      "deployment_status": "experimental_candidate_not_promoted"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--predict", help="Run experimental V3 inference on one image")
    args = parser.parse_args()
    if args.predict:
        predict(args.predict)
    else:
        train()
