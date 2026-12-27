"""Main CLE ablation core (seeds 42-46, D4 feature extraction, EPIC heads).

Deployed at the project root and run as::

    python -m SCI_Ablation_CLE.core
    python -m SCI_Ablation_CLE.core --synthetic

Real mode reuses the original audit/* implementations for the CLE dataset,
EPIC evidence extraction, convex invariance head, fusion, calibration, and
metric protocol.  Parameters are fitted strictly on train/val: no test data
is ever used for standardization, head fitting, fusion, or calibration.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.special import softmax


CLASS_NAMES = ("Benign_lesions", "Malignant_lesions", "body_of_stomach_normal")
SEEDS = (42, 43, 44, 45, 46)
ROWS = (
    "original_native",
    "original_d4",
    "mean_eta0_d4",
    "mean_eta3.2_d4",
    "radial_eta3.2_d4",
    "mean_eta3.2_flips",
    "combo_raw(mean4+radial8)",
    "full(校准combo)",
)
GROUPS = {"native": (0,), "flips": (0, 1, 2, 3), "d4": tuple(range(8))}
VIEW_COUNT = 8
FEATURE_KEYS = ("mean", "radial")
RECIPE_PATH = Path("experiment_data/followup/selected/recipe.json")
DEFAULT_WEIGHTS = (
    "/data/cle/auto/ZCode/Classification/weights_cle_ac_v1_r6/"
    "mbv3_fz16_dce4m_seed42/mbv3_fz16_dce4m/model_best.pth"
)
DEFAULT_OUT = Path("runs/sci_ablation_cle")


# ---------------------------------------------------------------------------
# Small I/O helpers
# ---------------------------------------------------------------------------
def _digest(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_json(value):
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean_json(value.tolist())
    if isinstance(value, np.generic):
        return _clean_json(value.item())
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


def write_json(path: Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(_clean_json(data), indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def atomic_npz(path: Path, **arrays) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


def _sample_sd(values):
    vals = [float(v) for v in values]
    if len(vals) < 2:
        return None
    m = sum(vals) / len(vals)
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))


def _canonical_hash(obj) -> str:
    text = json.dumps(_clean_json(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Protocol constants, loaded from selected/recipe.json when present
# ---------------------------------------------------------------------------
def weight_path_for_seed(base: str, seed: int) -> str:
    """Fixed seed weights: replace the seed-42 path component with this seed."""
    base_s = str(base)
    if "_seed42" in base_s:
        return base_s.replace("_seed42", f"_seed{seed}", 1)
    if "seed42" in base_s:
        return base_s.replace("seed42", f"seed{seed}", 1)
    return base_s


def load_protocol(recipe_path: Path = RECIPE_PATH) -> dict:
    penalty = 0.003
    anchoring = 0.0
    eta = 3.2
    fusion = {"rule": "mean", "shrinkage": 0.012, "balance": 0.0, "bounds": [0.12, 0.88]}
    calibration = {
        "family": "flat",
        "bonus": 0.22,
        "balance": 0.0,
        "penalty": 0.04,
        "patient_weighted": False,
    }
    weights_base = DEFAULT_WEIGHTS
    recipe_hashes = {}
    recipe_path = Path(recipe_path)
    if recipe_path.exists():
        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
        seeds = recipe.get("seeds", {})
        if "42" in seeds:
            weights_base = seeds["42"].get("weights", weights_base)
            heads = seeds["42"].get("heads") or []
            if heads:
                penalty = float(heads[0].get("penalty", penalty))
                anchoring = float(heads[0].get("anchoring", anchoring))
                eta = float(heads[0].get("balance", heads[0].get("consistency", eta)))
            for seed, entry in seeds.items():
                if entry.get("sha256"):
                    recipe_hashes[int(seed)] = str(entry["sha256"])
        fusion["rule"] = str(recipe.get("rule", fusion["rule"]))
        fusion["shrinkage"] = float(recipe.get("shrinkage", fusion["shrinkage"]))
        fusion["balance"] = float(recipe.get("balance", fusion["balance"]))
        calibration["family"] = str(recipe.get("calibration", calibration["family"]))
        calibration["bonus"] = float(
            recipe.get("calibration_bonus", calibration["bonus"])
        )
        calibration["balance"] = float(
            recipe.get("calibration_balance", calibration["balance"])
        )
        calibration["penalty"] = float(
            recipe.get("calibration_penalty", calibration["penalty"])
        )
        calibration["patient_weighted"] = bool(
            recipe.get("patient_weighted", calibration["patient_weighted"])
        )
    # Requested main ablation is fixed at penalty .003 and anchor 0.
    if abs(penalty - 0.003) > 1e-12 or abs(anchoring) > 1e-12:
        raise ValueError(
            f"Recipe protocol mismatch: penalty={penalty}, anchoring={anchoring}; "
            "this ablation requires penalty=0.003 and anchoring=0"
        )
    head_specs = {
        "mean_eta0": {
            "method": "hard",
            "keys": ["mean"],
            "consistency": 0.0,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_d4": "d4",
            "test_flips": "flips",
        },
        "mean_eta3.2": {
            "method": "hard",
            "keys": ["mean"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_d4": "d4",
            "test_flips": "flips",
        },
        "radial_eta3.2": {
            "method": "mean_radial",
            "keys": ["mean", "radial"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_d4": "d4",
            "test_flips": "flips",
        },
    }
    row_specs = {
        "original_native": {"kind": "original", "views": "native", "view_ids": [0]},
        "original_d4": {"kind": "original", "views": "d4", "view_ids": list(range(8))},
        "mean_eta0_d4": {
            "kind": "head",
            "head": "mean_eta0",
            "keys": ["mean"],
            "consistency": 0.0,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_views": "d4",
            "view_ids": list(range(8)),
        },
        "mean_eta3.2_d4": {
            "kind": "head",
            "head": "mean_eta3.2",
            "keys": ["mean"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_views": "d4",
            "view_ids": list(range(8)),
        },
        "radial_eta3.2_d4": {
            "kind": "head",
            "head": "radial_eta3.2",
            "keys": ["mean", "radial"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_views": "d4",
            "view_ids": list(range(8)),
        },
        "mean_eta3.2_flips": {
            "kind": "head",
            "head": "mean_eta3.2",
            "keys": ["mean"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchoring,
            "test_views": "flips",
            "view_ids": list(range(4)),
        },
        "combo_raw(mean4+radial8)": {
            "kind": "fusion",
            "left": "mean_eta3.2_flips",
            "right": "radial_eta3.2_d4",
            "rule": fusion["rule"],
            "shrinkage": fusion["shrinkage"],
            "balance": fusion["balance"],
            "fit_split": "val",
        },
        "full(校准combo)": {
            "kind": "calibration",
            "base": "combo_raw(mean4+radial8)",
            "family": calibration["family"],
            "bonus": calibration["bonus"],
            "balance": calibration["balance"],
            "penalty": calibration["penalty"],
            "patient_weighted": calibration["patient_weighted"],
            "fit_split": "val",
        },
    }
    return {
        "seeds": list(SEEDS),
        "feature_keys": list(FEATURE_KEYS),
        "feature_views": VIEW_COUNT,
        "feature_dtype": "float32",
        "view_order": "D4 indices 0..7: view(x,i); if i>=4 transpose(-1,-2); "
        "if i&1 flip(-1); if i&2 flip(-2)",
        "groups": {k: list(v) for k, v in GROUPS.items()},
        "rows": list(ROWS),
        "penalty": penalty,
        "anchoring": anchoring,
        "eta": eta,
        "head_specs": head_specs,
        "fusion": fusion,
        "calibration": calibration,
        "row_specs": row_specs,
        "weights_base": weights_base,
        "recipe_path": str(recipe_path),
        "recipe_sha256": {str(k): v for k, v in sorted(recipe_hashes.items())},
        "test_used_for_fitting": False,
    }


def _config_fingerprint(seed: int, protocol: dict, mode: str) -> str:
    payload = {
        "mode": mode,
        "seed": seed,
        "weights": weight_path_for_seed(protocol["weights_base"], seed),
        "protocol": {k: v for k, v in protocol.items() if k != "recipe_path"},
    }
    return _canonical_hash(payload)


# ---------------------------------------------------------------------------
# Original implementations (lazy imports so synthetic CPU self-test works
# without torch/evaluate/data); a numerically identical fallback is used only
# by synthetic self-test when the original project modules are unavailable.
# ---------------------------------------------------------------------------
def _load_ops(synthetic: bool) -> dict:
    try:
        from scipy.optimize import minimize
        from scipy.special import expit, logsumexp, softmax as sp_softmax

        from audit.epic_calibration import change, fit as cal_fit
        from audit.epic_combo import combine, fit as fusion_fit, predict_head
        from audit.epic_convex import GROUPS as ORIG_GROUPS
        from audit.epic_convex import design, metrics, transform
        from audit.epic_invariant_head import fit as head_fit

        if tuple(ORIG_GROUPS["d4"]) != tuple(range(8)):
            raise ValueError("Unexpected original D4 view order")
        return {
            "name": "original audit/* implementations",
            "design": design,
            "transform": transform,
            "predict_head": predict_head,
            "head_fit": head_fit,
            "combine": combine,
            "fusion_fit": fusion_fit,
            "change": change,
            "cal_fit": cal_fit,
            "metrics": metrics,
        }
    except Exception as exc:  # pragma: no cover - depends on host project tree
        if not synthetic:
            raise RuntimeError(
                "Failed to import original audit/* implementation. Run from the "
                "Linux project root with its evaluate/models/audit modules present."
            ) from exc
        return _fallback_ops()


def _fallback_ops() -> dict:
    """Exact copies of the small numeric routines used by the synthetic test."""
    from scipy.optimize import minimize, minimize_scalar
    from scipy.special import expit, logsumexp, softmax as sp_softmax

    def transform(x, center, scale):
        return np.clip((x - center) / scale, -9.0, 9.0) / np.sqrt(x.shape[1])

    def design(data, keys, views):
        selected = [data[k][:, views].mean(1, dtype=np.float64) for k in keys]
        return np.concatenate(selected, axis=1)

    def predict_head(data, row, params):
        ids = GROUPS[row["test_views"]]
        x = transform(design(data, row["keys"], ids), params["center"], params["scale"])
        original = data["original"][:, ids].astype(np.float64)
        return sp_softmax(
            x @ params["weights"]
            + params["bias"]
            + float(row.get("anchoring", 0.0)) * original.mean(1),
            axis=1,
        )

    def head_fit(x, ref, y, regularization, consistency, anchor, auxiliary=None, case_weights=None):
        n, g, d = x.shape
        dx = x - x.mean(1, keepdims=True)
        dz = anchor * (ref - ref.mean(1, keepdims=True))
        case = np.ones(n) if case_weights is None else np.asarray(case_weights, dtype=np.float64)
        weights = np.repeat(case / (case.sum() * g), g)
        flat = dx.reshape(-1, d)
        cov = (flat.T * weights) @ flat
        cross = (flat.T * weights) @ dz.reshape(-1, 3)
        if auxiliary is not None:
            cov = cov + auxiliary
        labels = np.repeat(y, g)
        indicators = np.eye(3)[labels]
        x_flat = x.reshape(-1, d)
        z = ref.reshape(-1, 3) * anchor
        idx = np.arange(len(labels))

        def objective(p):
            weight = p[:-3].reshape(d, 3)
            bias = p[-3:]
            logits = z + x_flat @ weight + bias
            lp = logits - logsumexp(logits, axis=1, keepdims=True)
            err = (np.exp(lp) - indicators) * weights[:, None]
            cw = cov @ weight
            loss = -np.sum(lp[idx, labels] * weights)
            loss += 0.5 * regularization * np.sum(weight * weight) + 0.02 * np.sum(bias * bias)
            loss += consistency * (0.5 * np.sum(weight * cw) + np.sum(weight * cross))
            grad = x_flat.T @ err + regularization * weight + consistency * (cw + cross)
            return loss, np.r_[grad.ravel(), err.sum(0) + 0.04 * bias]

        result = minimize(
            objective,
            np.zeros(d * 3 + 3),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 400, "gtol": 1e-5},
        )
        if not result.success:
            raise RuntimeError(result.message)
        return result.x[:-3].reshape(d, 3), result.x[-3:]

    def combine(p, q, w, kind):
        if kind == "mean":
            return w * p + (1.0 - w) * q
        return sp_softmax(
            w * np.log(p.clip(1e-12)) + (1.0 - w) * np.log(q.clip(1e-12)), axis=1
        )

    def fusion_fit(p, q, y, kind, shrink, balance):
        mass = np.bincount(y)[y].astype(float) ** -balance
        mass /= mass.sum()
        ids = np.arange(len(y))

        def objective(w):
            r = combine(p, q, w, kind)
            return -np.sum(mass * np.log(r[ids, y].clip(1e-12))) + shrink * (w - 0.5) ** 2

        return float(minimize_scalar(objective, bounds=(0.12, 0.88), method="bounded").x)

    def axes(z):
        return np.stack((z[..., 2] - logsumexp(z[..., :2], axis=-1), z[..., 1] - z[..., 0]), axis=-1)

    def change(p, w, family):
        if family == "flat":
            logits = np.log(p.clip(1e-12)) * np.exp(w[0])
            logits[:, 1:] += w[1:]
            return sp_softmax(logits, axis=1)
        odds = axes(np.log(p.clip(1e-12))) * np.exp(w[0]) + w[1:]
        n, m = expit(odds).T
        return np.column_stack(((1.0 - n) * (1.0 - m), (1.0 - n) * m, n))

    def cal_fit(p, y, masses, family, bonus, balance, penalty):
        w = masses * np.bincount(y)[y].astype(float) ** -balance
        w /= w.sum()
        ids = np.arange(len(y))
        labels = np.eye(3)[y]
        true_count = (w[:, None] * labels).sum(0)

        def objective(d):
            prob = change(p, d, family)
            nll = -np.sum(w * np.log(prob[ids, y].clip(1e-12)))
            sharp = sp_softmax(4.0 * np.log(prob.clip(1e-12)), axis=1) * w[:, None]
            expected2tp = 2.0 * (sharp * labels).sum(0)
            avg_f = np.mean(expected2tp / (true_count + sharp.sum(0)))
            return nll - bonus * avg_f + penalty * np.dot(d, d)

        sol = minimize(
            objective,
            np.zeros(3),
            method="L-BFGS-B",
            bounds=[(-0.50, 0.60)] + [(-0.45, 0.45)] * 2,
        )
        if not sol.success:
            raise RuntimeError(sol.message)
        return sol.x

    def metrics(y, p):
        from sklearn.metrics import (
            accuracy_score,
            average_precision_score,
            balanced_accuracy_score,
            f1_score,
            roc_auc_score,
        )

        pred = p.argmax(1)
        try:
            roc = roc_auc_score(y, p, multi_class="ovr", average="macro")
        except Exception:
            roc = float("nan")
        try:
            ap = average_precision_score(np.eye(3)[y], p, average="macro")
        except Exception:
            ap = float("nan")
        return {
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "overall_accuracy": float(accuracy_score(y, pred)),
            "auc_roc_macro": float(roc),
            "auc_pr_macro": float(ap),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        }

    return {
        "name": "synthetic fallback (exact formulas from audit/*)",
        "design": design,
        "transform": transform,
        "predict_head": predict_head,
        "head_fit": head_fit,
        "combine": combine,
        "fusion_fit": fusion_fit,
        "change": change,
        "cal_fit": cal_fit,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Feature extraction / cache
# ---------------------------------------------------------------------------
def _validate_bank(bank: dict, split: str) -> None:
    n = len(bank["paths"])
    if n == 0 or len(bank["labels"]) != n:
        raise ValueError(f"Invalid synthetic/real bank for {split}")
    for key in FEATURE_KEYS:
        arr = bank[key]
        if arr.ndim != 3 or arr.shape[0] != n or arr.shape[1] != VIEW_COUNT:
            raise ValueError(f"Unexpected {key} shape for {split}: {arr.shape}")
    if bank["original"].shape[:2] != (n, VIEW_COUNT) or bank["original"].shape[-1] != 3:
        raise ValueError(f"Unexpected original shape for {split}: {bank['original'].shape}")


def _load_bank_folder(folder: Path, splits=("train", "val", "test")) -> dict:
    data = {}
    for split in splits:
        with np.load(folder / f"{split}.npz") as z:
            data[split] = {
                "paths": [str(x) for x in z["paths"].tolist()],
                "labels": np.asarray(z["labels"], dtype=np.int64),
                "mean": z["mean"],
                "radial": z["radial"],
                "original": z["original"],
            }
        _validate_bank(data[split], split)
    return data


def _ensure_synthetic_cache(cache_root: Path, seed: int, protocol: dict) -> dict:
    folder = cache_root / str(seed)
    source_path = folder / "source.json"
    expected_source = {
        "synthetic": True,
        "seed": seed,
        "sha256": f"synthetic-{seed}",
        "feature_keys": list(FEATURE_KEYS),
        "train_views": VIEW_COUNT,
        "validation_and_test_views": VIEW_COUNT,
        "dtype": "float32",
        "view_order": protocol["view_order"],
    }
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source != expected_source:
            raise RuntimeError(f"Synthetic cache source mismatch at {folder}; use a fresh --out")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(source_path, expected_source)
    missing = [s for s in ("train", "val", "test") if not (folder / f"{s}.npz").exists()]
    if missing:
        generated = _generate_synthetic_bank(seed, protocol)
        for split in missing:
            bank = generated[split]
            atomic_npz(
                folder / f"{split}.npz",
                paths=np.array(bank["paths"]),
                labels=bank["labels"],
                mean=bank["mean"],
                radial=bank["radial"],
                original=bank["original"],
            )
    return _load_bank_folder(folder)


def _generate_synthetic_bank(seed: int, protocol: dict) -> dict:
    rng = np.random.default_rng(9000 + seed)
    dim = 16
    proto_mean = rng.normal(0.0, 1.3, (3, dim))
    proto_radial = rng.normal(0.0, 1.3, (3, dim))
    proto_logits = np.eye(3) * 1.5 + rng.normal(0.0, 0.15, (3, 3))
    sizes = {"train": 90, "val": 60, "test": 72}
    out = {}
    for split, n in sizes.items():
        y = np.repeat(np.arange(3), n // 3).astype(np.int64)
        rng.shuffle(y)
        sample_mean = rng.normal(0.0, 0.45, (n, 1, dim))
        view_mean = rng.normal(0.0, 0.55, (n, VIEW_COUNT, dim))
        mean = (proto_mean[y][:, None, :] + sample_mean + view_mean).astype(np.float32)
        sample_radial = rng.normal(0.0, 0.45, (n, 1, dim))
        view_radial = rng.normal(0.0, 0.55, (n, VIEW_COUNT, dim))
        radial = (
            proto_radial[y][:, None, :]
            + 0.5 * sample_mean
            + sample_radial
            + view_radial
        ).astype(np.float32)
        sample_logits = rng.normal(0.0, 0.45, (n, 1, 3))
        view_logits = rng.normal(0.0, 0.50, (n, VIEW_COUNT, 3))
        original = (
            proto_logits[y][:, None, :] + sample_logits + view_logits
        ).astype(np.float32)
        paths = [f"{CLASS_NAMES[int(lbl)]}/synthetic_{split}_{i:04d}.png" for i, lbl in enumerate(y)]
        out[split] = {
            "paths": paths,
            "labels": y,
            "mean": mean,
            "radial": radial,
            "original": original,
        }
        _validate_bank(out[split], split)
    return out


def _load_fixed_epic(seed: int, weight_path: Path, device: str):
    """Same architecture/state loading as audit.epic_protocol.load_epic."""
    import torch

    from models.optimize.mbv3_cle_r6 import mbv3_dce4m

    meta_path = Path(f"experiment_data/run_meta/stage2_refit_seed{seed}.json")
    if meta_path.exists():
        from audit.epic_protocol import DATA

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        ok = meta.get("seed") == seed
        for split in ("train", "val"):
            key = f"data_path_{split}"
            ok = ok and key in meta and Path(meta[key]).resolve() == (DATA / split).resolve()
        if not ok:
            raise ValueError(f"Archived EPIC checkpoint metadata differs for seed {seed}")
    model = mbv3_dce4m()
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def _ensure_real_cache(
    cache_root: Path,
    seed: int,
    weight_path: Path,
    sha256: str,
    device: str,
    num_workers: int,
) -> dict:
    folder = cache_root / str(seed)
    source_path = folder / "source.json"
    expected_source = {
        "synthetic": False,
        "seed": seed,
        "checkpoint": str(weight_path),
        "sha256": sha256,
        "feature_keys": list(FEATURE_KEYS),
        "train_views": VIEW_COUNT,
        "validation_and_test_views": VIEW_COUNT,
        "dtype": "float32",
        "view_order": "audit.epic_bank.view indices 0..7",
    }
    if source_path.exists():
        source = json.loads(source_path.read_text(encoding="utf-8"))
        if source != expected_source:
            raise RuntimeError(
                f"Feature cache source mismatch at {folder}; refusing to mix caches. "
                "Remove the cache folder or use a fresh --out/--cache-dir."
            )
    else:
        folder.mkdir(parents=True, exist_ok=True)
        write_json(source_path, expected_source)
    missing = [s for s in ("train", "val", "test") if not (folder / f"{s}.npz").exists()]
    if missing:
        import torch
        from torch.utils.data import DataLoader

        from audit.epic_bank import view
        from audit.epic_protocol import CLE, seed_all
        from models.optimize.epic_evidence import Evidence

        seed_all(seed)
        base = _load_fixed_epic(seed, weight_path, device)
        model = Evidence(base, joint=False).to(device).eval()
        keys = tuple(FEATURE_KEYS)
        use_cuda = device.startswith("cuda")
        with torch.inference_mode():
            for split in missing:
                data = CLE(split)
                loader = DataLoader(
                    data,
                    batch_size=96,
                    num_workers=num_workers,
                    pin_memory=use_cuda,
                )
                chunks = {}
                for x, _ in loader:
                    x = x.to(device, non_blocking=use_cuda)
                    viewed = [model(view(x, i), keys) for i in range(VIEW_COUNT)]
                    for key in (*keys, "original"):
                        block = torch.stack([d[key] for d in viewed], dim=1).cpu().numpy()
                        chunks.setdefault(key, []).append(block)
                combined = {k: np.concatenate(v) for k, v in chunks.items()}
                atomic_npz(
                    folder / f"{split}.npz",
                    paths=np.array(data.names),
                    labels=np.asarray(data.labels, dtype=np.int64),
                    mean=combined["mean"],
                    radial=combined["radial"],
                    original=combined["original"],
                )
                print(
                    f"[extract] seed={seed} split={split} "
                    f"mean={combined['mean'].shape} radial={combined['radial'].shape} "
                    f"original={combined['original'].shape}",
                    flush=True,
                )
        del model, base
    return _load_bank_folder(folder)


# ---------------------------------------------------------------------------
# Fitting and prediction (train standardization/head; val fusion/calibration)
# ---------------------------------------------------------------------------
def fit_and_predict(data: dict, protocol: dict, ops: dict) -> dict:
    train, val, test = data["train"], data["val"], data["test"]
    penalty = float(protocol["penalty"])
    anchor = float(protocol["anchoring"])

    heads = {}
    for head_id, spec in protocol["head_specs"].items():
        keys = list(spec["keys"])
        eta = float(spec["consistency"])
        # Standardization statistics use train only.
        raw = np.concatenate([train[k] for k in keys], axis=2).astype(np.float64)
        center = raw.mean(axis=(0, 1))
        scale = raw.std(axis=(0, 1)).clip(0.02)
        x = ops["transform"](raw.reshape(-1, raw.shape[-1]), center, scale).reshape(raw.shape)
        weights, bias = ops["head_fit"](
            x, train["original"], train["labels"], penalty, eta, anchor
        )
        heads[head_id] = {
            "keys": keys,
            "method": spec["method"],
            "consistency": eta,
            "penalty": penalty,
            "anchoring": anchor,
            "center": center,
            "scale": scale,
            "weights": weights,
            "bias": bias,
        }

    def predict_split(bank: dict) -> dict:
        original = bank["original"]
        preds = {}
        preds["original_native"] = softmax(original[:, 0].astype(np.float64), axis=1)
        preds["original_d4"] = softmax(
            original[:, :VIEW_COUNT].astype(np.float64).mean(1), axis=1
        )

        def head_probs(head_id: str, group: str) -> np.ndarray:
            head = heads[head_id]
            row = {
                "keys": head["keys"],
                "test_views": group,
                "anchoring": head["anchoring"],
            }
            return ops["predict_head"](bank, row, head)

        preds["mean_eta0_d4"] = head_probs("mean_eta0", "d4")
        preds["mean_eta3.2_d4"] = head_probs("mean_eta3.2", "d4")
        preds["radial_eta3.2_d4"] = head_probs("radial_eta3.2", "d4")
        preds["mean_eta3.2_flips"] = head_probs("mean_eta3.2", "flips")
        return preds

    val_preds = predict_split(val)
    test_preds = predict_split(test)
    fusion_cfg = protocol["fusion"]
    rule = fusion_cfg["rule"]
    shrink = float(fusion_cfg["shrinkage"])
    fusion_balance = float(fusion_cfg["balance"])
    # Fusion is fitted on val only.
    fusion_weight = ops["fusion_fit"](
        val_preds["mean_eta3.2_flips"],
        val_preds["radial_eta3.2_d4"],
        val["labels"],
        rule,
        shrink,
        fusion_balance,
    )
    combo_val = ops["combine"](
        val_preds["mean_eta3.2_flips"],
        val_preds["radial_eta3.2_d4"],
        fusion_weight,
        rule,
    )
    combo_test = ops["combine"](
        test_preds["mean_eta3.2_flips"],
        test_preds["radial_eta3.2_d4"],
        fusion_weight,
        rule,
    )
    val_preds["combo_raw(mean4+radial8)"] = combo_val
    test_preds["combo_raw(mean4+radial8)"] = combo_test

    cal_cfg = protocol["calibration"]
    cal_family = cal_cfg["family"]
    cal_masses = (
        np.ones(len(val["labels"]), dtype=np.float64)
        if not cal_cfg["patient_weighted"]
        else None
    )
    if cal_masses is None:
        raise ValueError(
            "patient_weighted calibration requires the original patient group manifest; "
            "selected recipe fixes patient_weighted=false"
        )
    # Calibration is fitted on val only.
    cal_adjustment = ops["cal_fit"](
        combo_val,
        val["labels"],
        cal_masses,
        cal_family,
        float(cal_cfg["bonus"]),
        float(cal_cfg["balance"]),
        float(cal_cfg["penalty"]),
    )
    val_preds["full(校准combo)"] = ops["change"](combo_val, cal_adjustment, cal_family)
    test_preds["full(校准combo)"] = ops["change"](combo_test, cal_adjustment, cal_family)

    # Enforce the fixed eight-row schema/order.
    val_preds = {row: val_preds[row] for row in ROWS}
    test_preds = {row: test_preds[row] for row in ROWS}
    metrics = {
        "val": {row: ops["metrics"](val["labels"], val_preds[row]) for row in ROWS},
        "test": {row: ops["metrics"](test["labels"], test_preds[row]) for row in ROWS},
    }
    return {
        "heads": heads,
        "fusion_weight": float(fusion_weight),
        "calibration_adjustment": np.asarray(cal_adjustment, dtype=np.float64),
        "predictions": {"val": val_preds, "test": test_preds},
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# Output writing
# ---------------------------------------------------------------------------
def _head_json(head: dict, params_file: str) -> dict:
    return {
        "method": head["method"],
        "keys": list(head["keys"]),
        "consistency": float(head["consistency"]),
        "penalty": float(head["penalty"]),
        "anchoring": float(head["anchoring"]),
        "center": head["center"].tolist(),
        "scale": head["scale"].tolist(),
        "weights": head["weights"].tolist(),
        "bias": head["bias"].tolist(),
        "params_file": params_file,
    }


def _write_seed_outputs(
    seed_out: Path,
    seed: int,
    protocol: dict,
    data: dict,
    bundle: dict,
    source: dict,
    fingerprint: str,
) -> dict:
    seed_out.mkdir(parents=True, exist_ok=True)
    heads_dir = seed_out / "heads"
    heads_dir.mkdir(parents=True, exist_ok=True)
    heads_json = {}
    for head_id, head in bundle["heads"].items():
        rel = f"heads/{head_id}.npz"
        atomic_npz(
            seed_out / rel,
            center=head["center"],
            scale=head["scale"],
            weights=head["weights"],
            bias=head["bias"],
        )
        heads_json[head_id] = _head_json(head, rel)

    pred_npz_path = seed_out / "predictions.npz"
    np_arrays = {"methods": np.array(ROWS)}
    for split in ("val", "test"):
        bank = data[split]
        probs = np.stack(
            [bundle["predictions"][split][row] for row in ROWS], axis=0
        )
        np_arrays[f"{split}_paths"] = np.array(bank["paths"])
        np_arrays[f"{split}_labels"] = bank["labels"]
        np_arrays[f"{split}_probabilities"] = probs
    atomic_npz(pred_npz_path, **np_arrays)

    csv_path = seed_out / "predictions.csv"
    tmp_csv = csv_path.with_name(f".{csv_path.name}.{os.getpid()}.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            (
                "split",
                "method",
                "path",
                "target",
                "target_name",
                "prediction",
                "pred_name",
                "prob_0",
                "prob_1",
                "prob_2",
            )
        )
        for split in ("val", "test"):
            bank = data[split]
            paths = bank["paths"]
            labels = bank["labels"]
            for row in ROWS:
                probs = bundle["predictions"][split][row]
                preds = probs.argmax(1)
                for i, path in enumerate(paths):
                    p = probs[i]
                    writer.writerow(
                        (
                            split,
                            row,
                            path,
                            int(labels[i]),
                            CLASS_NAMES[int(labels[i])],
                            int(preds[i]),
                            CLASS_NAMES[int(preds[i])],
                            float(p[0]),
                            float(p[1]),
                            float(p[2]),
                        )
                    )
    os.replace(tmp_csv, csv_path)

    config_common = {
        k: v
        for k, v in protocol.items()
        if k not in ("recipe_path",)
    }
    config_with_fit = dict(config_common)
    config_with_fit["fitted"] = {
        "fusion_weight": bundle["fusion_weight"],
        "calibration_adjustment": bundle["calibration_adjustment"].tolist(),
    }
    result = {
        "seed": seed,
        "status": "complete",
        "config_fingerprint": fingerprint,
        "split_sizes": {s: len(data[s]["paths"]) for s in ("train", "val", "test")},
        "source": source,
        "config": config_with_fit,
        "heads": heads_json,
        "fusion": {
            "rule": protocol["fusion"]["rule"],
            "left": "mean_eta3.2_flips",
            "right": "radial_eta3.2_d4",
            "shrinkage": float(protocol["fusion"]["shrinkage"]),
            "balance": float(protocol["fusion"]["balance"]),
            "weight": bundle["fusion_weight"],
            "fit_split": "val",
        },
        "calibration": {
            "family": protocol["calibration"]["family"],
            "base": "combo_raw(mean4+radial8)",
            "bonus": float(protocol["calibration"]["bonus"]),
            "balance": float(protocol["calibration"]["balance"]),
            "penalty": float(protocol["calibration"]["penalty"]),
            "patient_weighted": bool(protocol["calibration"]["patient_weighted"]),
            "adjustment": bundle["calibration_adjustment"].tolist(),
            "fit_split": "val",
        },
        "rows": list(ROWS),
        "metrics": bundle["metrics"],
        "predictions": {
            "csv": "predictions.csv",
            "npz": "predictions.npz",
            "splits": ["val", "test"],
            "columns": [
                "split",
                "method",
                "path",
                "target",
                "target_name",
                "prediction",
                "pred_name",
                "prob_0",
                "prob_1",
                "prob_2",
            ],
        },
    }
    write_json(seed_out / "result.json", result)
    return result


def _seed_complete(seed_out: Path, fingerprint: str) -> bool:
    result_path = seed_out / "result.json"
    if not result_path.exists():
        return False
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if result.get("status") != "complete":
        return False
    if result.get("config_fingerprint") != fingerprint:
        return False
    if result.get("rows") != list(ROWS):
        return False
    return all((seed_out / name).exists() for name in ("predictions.csv", "predictions.npz"))


def _write_summary(out: Path, protocol: dict) -> dict:
    seed_results = {}
    for seed in SEEDS:
        result_path = out / "seeds" / f"seed{seed}" / "result.json"
        if not result_path.exists():
            continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if result.get("status") == "complete" and result.get("rows") == list(ROWS):
            seed_results[seed] = result
    seeds = sorted(seed_results)
    metric_keys = []
    for seed in seeds:
        for key in seed_results[seed]["metrics"]["test"][ROWS[0]]:
            if key not in metric_keys:
                metric_keys.append(key)

    per_seed = {}
    for seed in seeds:
        r = seed_results[seed]
        per_seed[str(seed)] = {
            "source": r.get("source", {}),
            "fusion_weight": r["fusion"]["weight"],
            "calibration_adjustment": r["calibration"]["adjustment"],
            "metrics": {"test": r["metrics"]["test"], "val": r["metrics"]["val"]},
        }

    def summarize_metrics(split: str) -> dict:
        summary = {}
        for row in ROWS:
            summary[row] = {}
            for metric in metric_keys:
                values = {
                    str(seed): float(seed_results[seed]["metrics"][split][row][metric])
                    for seed in seeds
                    if metric in seed_results[seed]["metrics"][split][row]
                }
                vals = list(values.values())
                summary[row][metric] = {
                    "mean": (sum(vals) / len(vals)) if vals else None,
                    "sample_sd": _sample_sd(vals),
                    "n": len(vals),
                    "values": values,
                }
        return summary

    def paired_differences(split: str) -> dict:
        # Every unordered row pair in fixed row order, defined as left - right.
        diffs = {}
        for i, left in enumerate(ROWS):
            for right in ROWS[i + 1 :]:
                label = f"{left} - {right}"
                diffs[label] = {}
                for metric in metric_keys:
                    vals = {}
                    for seed in seeds:
                        m = seed_results[seed]["metrics"][split]
                        if metric in m[left] and metric in m[right]:
                            vals[str(seed)] = float(m[left][metric]) - float(m[right][metric])
                    v = list(vals.values())
                    diffs[label][metric] = {
                        "left": left,
                        "right": right,
                        "definition": "left - right",
                        "mean": (sum(v) / len(v)) if v else None,
                        "sample_sd": _sample_sd(v),
                        "n": len(v),
                        "values": vals,
                    }
        return diffs

    test_metrics = summarize_metrics("test")
    val_metrics = summarize_metrics("val")
    test_pairs = paired_differences("test")
    val_pairs = paired_differences("val")

    def pair_entry(pairs: dict, left: str, right: str) -> dict:
        definition = f"{left} - {right}"
        if left == right:
            return {
                metric: {
                    "mean": 0.0,
                    "sample_sd": 0.0 if len(seeds) > 1 else None,
                    "values": {str(s): 0.0 for s in seeds},
                    "definition": definition,
                }
                for metric in metric_keys
            }
        forward = f"{left} - {right}"
        if forward in pairs:
            return {
                metric: {
                    "mean": pairs[forward][metric]["mean"],
                    "sample_sd": pairs[forward][metric]["sample_sd"],
                    "values": pairs[forward][metric]["values"],
                    "definition": definition,
                }
                for metric in metric_keys
            }
        reverse = f"{right} - {left}"
        out = {}
        for metric in metric_keys:
            cell = pairs[reverse][metric]
            out[metric] = {
                "mean": None if cell["mean"] is None else -cell["mean"],
                "sample_sd": cell["sample_sd"],
                "values": {s: -float(v) for s, v in cell["values"].items()},
                "definition": definition,
            }
        return out

    summary = {
        "config": {
            **{k: v for k, v in protocol.items() if k != "recipe_path"},
            "completed_seeds": seeds,
        },
        "seeds": seeds,
        "weights": {
            str(seed): seed_results[seed].get("source", {}) for seed in seeds
        },
        "per_seed": per_seed,
        "metrics": {"test": test_metrics, "val": val_metrics},
        "paired_differences": {"test": test_pairs, "val": val_pairs},
        "paired_differences_vs_original_native": {
            split: {
                row: pair_entry(pairs, row, "original_native")
                for row in ROWS
            }
            for split, pairs in (("test", test_pairs), ("val", val_pairs))
        },
        "paired_differences_vs_full": {
            split: {
                row: pair_entry(pairs, row, "full(校准combo)")
                for row in ROWS
            }
            for split, pairs in (("test", test_pairs), ("val", val_pairs))
        },
        "summary_definition": {
            "mean": "arithmetic mean across completed seeds",
            "sample_sd": "sample standard deviation (ddof=1) across seeds",
            "paired_difference": "per-seed left - right, then mean/sample_sd",
        },
    }
    write_json(out / "summary.json", summary)

    summary_csv = out / "summary.csv"
    tmp_csv = summary_csv.with_name(f".{summary_csv.name}.{os.getpid()}.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            ("split", "method", "metric", "mean", "sample_sd", "n", *(f"seed{s}" for s in seeds))
        )
        for split, table in (("test", test_metrics), ("val", val_metrics)):
            for row in ROWS:
                for metric in metric_keys:
                    cell = table[row][metric]
                    writer.writerow(
                        (
                            split,
                            row,
                            metric,
                            cell["mean"],
                            cell["sample_sd"],
                            cell["n"],
                            *(cell["values"].get(str(s)) for s in seeds),
                        )
                    )
    os.replace(tmp_csv, summary_csv)
    return summary


# ---------------------------------------------------------------------------
# Pipeline / resume
# ---------------------------------------------------------------------------
def _run_pipeline(
    out: Path,
    seeds,
    protocol: dict,
    synthetic: bool,
    ops: dict,
    *,
    cache_dir: Path | None = None,
    device: str = "cpu",
    num_workers: int = 3,
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    mode = "synthetic" if synthetic else "real"
    cache_root = Path(cache_dir) if cache_dir is not None else out / "cache"
    cache_root.mkdir(parents=True, exist_ok=True)
    global_config = {
        "mode": mode,
        "config": {k: v for k, v in protocol.items() if k != "recipe_path"},
        "rows": list(ROWS),
        "seeds_requested": list(seeds),
    }
    write_json(out / "config.json", global_config)

    skipped = 0
    processed = []
    for seed in seeds:
        seed_out = out / "seeds" / f"seed{seed}"
        fingerprint = _config_fingerprint(seed, protocol, mode)
        if _seed_complete(seed_out, fingerprint):
            skipped += 1
            print(f"[resume] seed={seed} already complete: {seed_out/'result.json'}", flush=True)
            _write_summary(out, protocol)
            continue
        if synthetic:
            data = _ensure_synthetic_cache(cache_root, seed, protocol)
            source = {
                "weights": {"path": f"synthetic://seed{seed}", "sha256": f"synthetic-{seed}"},
                "sha256": f"synthetic-{seed}",
                "recipe_sha256": None,
                "synthetic": True,
            }
        else:
            weight_path = Path(weight_path_for_seed(protocol["weights_base"], seed))
            if not weight_path.exists():
                raise FileNotFoundError(f"Fixed weights not found for seed {seed}: {weight_path}")
            sha256 = _digest(weight_path)
            expected = protocol["recipe_sha256"].get(str(seed))
            matches_recipe = None if expected is None else (expected == sha256)
            if expected is not None and not matches_recipe:
                raise ValueError(
                    f"Weight sha256 mismatch for seed {seed}: recipe={expected} actual={sha256}"
                )
            source = {
                "weights": {"path": str(weight_path), "sha256": sha256},
                "sha256": sha256,
                "recipe_sha256": expected,
                "matches_recipe_sha256": matches_recipe,
            }
            data = _ensure_real_cache(
                cache_root, seed, weight_path, sha256, device, num_workers
            )
        bundle = fit_and_predict(data, protocol, ops)
        result = _write_seed_outputs(
            seed_out, seed, protocol, data, bundle, source, fingerprint
        )
        processed.append(seed)
        print(
            f"[seed={seed}] test macro_f1 "
            + " ".join(
                f"{row}={bundle['metrics']['test'][row]['macro_f1']:.6f}" for row in ROWS
            ),
            flush=True,
        )
        print(
            f"[seed={seed}] fusion_weight={bundle['fusion_weight']:.6f} "
            f"calibration_adjustment={bundle['calibration_adjustment'].tolist()}",
            flush=True,
        )
        _write_summary(out, protocol)
    summary = _write_summary(out, protocol)
    return {
        "skipped": skipped,
        "processed": processed,
        "summary": summary,
        "out": str(out),
    }


# ---------------------------------------------------------------------------
# Synthetic CPU self-test
# ---------------------------------------------------------------------------
def _validate_synthetic_outputs(out: Path, protocol: dict, seeds) -> None:
    summary_path = out / "summary.json"
    if not summary_path.exists():
        raise AssertionError("summary.json missing")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for seed in seeds:
        seed_out = out / "seeds" / f"seed{seed}"
        result = json.loads((seed_out / "result.json").read_text(encoding="utf-8"))
        if result.get("rows") != list(ROWS):
            raise AssertionError(f"seed {seed}: row order mismatch")
        if set(result["metrics"]["test"]) != set(ROWS):
            raise AssertionError(f"seed {seed}: metric rows mismatch")
        with np.load(seed_out / "predictions.npz") as z:
            if list(z["methods"]) != list(ROWS):
                raise AssertionError(f"seed {seed}: npz row order mismatch")
            for split in ("val", "test"):
                probs = z[f"{split}_probabilities"]
                if probs.shape[0] != len(ROWS) or probs.shape[2] != 3:
                    raise AssertionError(f"seed {seed}/{split}: probability shape mismatch")
                if not np.all(np.isfinite(probs)):
                    raise AssertionError(f"seed {seed}/{split}: non-finite probabilities")
                if np.max(np.abs(probs.sum(2) - 1.0)) > 1e-8:
                    raise AssertionError(f"seed {seed}/{split}: probabilities do not sum to 1")
        for head in result["heads"].values():
            if not head["weights"] or not head["bias"]:
                raise AssertionError(f"seed {seed}: missing head parameters")
        if "weight" not in result["fusion"]:
            raise AssertionError(f"seed {seed}: missing fusion weight")
        if "fusion_weight" not in result["config"]["fitted"]:
            raise AssertionError(f"seed {seed}: missing fitted fusion weight in config")
        if len(result["calibration"]["adjustment"]) != 3:
            raise AssertionError(f"seed {seed}: missing calibration adjustment")
        if not result["source"].get("sha256"):
            raise AssertionError(f"seed {seed}: missing source weight sha256")
        # CSV per-image predictions: 8 rows x (val+test) images.
        with (seed_out / "predictions.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        expected_rows = len(ROWS) * sum(
            result["split_sizes"][s] for s in ("val", "test")
        )
        if len(rows) != expected_rows:
            raise AssertionError(f"seed {seed}: csv row count {len(rows)} != {expected_rows}")
        if {r["method"] for r in rows} != set(ROWS):
            raise AssertionError(f"seed {seed}: csv methods mismatch")
    completed = [str(s) for s in seeds if (out / "seeds" / f"seed{s}" / "result.json").exists()]
    if not set(completed).issubset({str(s) for s in summary["seeds"]}):
        raise AssertionError("summary missing completed seeds")
    for row in ROWS:
        if "macro_f1" not in summary["metrics"]["test"][row]:
            raise AssertionError("summary missing macro_f1")
        cell = summary["metrics"]["test"][row]["macro_f1"]
        if cell["mean"] is None or "sample_sd" not in cell:
            raise AssertionError("summary missing mean/sample_sd")
    if len(summary["paired_differences"]["test"]) != len(ROWS) * (len(ROWS) - 1) // 2:
        raise AssertionError("summary missing paired differences")


def _leakage_check(seed: int, protocol: dict, ops: dict) -> None:
    """Changing test features/labels must not change any fitted parameter."""
    data_a = _generate_synthetic_bank(seed, protocol)
    data_b = {
        split: {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in bank.items()}
        for split, bank in data_a.items()
    }
    data_b["test"]["labels"] = (data_b["test"]["labels"] + 1) % 3
    data_b["test"]["mean"] = np.zeros_like(data_b["test"]["mean"])
    data_b["test"]["radial"] = np.zeros_like(data_b["test"]["radial"])
    data_b["test"]["original"] = np.zeros_like(data_b["test"]["original"])
    a = fit_and_predict(data_a, protocol, ops)
    b = fit_and_predict(data_b, protocol, ops)
    for head_id in a["heads"]:
        for key in ("center", "scale", "weights", "bias"):
            if not np.array_equal(a["heads"][head_id][key], b["heads"][head_id][key]):
                raise AssertionError(
                    f"test leakage detected in head {head_id}/{key} for seed {seed}"
                )
    if a["fusion_weight"] != b["fusion_weight"]:
        raise AssertionError(f"test leakage detected in fusion weight for seed {seed}")
    if not np.array_equal(a["calibration_adjustment"], b["calibration_adjustment"]):
        raise AssertionError(f"test leakage detected in calibration for seed {seed}")


def run_synthetic(args, protocol: dict) -> int:
    ops = _load_ops(synthetic=True)
    print(f"[synthetic] ops backend: {ops['name']}", flush=True)

    def execute(out: Path) -> dict:
        info = _run_pipeline(
            out,
            args.seeds,
            protocol,
            synthetic=True,
            ops=ops,
            cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        )
        _validate_synthetic_outputs(out, protocol, args.seeds)
        return info

    if args.out is None:
        # Use a unique scratch directory under the current project root so the
        # pure-CPU self-test also works in sandboxes with limited temp access.
        out = Path.cwd() / f".sci_ablation_cle_selftest_{os.getpid()}_{time.time_ns()}"
        out.mkdir(parents=True)
        try:
            first = execute(out)
            _leakage_check(args.seeds[0], protocol, ops)
            second = execute(out)
            if second["skipped"] != len(args.seeds):
                raise AssertionError(
                    f"resume check failed: skipped={second['skipped']} expected={len(args.seeds)}"
                )
            print(
                f"SELFTEST OK seeds={list(args.seeds)} processed_first={first['processed']} "
                f"resumed_skipped={second['skipped']} rows={len(ROWS)}",
                flush=True,
            )
        finally:
            import shutil

            shutil.rmtree(out, ignore_errors=True)
    else:
        out = Path(args.out)
        first = execute(out)
        _leakage_check(args.seeds[0], protocol, ops)
        second = execute(out)
        if second["skipped"] != len(args.seeds):
            raise AssertionError(
                f"resume check failed: skipped={second['skipped']} expected={len(args.seeds)}"
            )
        print(
            f"SELFTEST OK out={out} seeds={list(args.seeds)} "
            f"processed_first={first['processed']} resumed_skipped={second['skipped']}",
            flush=True,
        )
    return 0


def run_real(args, protocol: dict) -> int:
    out = Path(args.out) if args.out else DEFAULT_OUT
    ops = _load_ops(synthetic=False)
    device = args.device
    if device is None:
        try:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    info = _run_pipeline(
        out,
        args.seeds,
        protocol,
        synthetic=False,
        ops=ops,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        device=device,
        num_workers=args.num_workers,
    )
    print(
        f"[done] out={out} processed={info['processed']} skipped={info['skipped']} "
        f"completed_seeds={info['summary']['seeds']}",
        flush=True,
    )
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Main CLE ablation core (seeds 42-46, D4 mean/radial EPIC heads).",
    )
    parser.add_argument("--out", type=Path, default=None, help="Output directory (default runs/sci_ablation_cle)")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Feature cache root (default <out>/cache)",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        choices=SEEDS,
        default=list(SEEDS),
        help="Seeds to run/resume (default 42 43 44 45 46)",
    )
    parser.add_argument("--device", default=None, help="Real extraction device (default auto cuda/cpu)")
    parser.add_argument("--num-workers", type=int, default=3)
    parser.add_argument(
        "--recipe",
        type=Path,
        default=RECIPE_PATH,
        help="selected/recipe.json path",
    )
    parser.add_argument(
        "--synthetic",
        "--self-test",
        dest="synthetic",
        action="store_true",
        help="Pure-CPU synthetic end-to-end self-test (no real data, GPU, or torch needed)",
    )
    args = parser.parse_args(argv)
    return args


def main(argv=None) -> int:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    args = parse_args(argv)
    protocol = load_protocol(args.recipe)
    if args.synthetic:
        return run_synthetic(args, protocol)
    return run_real(args, protocol)


if __name__ == "__main__":
    raise SystemExit(main())
