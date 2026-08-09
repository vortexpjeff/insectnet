from __future__ import annotations

import hashlib
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

EXPECTED_ARRAYS = {"coef", "intercept", "scaler_mean", "scaler_scale"}
SUPPORTED_SCHEMA_VERSION = 1
SUPPORTED_PREPROCESS_RECIPE = "ffmpeg-mono-32khz-f32le-5s-nonoverlap-v1"
SUPPORTED_SCORE_SEMANTICS = "uncalibrated_case_control_ranking_score"


class BundleError(ValueError):
    """Raised when a safe field bundle violates its numeric or file contract."""


def _strict_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise BundleError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


@dataclass(frozen=True)
class FieldBundle:
    slug: str
    class_name: str
    bundle_id: str
    feature_dimension: int
    threshold: float
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    coef: np.ndarray
    intercept: np.ndarray
    metadata: dict[str, object]

    @classmethod
    def synthetic(
        cls,
        *,
        slug: str,
        class_name: str,
        scaler_mean: np.ndarray,
        scaler_scale: np.ndarray,
        coef: np.ndarray,
        intercept: np.ndarray,
        threshold: float,
    ) -> "FieldBundle":
        arrays = [
            np.asarray(value, dtype=np.float64)
            for value in (scaler_mean, scaler_scale, coef, intercept)
        ]
        identity = hashlib.sha256(b"".join(value.tobytes() for value in arrays)).hexdigest()
        return cls(
            slug=slug,
            class_name=class_name,
            bundle_id=identity,
            feature_dimension=len(arrays[0]),
            threshold=float(threshold),
            scaler_mean=arrays[0],
            scaler_scale=arrays[1],
            coef=arrays[2],
            intercept=arrays[3],
            metadata={"schema_version": 1},
        )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_checksums(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, separator, name = line.partition("  ")
        if separator != "  " or len(digest) != 64 or name in result:
            raise BundleError("invalid SHA256SUMS format")
        result[name] = digest
    if list(result) != sorted(result) or set(result) != {"model.json", "weights.npz"}:
        raise BundleError("SHA256SUMS file set does not match contract")
    return result


def _valid_sha256(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(
        character in "0123456789abcdef" for character in value
    )


def _inspect_npy_member(
    archive: zipfile.ZipFile,
    member_name: str,
    expected_shape: tuple[int, ...],
) -> None:
    info = archive.getinfo(member_name)
    if info.file_size > 128 * 1024:
        raise BundleError(f"{member_name} exceeds expansion limit")
    if info.file_size and (info.compress_size == 0 or info.file_size / info.compress_size > 100):
        raise BundleError(f"{member_name} compression ratio exceeds limit")
    with archive.open(info) as handle:
        version = np.lib.format.read_magic(handle)
        if version == (1, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_1_0(handle)
        elif version == (2, 0):
            shape, fortran_order, dtype = np.lib.format.read_array_header_2_0(handle)
        else:
            raise BundleError(f"unsupported NPY version for {member_name}")
    if shape != expected_shape or fortran_order or dtype != np.dtype("<f8"):
        raise BundleError(f"invalid pre-allocation header for {member_name}")


def load_bundle(directory: Path) -> FieldBundle:
    if not directory.is_dir() or directory.is_symlink():
        raise BundleError("bundle must be a regular directory")
    expected = {"model.json", "weights.npz", "SHA256SUMS"}
    files = {item.name for item in directory.iterdir()}
    if files != expected or any(
        not (directory / name).is_file() or (directory / name).is_symlink() for name in expected
    ):
        raise BundleError("bundle file set does not match contract")
    if sum((directory / name).stat().st_size for name in expected) > 2 * 1024 * 1024:
        raise BundleError("bundle exceeds size limit")
    checksums = _parse_checksums(directory / "SHA256SUMS")
    for name, expected_hash in checksums.items():
        if _sha256(directory / name) != expected_hash:
            raise BundleError(f"checksum mismatch for {name}")
    model_path = directory / "model.json"
    if model_path.stat().st_size > 256 * 1024:
        raise BundleError("model.json exceeds size limit")
    metadata = json.loads(
        model_path.read_text(encoding="utf-8"), object_pairs_hook=_strict_object
    )
    required = {
        "bundle_schema_version",
        "class_name",
        "event_threshold",
        "feature_dimension",
        "model_slug",
        "perch_model_tree_sha256",
        "preprocess_recipe_id",
        "score_semantics",
    }
    if not isinstance(metadata, dict) or not required.issubset(metadata):
        raise BundleError("model.json is missing required fields")
    if metadata["bundle_schema_version"] != SUPPORTED_SCHEMA_VERSION:
        raise BundleError("unsupported bundle schema version")
    if metadata["preprocess_recipe_id"] != SUPPORTED_PREPROCESS_RECIPE:
        raise BundleError("unsupported preprocessing recipe")
    if metadata["score_semantics"] != SUPPORTED_SCORE_SEMANTICS:
        raise BundleError("unsupported score semantics")
    if not _valid_sha256(metadata["perch_model_tree_sha256"]):
        raise BundleError("invalid Perch model tree hash")
    if metadata["feature_dimension"] != 1536:
        raise BundleError("unsupported feature dimension")
    dimension = 1536
    expected_shapes = {
        "scaler_mean": (dimension,),
        "scaler_scale": (dimension,),
        "coef": (1, dimension),
        "intercept": (1,),
    }
    with zipfile.ZipFile(directory / "weights.npz") as archive:
        names = archive.namelist()
        if len(names) != len(set(names)) or set(names) != {f"{name}.npy" for name in EXPECTED_ARRAYS}:
            raise BundleError("weights archive members do not match contract")
        if any(info.file_size > 128 * 1024 for info in archive.infolist()):
            raise BundleError("weights archive member exceeds expansion limit")
        if sum(info.file_size for info in archive.infolist()) > 256 * 1024:
            raise BundleError("weights archive exceeds expansion limit")
        for name, expected_shape in expected_shapes.items():
            _inspect_npy_member(archive, f"{name}.npy", expected_shape)
    with np.load(directory / "weights.npz", allow_pickle=False) as weights:
        if set(weights.files) != EXPECTED_ARRAYS:
            raise BundleError("weights arrays do not match contract")
        arrays = {name: np.asarray(weights[name]) for name in EXPECTED_ARRAYS}

    for name, value in arrays.items():
        if value.shape != expected_shapes[name] or value.dtype != np.dtype("<f8"):
            raise BundleError(f"invalid shape or dtype for {name}")
        if not np.isfinite(value).all():
            raise BundleError(f"non-finite values in {name}")
    if not (arrays["scaler_scale"] > 0).all():
        raise BundleError("scaler scale must be positive")
    threshold = float(metadata["event_threshold"])
    if not 0 <= threshold <= 1 or not math.isfinite(threshold):
        raise BundleError("event threshold is invalid")
    bundle_id = hashlib.sha256(
        (checksums["model.json"] + checksums["weights.npz"]).encode("ascii")
    ).hexdigest()
    return FieldBundle(
        slug=str(metadata["model_slug"]),
        class_name=str(metadata["class_name"]),
        bundle_id=bundle_id,
        feature_dimension=dimension,
        threshold=threshold,
        scaler_mean=arrays["scaler_mean"],
        scaler_scale=arrays["scaler_scale"],
        coef=arrays["coef"],
        intercept=arrays["intercept"],
        metadata=metadata,
    )


def score_embedding(bundle: FieldBundle, embedding: np.ndarray) -> tuple[float, float]:
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.shape != (bundle.feature_dimension,) or not np.isfinite(vector).all():
        raise BundleError("embedding violates feature contract")
    standardized = (vector - bundle.scaler_mean) / bundle.scaler_scale
    raw = float((bundle.coef @ standardized + bundle.intercept)[0])
    if raw >= 0:
        score = 1.0 / (1.0 + math.exp(-raw))
    else:
        exp_raw = math.exp(raw)
        score = exp_raw / (1.0 + exp_raw)
    return raw, score
