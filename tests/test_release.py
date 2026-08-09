from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from insectnet_perch2.bundle import load_bundle, score_embedding
from insectnet_perch2.candidate import predict_candidate

ROOT = Path(__file__).resolve().parents[1]
HISTORY = ['insectnet-research-0.2.0-perch2']


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_inventory(root: Path) -> dict[str, str]:
    result = {}
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        result[name] = digest
    return result


def test_root_inventory_is_complete() -> None:
    inventory = parse_inventory(ROOT)
    actual = {
        path.relative_to(ROOT).as_posix()
        for path in ROOT.rglob('*')
        if path.is_file()
        and '.git' not in path.parts
        and '__pycache__' not in path.parts
        and '.pytest_cache' not in path.parts
        and '.ruff_cache' not in path.parts
        and path != ROOT / 'SHA256SUMS'
    }
    assert set(inventory) == actual
    assert all(sha256(ROOT / name) == digest for name, digest in inventory.items())


def test_active_bundle_identity_and_feature_contract() -> None:
    bundle = load_bundle(ROOT / 'bundle')
    assert bundle.bundle_id == 'ff8d28f5e8d0416eb63e7b958b6b950b69dd89a0baca0089f399b20cbc3c529f'
    assert bundle.class_name == 'insect_present'
    assert bundle.threshold == 0.9995
    assert bundle.feature_dimension == 1536
    assert bundle.metadata['perch_model_tree_sha256'] == '3fb2d54b3e34534f1130052b25737e54bbb5ebfd340ec040d4510772b64c81ff'
    raw, score = score_embedding(bundle, np.zeros(1536, dtype=np.float64))
    assert np.isfinite([raw, score]).all()


def test_repository_boundary_and_cards() -> None:
    metadata = json.loads((ROOT / 'REPOSITORY.json').read_text(encoding='utf-8'))
    mirror = json.loads((ROOT / 'HUB_MIRROR.json').read_text(encoding='utf-8'))
    assert metadata['canonical_repository'] == 'https://github.com/vortexpjeff/insectnet'
    assert metadata['distinct_legacy_repository'] == 'https://github.com/vortexpjeff/insectnet-legacy'
    assert metadata['feature_backbone'] == 'Google Perch 2'
    assert metadata['feature_dimension'] == 1536
    assert metadata['birdnet_relationship'] == 'separate_not_feature_source'
    assert metadata['model_family'] == 'InsectNet'
    assert mirror['hub_repository'] == 'TheVortexProject/insectnet-research-0.3.0-perch2'
    assert mirror['hub_commit'] == '5b729b14669802510a8cbf53449c86fef874db27'
    assert mirror['verified_bundle_id'] == 'ff8d28f5e8d0416eb63e7b958b6b950b69dd89a0baca0089f399b20cbc3c529f'
    assert mirror['hub_readme_sha256'] == '31544925934c42dd9b0c8ac6064131a2368f82daddfae7871b9b5d5f337da93e'
    assert sha256(ROOT / 'README.md') == mirror['hub_readme_sha256']
    assert (ROOT / 'README.md').read_bytes() == (ROOT / 'MODEL_CARD.md').read_bytes()
    assert '# InsectNet Research 0.3.0 — Perch 2' not in (ROOT / 'README.md').read_text(encoding='utf-8')
    text = '\n'.join(
        path.read_text(encoding='utf-8')
        for path in ROOT.rglob('*')
        if path.is_file()
        and 'tests' not in path.parts
        and path.suffix in {'.md', '.json', '.toml', '.py'}
    ).lower()
    assert 'birdnet embedding' not in text
    assert 'trained on birdnet' not in text
    assert 'perch 2' in text


def test_historical_release_inventories_and_joblibs() -> None:
    for release in HISTORY:
        root = ROOT / 'history' / release
        inventory = parse_inventory(root)
        actual = {
            path.relative_to(root).as_posix()
            for path in root.rglob('*')
            if path.is_file() and path != root / 'SHA256SUMS'
        }
        assert set(inventory) == actual
        assert all(sha256(root / name) == digest for name, digest in inventory.items())
        artifact = next(root.glob('*.joblib'))
        package = joblib.load(artifact)
        scores = predict_candidate(package, np.zeros((1, 1536), dtype=np.float64))
        assert len(scores) == 1
        assert all(np.isfinite(value) for value in scores[0].values())


def test_public_payload_contains_no_private_paths_or_coordinates() -> None:
    forbidden = ('/home/jvortex', '/mnt/c/users/jeffrey', '35.856548', '-83.374437', 'pine hollow')
    for path in ROOT.rglob('*'):
        if (
            not path.is_file()
            or 'tests' in path.parts
            or path.suffix not in {'.md', '.json', '.toml', '.py'}
        ):
            continue
        text = path.read_text(encoding='utf-8').lower()
        assert not any(token in text for token in forbidden), path
