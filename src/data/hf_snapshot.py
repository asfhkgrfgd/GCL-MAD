"""Persist HuggingFace dataset splits locally; skip hub access on later runs."""

from __future__ import annotations

import io
import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping

import pandas as pd
import requests

from env_config import hf_hub_endpoint

OFFICIAL_HF_HUB = "https://huggingface.co"

try:
    from datasets import DownloadMode, load_dataset

    _DOWNLOAD_MODE = DownloadMode.REUSE_CACHE_IF_EXISTS
except Exception:
    from datasets import load_dataset

    _DOWNLOAD_MODE = "reuse_cache_if_exists"


def snapshot_key_from_hf(path: str, name: str | None = None) -> str:
    key = re.sub(r"[^\w.\-]+", "__", path.strip()).strip("_")
    if name:
        suffix = re.sub(r"[^\w.\-]+", "__", str(name).strip()).strip("_")
        key = f"{key}__{suffix}"
    return key or "dataset"


def local_snapshot_dir(cache_dir: str, dataset_key: str) -> Path:
    return Path(cache_dir) / "local" / dataset_key


def _snapshot_splits(snapshot_dir: Path) -> list[str] | None:
    marker = snapshot_dir / ".ready"
    if not marker.is_file():
        return None
    try:
        splits = json.loads(marker.read_text(encoding="utf-8")).get("splits", [])
    except Exception:
        return None
    if not splits:
        return None
    if not all((snapshot_dir / f"{split}.jsonl").is_file() for split in splits):
        return None
    return splits


def snapshot_ready(snapshot_dir: Path, splits: Iterable[str] | None = None) -> bool:
    ready = _snapshot_splits(snapshot_dir)
    if ready is None:
        return False
    if splits is None:
        return True
    return all(split in ready for split in splits)


def save_snapshot(snapshot_dir: Path, dataset_dict: Mapping, splits: Iterable[str]) -> None:
    split_list = list(splits)
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    for split in split_list:
        if split not in dataset_dict:
            raise KeyError(f"split {split!r} missing from dataset")
        df = pd.DataFrame(dataset_dict[split])
        path = snapshot_dir / f"{split}.jsonl"
        df.to_json(path, orient="records", lines=True, force_ascii=False)
    (snapshot_dir / ".ready").write_text(
        json.dumps({"splits": split_list}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def load_snapshot_split(snapshot_dir: Path, split: str) -> pd.DataFrame:
    path = snapshot_dir / f"{split}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing local snapshot split: {path}")
    return pd.read_json(path, lines=True)


def _hub_endpoints_to_try() -> list[str]:
    endpoints: list[str] = []
    mirror = hf_hub_endpoint()
    if mirror:
        endpoints.append(mirror.rstrip("/"))
    if OFFICIAL_HF_HUB not in endpoints:
        endpoints.append(OFFICIAL_HF_HUB)
    return endpoints


def _hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None


def _hub_request_headers() -> dict[str, str]:
    token = _hf_token()
    if token:
        return {"Authorization": f"Bearer {token}"}
    return {}


def _load_dataset_dict(path: str, name: str | None, kwargs: dict, endpoint: str):
    os.environ["HF_ENDPOINT"] = endpoint
    os.environ["HF_HUB_ENDPOINT"] = endpoint
    call_kwargs = dict(kwargs)
    token = _hf_token()
    if token and "token" not in call_kwargs:
        call_kwargs["token"] = token
    if name is not None:
        return load_dataset(path, name, **call_kwargs)
    return load_dataset(path, **call_kwargs)


_DEFAULT_PARQUET_SPLITS = ("train", "validation", "test")


def _parquet_split_url(
    endpoint: str,
    repo: str,
    split: str,
    *,
    prefix: str = "data",
) -> str:
    base = endpoint.rstrip("/")
    prefix = prefix.strip("/")
    return (
        f"{base}/datasets/{repo}/resolve/main/{prefix}/"
        f"{split}-00000-of-00001.parquet"
    )


def _fetch_parquet_split(
    endpoint: str,
    repo: str,
    split: str,
    *,
    prefix: str = "data",
) -> pd.DataFrame:
    url = _parquet_split_url(endpoint, repo, split, prefix=prefix)
    response = requests.get(url, headers=_hub_request_headers(), timeout=120)
    response.raise_for_status()
    return pd.read_parquet(io.BytesIO(response.content))


def _load_dataset_dict_parquet(
    repo: str,
    endpoints: list[str],
    splits: Iterable[str] = _DEFAULT_PARQUET_SPLITS,
    *,
    prefix: str = "data",
):
    """Download dataset parquet shards when ``load_dataset`` is unavailable."""
    from datasets import Dataset, DatasetDict

    split_list = list(splits)
    last_err: Exception | None = None
    for endpoint in endpoints:
        try:
            frames = {
                split: _fetch_parquet_split(endpoint, repo, split, prefix=prefix)
                for split in split_list
            }
            return DatasetDict(
                {split: Dataset.from_pandas(df) for split, df in frames.items()}
            )
        except Exception as exc:
            last_err = exc
    raise last_err  # type: ignore[misc]


def _repo_file_url(endpoint: str, repo: str, filename: str) -> str:
    base = endpoint.rstrip("/")
    return f"{base}/datasets/{repo}/resolve/main/{filename.lstrip('/')}"


def _fetch_repo_csv(endpoint: str, repo: str, filename: str) -> pd.DataFrame:
    url = _repo_file_url(endpoint, repo, filename)
    response = requests.get(url, headers=_hub_request_headers(), timeout=120)
    response.raise_for_status()
    return pd.read_csv(io.BytesIO(response.content))


def _load_dataset_dict_csv(
    repo: str,
    endpoints: list[str],
    split_files: Mapping[str, str],
):
    """Download CSV shards when ``load_dataset`` is unavailable."""
    from datasets import Dataset, DatasetDict

    last_err: Exception | None = None
    for endpoint in endpoints:
        try:
            frames = {
                split: _fetch_repo_csv(endpoint, repo, filename)
                for split, filename in split_files.items()
            }
            return DatasetDict(
                {split: Dataset.from_pandas(df) for split, df in frames.items()}
            )
        except Exception as exc:
            last_err = exc
    raise last_err  # type: ignore[misc]


def _gated_dataset_hint(repo: str) -> str:
    return (
        f"\nDataset {repo!r} may be gated. Ensure HF_TOKEN in env/*.env is valid, "
        f"accept the dataset terms at https://huggingface.co/datasets/{repo}, "
        "then retry."
    )


def load_hf_split(
    cache_dir: str,
    split: str,
    *,
    path: str,
    name: str | None = None,
    snapshot_key: str | None = None,
    parquet_repo: str | None = None,
    parquet_splits: Iterable[str] | None = None,
    parquet_prefix: str = "data",
    csv_repo: str | None = None,
    csv_files: Mapping[str, str] | None = None,
    **load_dataset_kwargs,
) -> pd.DataFrame:
    """
    Load one split from local JSONL snapshot if available; otherwise download once
    from HuggingFace, snapshot all splits, then return the requested split.
    """
    key = snapshot_key or snapshot_key_from_hf(path, name)
    snapshot_dir = local_snapshot_dir(cache_dir, key)
    ready_splits = _snapshot_splits(snapshot_dir)
    if ready_splits and split in ready_splits:
        return load_snapshot_split(snapshot_dir, split)

    kwargs = {
        "cache_dir": cache_dir,
        "download_mode": _DOWNLOAD_MODE,
        **load_dataset_kwargs,
    }

    ds_dict = None
    last_err: Exception | None = None
    endpoints = _hub_endpoints_to_try()
    for idx, endpoint in enumerate(endpoints):
        try:
            if idx > 0:
                print(f"[HF dataset] Retrying {path!r} from {endpoint} ...")
            ds_dict = _load_dataset_dict(path, name, kwargs, endpoint)
            break
        except Exception as exc:
            last_err = exc

    if ds_dict is None and parquet_repo:
        repo = parquet_repo
        split_list = list(parquet_splits or _DEFAULT_PARQUET_SPLITS)
        print(
            f"[HF dataset] load_dataset failed for {path!r}; "
            f"trying parquet shards for {repo!r} ..."
        )
        try:
            ds_dict = _load_dataset_dict_parquet(
                repo, endpoints, split_list, prefix=parquet_prefix
            )
        except Exception as exc:
            last_err = exc

    if ds_dict is None and csv_repo and csv_files:
        repo = csv_repo
        print(
            f"[HF dataset] load_dataset failed for {path!r}; "
            f"trying CSV files for {repo!r} ..."
        )
        try:
            ds_dict = _load_dataset_dict_csv(repo, endpoints, csv_files)
        except Exception as exc:
            last_err = exc

    if ds_dict is None:
        hint = _gated_dataset_hint(csv_repo or parquet_repo or path)
        if last_err is not None:
            raise type(last_err)(f"{last_err}{hint}") from last_err
        raise RuntimeError(f"Failed to load dataset {path!r}{hint}")

    save_snapshot(snapshot_dir, ds_dict, ds_dict.keys())
    if split not in ds_dict:
        raise KeyError(
            f"split {split!r} not in dataset {path!r}"
            f"{f' ({name})' if name else ''} (available: {list(ds_dict.keys())})"
        )
    return pd.DataFrame(ds_dict[split])
