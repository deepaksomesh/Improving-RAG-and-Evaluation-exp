import os
import re
import unicodedata
from typing import Dict, Optional

# Define characters typically illegal in Windows filenames and replacement
ILLEGAL_FILENAME_CHARS = r'[\\/:*?"<>|]'
REPLACEMENT_CHAR = "_"

# Cached per-corpus-root filename lookup so every script resolves all 714 documents
# (including the 16 MAUD files containing `||` on POSIX and the CUAD NFC/NFD LECLANCHÉ file)
# without re-scanning disk on every call.
_DISK_LOOKUP_CACHE: Dict[str, Dict[str, Dict[str, str]]] = {}


def _raw_sanitize(filename: str, ignore_dirs: Optional[str] = None) -> str:
    """Replaces Windows-illegal filename characters with underscores (preserving ignore_dirs)."""
    if ignore_dirs and filename.startswith(ignore_dirs):
        file_part = filename[len(ignore_dirs):]
        sanitized_file_part = re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, file_part)
        return f"{ignore_dirs}{sanitized_file_part}"
    if ignore_dirs:
        print(f"WARNING: ignore_dirs param given, but '{filename}' does not start with '{ignore_dirs}'.")
    return re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, filename)


def _get_disk_lookup(corpus_root: str) -> Dict[str, Dict[str, str]]:
    """
    Lazily indexes actual corpus filenames on disk under `corpus_root` per dataset subfolder,
    mapping exact, NFC/NFD Unicode-normalized, and sanitized forms -> canonical on-disk relative path.
    """
    abs_root = os.path.abspath(corpus_root)
    if abs_root in _DISK_LOOKUP_CACHE:
        return _DISK_LOOKUP_CACHE[abs_root]

    lookup: Dict[str, Dict[str, str]] = {}
    if os.path.isdir(abs_root):
        for entry in os.listdir(abs_root):
            ds_dir = os.path.join(abs_root, entry)
            if not os.path.isdir(ds_dir):
                continue
            ds_map: Dict[str, str] = {}
            for actual_fname in os.listdir(ds_dir):
                canonical_rel = f"{entry}/{actual_fname}"
                for form in (
                    actual_fname,
                    unicodedata.normalize("NFC", actual_fname),
                    unicodedata.normalize("NFD", actual_fname),
                    re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, actual_fname),
                    re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, unicodedata.normalize("NFC", actual_fname)),
                    re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, unicodedata.normalize("NFD", actual_fname)),
                ):
                    ds_map.setdefault(form, canonical_rel)
            lookup[entry] = ds_map

    _DISK_LOOKUP_CACHE[abs_root] = lookup
    return lookup


def resolve_corpus_file_path(
    raw_file_path: str,
    ignore_dirs: Optional[str] = None,
    corpus_roots: tuple[str, ...] = ("./data/corpus", "./legalbenchragmini/corpus"),
) -> str:
    """
    Resolves a benchmark snippet `file_path` to the exact relative path on disk under
    `corpus_roots`, handling both:
      1. The 16 MAUD files containing `||` on POSIX (which naive sanitization rewrote to `__`).
      2. Unicode NFC vs. NFD differences (such as the CUAD LECLANCHÉ agreement).

    Tries the sanitized path first so existing caches for already-matching files remain valid.
    """
    sanitized = _raw_sanitize(raw_file_path, ignore_dirs=ignore_dirs).replace("\\", "/")
    raw_norm = raw_file_path.replace("\\", "/")

    # Extract dataset subfolder name (e.g. "maud" from "maud/")
    dataset_name = None
    if ignore_dirs:
        dataset_name = ignore_dirs.replace("\\", "/").strip("/")
    elif "/" in raw_norm:
        dataset_name = raw_norm.split("/", 1)[0]

    for root in corpus_roots:
        if not os.path.isdir(root):
            continue

        # 1. Direct existence check (sanitized first to keep existing cache keys intact)
        for cand in (
            sanitized,
            raw_norm,
            unicodedata.normalize("NFC", raw_norm),
            unicodedata.normalize("NFD", raw_norm),
            unicodedata.normalize("NFC", sanitized),
            unicodedata.normalize("NFD", sanitized),
        ):
            if os.path.exists(os.path.join(root, cand)):
                return cand

        # 2. Fallback to cached per-dataset disk lookup (catches NFD/NFC + `||` vs `__` mismatches)
        if dataset_name:
            ds_map = _get_disk_lookup(root).get(dataset_name, {})
            prefix = f"{dataset_name}/"
            raw_fname = raw_norm[len(prefix):] if raw_norm.startswith(prefix) else os.path.basename(raw_norm)
            san_fname = sanitized[len(prefix):] if sanitized.startswith(prefix) else os.path.basename(sanitized)

            for probe in (
                san_fname,
                raw_fname,
                unicodedata.normalize("NFC", raw_fname),
                unicodedata.normalize("NFD", raw_fname),
                re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, unicodedata.normalize("NFC", raw_fname)),
                re.sub(ILLEGAL_FILENAME_CHARS, REPLACEMENT_CHAR, unicodedata.normalize("NFD", raw_fname)),
            ):
                if probe in ds_map:
                    return ds_map[probe]

    return sanitized


def sanitize_filename(filename: str, ignore_dirs: str = None) -> str:
    """
    Sanitizes a benchmark corpus filename while resolving actual on-disk paths
    (handling `||` MAUD filenames and Unicode NFC/NFD mismatches like CUAD LECLANCHÉ).
    All benchmark scripts calling `sanitize_filename` automatically get full-corpus resolution.
    """
    return resolve_corpus_file_path(filename, ignore_dirs=ignore_dirs)
