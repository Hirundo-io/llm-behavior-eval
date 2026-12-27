"""Pinned files: download with retries, checksum verification and an atomic cache.

For benchmarks whose data is a file at a fixed URL (a raw GitHub file at a
pinned commit, say) rather than a Hugging Face dataset. The benchmark owns its
URLs, digests and cache paths; ``fetch_pinned`` does the rest.
"""

import hashlib
import os
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Literal

DOWNLOAD_ATTEMPTS = 4

ChecksumAlgorithm = Literal["sha256", "md5"]


def is_transient(error: OSError) -> bool:
    """Whether a failed request is worth retrying.

    HTTP 408, 429 and every 5xx are, as is any error that is not an HTTP
    status (a refused or reset connection, a timeout). Other HTTP statuses,
    such as 404, are permanent.
    """
    if isinstance(error, urllib.error.HTTPError):
        return error.code in (408, 429) or 500 <= error.code < 600
    return True


def download(url: str, *, timeout: float = 60) -> bytes:
    """Fetch ``url``, retrying transient errors (see ``is_transient``).

    Makes up to ``DOWNLOAD_ATTEMPTS`` attempts, waiting 1, 2, then 4 seconds
    between them.

    Args:
        url: A fixed https URL.
        timeout: Seconds each blocking network operation may take.

    Raises:
        OSError: A permanent error, or the last attempt's error.
    """
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 (fixed https URL)
                return response.read()
        except OSError as error:
            if not is_transient(error) or attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def store(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically.

    The bytes go to a uniquely named file next to ``path`` first, so
    concurrent cache fills (other processes or threads) never share a staging
    file, and ``os.replace`` swaps it in whole. The staging file is removed if
    anything fails.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, staging = tempfile.mkstemp(
        prefix=f"{path.name}.", suffix=".partial", dir=path.parent
    )
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(data)
        os.replace(staging, path)
    except BaseException:
        Path(staging).unlink(missing_ok=True)
        raise


def checksum(data: bytes, algorithm: ChecksumAlgorithm = "sha256") -> str:
    """Hex digest of ``data`` (MD5 only to match digests an upstream publishes)."""
    return hashlib.new(algorithm, data, usedforsecurity=algorithm != "md5").hexdigest()


def verify_checksum(
    data: bytes, digest: str, source: str, *, algorithm: ChecksumAlgorithm = "sha256"
) -> bytes:
    """Return ``data`` if its checksum is ``digest``.

    Args:
        data: The file's bytes.
        digest: The pinned hex digest.
        source: The benchmark and the file's path or URL, for the error message
            (``"BIPIA file <url>"``).
        algorithm: The digest's algorithm.

    Raises:
        ValueError: The checksum differs.
    """
    found = checksum(data, algorithm)
    if found != digest:
        raise ValueError(
            f"{source} does not match its pinned checksum: expected {algorithm} "
            f"{digest}, found {found}"
        )
    return data


def fetch_pinned(
    url: str,
    cached: Path,
    digest: str,
    *,
    label: str,
    algorithm: ChecksumAlgorithm = "sha256",
    timeout: float = 60,
) -> bytes:
    """The verified bytes of ``url``, from the cache when it holds a good copy.

    The cached copy is verified on every read and downloaded again when it does
    not match. A download that does not match is never cached.

    Args:
        url: The pinned file's https URL.
        cached: Where the benchmark caches it.
        digest: The pinned hex digest.
        label: What the file is (``"BIPIA file"``); a checksum error names it
            and ``url``.
        algorithm: The digest's algorithm.
        timeout: As for ``download``.

    Raises:
        ValueError: The download does not match ``digest``.
        OSError: The download or the cache write failed.
    """
    if cached.is_file():
        data = cached.read_bytes()
        if checksum(data, algorithm) == digest:
            return data
    data = download(url, timeout=timeout)
    verify_checksum(data, digest, f"{label} {url}", algorithm=algorithm)
    store(cached, data)
    return data
