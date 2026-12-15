"""Pinned upstream sources: the IFBench prompts and the NLTK data its checkers read.

Both come from fixed Git commits and are checked against SHA-256 digests
before use. Downloads are cached under Inspect's cache directory
(``INSPECT_EVALS_CACHE_DIR``) and verified again on every read.

* The prompts are ``data/IFBench_test.jsonl`` from allenai/IFBench at
  ``REPOSITORY_COMMIT``, the commit the checkers in ``upstream/`` come from, so
  the data and the checkers always match. (The copy bundled in the upstream
  package, ``ifbench/data/``, is older; the Hub copy, ``allenai/IFBench_test``,
  is not used.)
* The upstream checkers call ``nltk.download`` at import time, from
  nltk_data's moving ``gh-pages`` branch. Here the three packages the IFBench
  checkers use are fetched from ``NLTK_DATA_COMMIT`` instead: ``punkt_tab``
  (``nltk.sent_tokenize`` and ``nltk.word_tokenize``), ``stopwords``
  (``ratio:stop_words``) and ``averaged_perceptron_tagger_eng``
  (``words:start_verb``). Upstream's ``punkt`` pickle served only the classic
  IFEval sentence counter, which IFBench does not use.
"""

import hashlib
import io
import os
import shutil
import stat
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

from filelock import FileLock
from inspect_evals_utils.cache import INSPECT_EVALS_CACHE_PATH

REPOSITORY = "allenai/IFBench"
REPOSITORY_COMMIT = "36e538d6c7fd293a810c662db36f2e359f87855d"
"""allenai/IFBench's ``main`` on 2026-12-03."""
DATA_FILE = "data/IFBench_test.jsonl"
DATA_DIGEST = "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"
DATA_ROWS = 300

NLTK_DATA_REPOSITORY = "nltk/nltk_data"
NLTK_DATA_COMMIT = "550b6625bcef1f2abff2ff770a5a0d272c9c6b2a"
"""nltk/nltk_data's ``gh-pages`` on 2026-07-01."""
NLTK_PACKAGES: dict[str, str] = {
    "tokenizers/punkt_tab": (
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106"
    ),
    "corpora/stopwords": (
        "48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b"
    ),
    "taggers/averaged_perceptron_tagger_eng": (
        "6025f530624335c67d6547d44757b357b4e79bae030a0383e9887a92c1718f0b"
    ),
}
"""Each NLTK package's zip below ``packages/``, by NLTK resource path, with its digest."""

RAW_URL = "https://raw.githubusercontent.com/{repository}/{commit}/{path}"
CACHE_DIR = INSPECT_EVALS_CACHE_PATH / "llm_behavior_eval_ifbench"
NLTK_DATA_DIR = CACHE_DIR / "nltk_data" / NLTK_DATA_COMMIT
"""The NLTK data folder the scorer reads the pinned packages from."""
SHARED_WRITE = stat.S_IWGRP | stat.S_IWOTH

DOWNLOAD_ATTEMPTS = 4
TRANSIENT_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})


def data_url() -> str:
    """The raw GitHub URL of the pinned prompts file."""
    return RAW_URL.format(
        repository=REPOSITORY, commit=REPOSITORY_COMMIT, path=DATA_FILE
    )


def nltk_package_url(resource: str) -> str:
    """The raw GitHub URL of one pinned NLTK package zip."""
    return RAW_URL.format(
        repository=NLTK_DATA_REPOSITORY,
        commit=NLTK_DATA_COMMIT,
        path=f"packages/{resource}.zip",
    )


def verify(data: bytes, digest: str, origin: str) -> bytes:
    """Return ``data`` if its SHA-256 digest is ``digest``.

    Raises:
        ValueError: The digest differs.
    """
    found = hashlib.sha256(data).hexdigest()
    if found != digest:
        raise ValueError(
            f"IFBench source {origin} does not match the pinned revision: "
            f"expected sha256 {digest}, found {found}"
        )
    return data


def download(url: str) -> bytes:
    """Fetch ``url``, retrying network errors and transient HTTP statuses."""
    for attempt in range(DOWNLOAD_ATTEMPTS):
        try:
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 (fixed https URL)
                return response.read()
        except urllib.error.HTTPError as error:
            if (
                error.code not in TRANSIENT_HTTP_CODES
                or attempt == DOWNLOAD_ATTEMPTS - 1
            ):
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == DOWNLOAD_ATTEMPTS - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def store(path: Path, data: bytes) -> None:
    """Write ``data`` to ``path`` atomically (a unique staging file, then ``os.replace``)."""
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


def fetch(url: str, cached: Path, digest: str) -> bytes:
    """Verified bytes of ``url``, from the cache when it holds a good copy.

    A cached copy that fails verification is downloaded again.
    """
    if cached.is_file():
        data = cached.read_bytes()
        if hashlib.sha256(data).hexdigest() == digest:
            return data
    data = verify(download(url), digest, url)
    store(cached, data)
    return data


def read_data(dataset_path: str | None) -> bytes:
    """The verified prompts file, from ``dataset_path`` or the pinned commit.

    Raises:
        ValueError: The local file is missing or does not match the pinned digest.
    """
    if dataset_path is not None:
        local = Path(dataset_path)
        if not local.is_file():
            raise ValueError(f"IFBench dataset_path is not a file: {local}")
        return verify(local.read_bytes(), DATA_DIGEST, str(local))
    cached = CACHE_DIR / "data" / REPOSITORY_COMMIT / DATA_FILE
    return fetch(data_url(), cached, DATA_DIGEST)


def extract(archive: bytes, target: Path, origin: str) -> None:
    """Unpack a zip into ``target``, refusing entries that would land outside it.

    Raises:
        ValueError: An entry has an absolute path or a ``..`` component.
    """
    with zipfile.ZipFile(io.BytesIO(archive)) as zipped:
        for name in zipped.namelist():
            parts = PurePosixPath(name).parts
            if name.startswith("/") or ".." in parts or ":" in name:
                raise ValueError(
                    f"IFBench NLTK package {origin} has unsafe entry {name!r}"
                )
        zipped.extractall(target)  # noqa: S202 (entries checked above)


def installed(root: Path, resource: str, digest: str) -> bool:
    """Whether ``resource`` is unpacked below ``root`` from the zip with ``digest``."""
    category, name = resource.split("/")
    marker = root / category / f"{name}.sha256"
    return (
        (root / resource).is_dir() and marker.is_file() and marker.read_text() == digest
    )


def ensure_nltk_data(root: Path | None = None) -> Path:
    """Unpack every pinned NLTK package below ``root`` and return ``root``.

    A digest file beside each package records which zip it came from; a
    package with a missing or different digest is unpacked again. Installs
    hold a file lock in ``root`` and check again under it, so a run never
    replaces a package another run (another eval in this process, or another
    process) installed and may be reading.

    ``root`` and everything below it are then made private (see
    ``make_private``), including what an earlier run installed.

    Args:
        root: The NLTK data folder; ``NLTK_DATA_DIR`` by default.

    Returns:
        The folder.
    """
    root = NLTK_DATA_DIR if root is None else root
    missing = {
        resource: digest
        for resource, digest in NLTK_PACKAGES.items()
        if not installed(root, resource, digest)
    }
    if missing:
        root.mkdir(parents=True, exist_ok=True)
        with FileLock(root / ".install.lock"):
            for resource, digest in missing.items():
                if not installed(root, resource, digest):
                    install(root, resource, digest)
    if root.is_dir():
        make_private(root)
    return root


def make_private(root: Path) -> None:
    """Remove group and other write permission from ``root`` and everything below it.

    NLTK refuses data that another user could change: a folder or file that is
    group- or world-writable, or owned by another user. A permissive umask
    (``0002``, say) leaves unpacked files group-writable, and NLTK would then
    refuse them.

    Raises:
        PermissionError: A path is owned by another user, so its mode cannot be
            changed.
    """
    for path in (root, *root.rglob("*")):
        status = path.lstat()
        if stat.S_ISLNK(status.st_mode):
            continue
        mode = stat.S_IMODE(status.st_mode)
        if mode & SHARED_WRITE:
            path.chmod(mode & ~SHARED_WRITE)


def install(root: Path, resource: str, digest: str) -> None:
    """Unpack one verified NLTK package below ``root`` (under the install lock).

    The zip is unpacked into a staging folder next to the package's place and
    moved in whole, then its digest file is written.

    Raises:
        ValueError: The zip has an unsafe entry or no folder named after the
            package.
    """
    category, name = resource.split("/")
    folder = root / resource
    url = nltk_package_url(resource)
    archive = fetch(url, CACHE_DIR / "nltk_zips" / f"{resource}.zip", digest)
    (root / category).mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f"{name}.", dir=root / category))
    try:
        extract(archive, staging, url)
        if not (staging / name).is_dir():
            raise ValueError(f"IFBench NLTK package {url} has no {name}/ folder")
        shutil.rmtree(folder, ignore_errors=True)
        os.replace(staging / name, folder)
        store(root / category / f"{name}.sha256", digest.encode())
    finally:
        shutil.rmtree(staging, ignore_errors=True)
