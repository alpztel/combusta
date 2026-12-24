"""Download the open engine data sets that Combusta is compared with, and check that they are unchanged.

    python examples/open_data.py --data DIR       # all data sets, about 555 MB

``open_data_files.csv`` lists every file with its size, SHA-256, and address. A file that is
already there and unchanged is not downloaded again, so no repository is needed then. A data set
that cannot be downloaded does not stop the others; it is named, and the exit code is 3.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
import http.client
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import zipfile

RWTH, JICI, CNR, AVL = "zenodo_23660663", "zenodo_14732518", "mendeley_d8fhndxmtx", "mendeley_rg4tyrxv2j"
CFR = "mendeley_3bgvkdd4t3"
ORIENTATION, AUTOIGNITION = "mendeley_r7wfyb4bzt", "mendeley_vhkfgzmp4n"
HEAVY_DUTY = "4tu_9bcf4ce5"
NAMES = {
    RWTH: "RWTH hydrogen (Zenodo)", JICI: "RWTH pre-chamber (Zenodo)", CNR: "CNR dual fuel (Mendeley Data)",
    AVL: "AVL optical (Mendeley Data)", CFR: "CFR (Mendeley Data)", ORIENTATION: "RWTH alcohol, orifice orientation (Mendeley Data)",
    AUTOIGNITION: "RWTH alcohol, autoignition (Mendeley Data)", HEAVY_DUTY: "TNO heavy duty (4TU.ResearchData)",
}
MANIFEST = Path(__file__).with_name("open_data_files.csv")
DATA_MISSING = 3  # exit code: at least one data set was not available; the others were processed
WAITS_S = (5.0, 30.0)  # before the second and the third attempt


class DataNotAvailable(Exception):
    """A repository did not deliver a file, or a file is missing or differs from the listed one."""


@dataclass(frozen=True)
class DataFile:
    """One file of a data set as listed in ``open_data_files.csv``."""

    data_set: str
    name: str
    size: int
    sha256: str
    url: str

    def check(self, content: bytes, source: str) -> None:
        """Raise :class:`DataNotAvailable` unless ``content`` is the listed file."""
        if len(content) != self.size or hashlib.sha256(content).hexdigest() != self.sha256:
            raise DataNotAvailable(f"{self.name}: the {source} file differs from the listed one ({len(content)} of {self.size} bytes)")


def listed_files(path: Path = MANIFEST) -> list[DataFile]:
    """All files of ``open_data_files.csv``."""
    with path.open(encoding="utf-8", newline="") as handle:
        return [DataFile(r["data_set"], r["file"], int(r["bytes"]), r["sha256"], r["url"]) for r in csv.DictReader(handle)]


def _get(url: str) -> bytes:
    """Content of an address; a server that is busy or does not answer is asked three times."""
    request = urllib.request.Request(url, headers={"User-Agent": "python-urllib (research data download)"})
    for wait in (*WAITS_S, None):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        # HTTPError, URLError, and time limits are OSErrors; HTTPException is an answer that breaks off.
        except (OSError, http.client.HTTPException) as error:
            final = False
            if isinstance(error, urllib.error.HTTPError):
                error.close()  # it holds the open answer of the server
                final = error.code < 500 and error.code not in (408, 429)
            if wait is None or final:
                raise DataNotAvailable(f"{url} cannot be read: {error}") from error
            time.sleep(wait)
    raise AssertionError("unreachable")


def _provide(root: Path, file: DataFile, download: bool, missing: dict[str, str]) -> None:
    """Check or fetch one file; ``missing`` receives the reason if its data set is not available."""
    if file.data_set in missing:
        return  # do not wait for every file of a repository that does not answer
    path = root / file.data_set / file.name
    try:
        try:
            if not path.is_file():
                raise DataNotAvailable(f"{file.name} is missing in {path.parent}; --download fetches it")
            file.check(path.read_bytes(), "local")
        except DataNotAvailable:
            if not download:
                raise
            content = _get(file.url)
            file.check(content, "downloaded")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    except DataNotAvailable as reason:
        missing.setdefault(file.data_set, str(reason))


def _unpack_rar(archive: Path, target: Path) -> None:
    system_tar = Path("C:/Windows/System32/tar.exe")
    tar = str(system_tar) if system_tar.is_file() else shutil.which("bsdtar")
    if tar is None:
        if target.is_dir() and any(p != archive for p in target.iterdir()):
            return  # unpacked by hand
        raise OSError(f"{archive.name} is a RAR file: install bsdtar (libarchive) or unpack it into {target}.")
    target.mkdir(parents=True, exist_ok=True)
    subprocess.run([tar, "-xf", str(archive), "-C", str(target)], check=True)


def _unpack(root: Path, data_set: str) -> None:
    folder = root / data_set
    if data_set == RWTH:
        with zipfile.ZipFile(folder / "IND.zip") as handle:
            for name in handle.namelist():
                if not (folder / name).resolve().is_relative_to(folder.resolve()):
                    raise OSError(f"IND.zip: unsafe path {name!r}.")
            handle.extractall(folder)
    elif data_set == CNR:
        for archive in sorted(folder.glob("*.rar")):
            _unpack_rar(archive, folder / "cycles" / archive.stem)
    elif data_set == HEAVY_DUTY:
        _unpack_rar(folder / "Chapter_4_and_5.rar", folder)


def provide(root: Path, data_sets: Iterable[str], *, download: bool) -> dict[str, str]:
    """Check, and if wanted download, the files of ``data_sets``; unpack the complete ones.

    Returns
    -------
    dict
        The reason for every data set that is not available. An empty dictionary means all are.
    """
    wanted = tuple(data_sets)
    files = [f for f in listed_files() if f.data_set in wanted]
    missing = {name: "no file of this data set is listed in open_data_files.csv" for name in set(wanted) - {f.data_set for f in files}}
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda f: _provide(root, f, download, missing), files))
    for name in wanted:
        if name in missing:
            print(f"NOT AVAILABLE: {NAMES[name]}: {missing[name]}")
        else:
            _unpack(root, name)
    return missing


def write_status(path: Path, data_sets: Iterable[str], missing: dict[str, str]) -> None:
    """Write which data sets were available (read by ``check_open_data.py``)."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("data_set", "name", "not_available"))
        writer.writerows((name, NAMES[name], missing.get(name, "")) for name in data_sets)


def main() -> int:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description="Download the open engine data sets (about 555 MB) and check them.")
    parser.add_argument("--data", type=Path, required=True, help="Directory of the data sets.")
    missing = provide(parser.parse_args().data, NAMES, download=True)
    print(f"{len(NAMES) - len(missing)} of {len(NAMES)} data sets are available and unchanged.")
    return DATA_MISSING if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
