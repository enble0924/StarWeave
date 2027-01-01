"""Refresh and verify StarWeave Windows x64 runtime metadata. Requires packaging.

Run with Python 3.11+ on Windows. The download cache is private build input,
not an application resource. Review hashes when updating versions.
"""
import concurrent.futures
from email.parser import BytesParser
import hashlib
import json
from pathlib import Path
import re
import tempfile
import urllib.request
from zipfile import ZipFile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import cpython_tags, compatible_tags
from packaging.utils import canonicalize_name, parse_wheel_filename

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
PYTHON = "3.14.11"
PY_HASH = "52b9775fe08eb7344068fb2ea161482cd78fdccbbe921603271cd60aaaec5964"
PINS = {
    "numpy": "2.6.0",
    "scipy": "1.18.1",
    "PySide6_Essentials": "6.12.1",
    "shiboken6": "6.12.1",
    "rawpy": "0.28.0",
    "opencv-python-headless": "5.1.0.95",
    "astropy": "8.0.3",
    "astropy-iers-data": "0.2026.12.28.0.32.20",
    "PyYAML": "6.0.5",
    "pyerfa": "2.0.1.5",
    "packaging": "26.4",
    "tifffile": "2026.12.12",
    "Pillow": "13.0.0",
}
TAGS = list(cpython_tags((3, 14), abis=["cp314"], platforms=["win_amd64"]))
TAGS.extend(compatible_tags((3, 14), interpreter="cp314", platforms=["win_amd64"]))
ENV = dict(default_environment(), os_name="nt", sys_platform="win32",
           python_version="3.14", python_full_version=PYTHON, implementation_name="cpython",
           implementation_version=PYTHON, platform_python_implementation="CPython",
           platform_machine="AMD64", platform_system="Windows", extra="")


def resolve(name):
    if name == "Python":
        filename = f"python-{PYTHON}-embed-amd64.zip"
        url = f"https://www.python.org/ftp/python/{PYTHON}/{filename}"
        page = f"https://www.python.org/downloads/release/python-{PYTHON.replace('.', '')}/"
        with urllib.request.urlopen(page, timeout=30) as response:
            row = response.read().decode().split(url + '"', 1)[1].split("</tr>", 1)[0]
        if PY_HASH not in re.sub(r"<[^>]+>", "", row):
            raise RuntimeError("The embeddable runtime checksum differs from the release page")
        return "python", filename, 12663205, PY_HASH, url
    url = f"https://pypi.org/pypi/{name}/{PINS[name]}/json"
    with urllib.request.urlopen(url, timeout=30) as response:
        info = json.load(response)
    candidates = []
    for file in info["urls"]:
        if file["packagetype"] != "bdist_wheel" or file["yanked"]:
            continue
        project, version, _, tags = parse_wheel_filename(file["filename"])
        if project != canonicalize_name(name) or str(version) != PINS[name]:
            continue
        if PYTHON not in SpecifierSet(file["requires_python"] or ""):
            continue
        matches = [index for index, tag in enumerate(TAGS) if tag in tags]
        if matches:
            candidates.append((min(matches), file))
    if not candidates:
        raise RuntimeError(f"Missing Windows x64 wheel for {name}")
    file = min(candidates, key=lambda pair: pair[0])[1]
    url = file["url"]
    if not url.startswith("https://files.pythonhosted.org/") or url.split("/")[-1] != file["filename"]:
        raise RuntimeError(f"Unexpected download path for {name}")
    return "wheel", file["filename"], file["size"], file["digests"]["sha256"], url


def get_artifact(name):
    row = resolve(name)
    kind, filename, size, checksum, url = row
    artifact = CACHE / filename
    if not artifact.exists():
        with tempfile.TemporaryDirectory(dir=CACHE) as td:
            path = Path(td) / "archive"
            with urllib.request.urlopen(url, timeout=100) as src, path.open("wb") as out:
                while chunk := src.read(1024 * 1024):
                    out.write(chunk)
            if path.stat().st_size != size or hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
                raise RuntimeError(f"Invalid download of {filename}")
            path.replace(artifact)
    if artifact.stat().st_size != size or hashlib.sha256(artifact.read_bytes()).hexdigest() != checksum:
        raise RuntimeError(f"Invalid cached file {filename}")
    if kind == "python":
        metadata = name, PYTHON, "PSF-2.0 and bundled components", "LICENSE.txt"
    else:
        with ZipFile(artifact) as archive:
            files = archive.namelist()
            msg = BytesParser().parsebytes(archive.read(next(p for p in files if p.endswith(".dist-info/METADATA"))))
            if canonicalize_name(msg["Name"]) != canonicalize_name(name) or msg["Version"] != PINS[name]:
                raise RuntimeError(f"Unexpected package {name}")
            requires = msg.get("Requires-Python")
            if requires and PYTHON not in SpecifierSet(requires):
                raise RuntimeError(f"{name} does not support target Python")
            present = {canonicalize_name(k): v for k, v in PINS.items()}
            for rule in msg.get_all("Requires-Dist", []):
                dep = Requirement(rule)
                if dep.marker and not dep.marker.evaluate(ENV):
                    continue
                target = present.get(canonicalize_name(dep.name))
                if not target or target not in dep.specifier:
                    raise RuntimeError(f"Missing requirement of {name}: {dep}")
            license_mark = msg.get("License-Expression") or msg.get("License") or ""
            if not license_mark or len(license_mark) > 120 or "\n" in license_mark:
                license_mark = "; ".join(c.split(" :: ")[-1] for c in msg.get_all("Classifier", []) if c.startswith("License :: "))
            notices = [p for p in files if ".dist-info/" in p and re.search("license|notice|copying", p, re.I)]
            metadata = name, PINS[name], license_mark or "See package notices", "; ".join(sorted(notices))
    print(f"Verified {name}: {filename}", flush=True)
    return row, metadata


def write(name, rows):
    (HERE / name).write_text("".join("\t".join(map(str, row)) + "\n" for row in rows),
                            encoding="utf-8", newline="\n")


def main():
    CACHE.mkdir(exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        results = list(pool.map(get_artifact, ["Python", *PINS]))
    write("lock.tsv", [row for row, _ in results])
    write("license-inventory.tsv", [["Package", "Version", "Metadata", "Notices"],
                                   *(m for _, m in results)])
    print(f"Artifact bytes {sum(row[2] for row, _ in results)}")


if __name__ == "__main__":
    main()
