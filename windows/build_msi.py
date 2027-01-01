"""Wrap a verified StarWeave Windows folder in a per-user x64 MSI using WiX 3.14.1."""
from pathlib import Path
import argparse
import hashlib
import stat
import subprocess
import tempfile
import tomllib
import uuid
import xml.etree.ElementTree as ET

PROJECT = Path(__file__).resolve().parents[1]
UPGRADE = uuid.UUID("cd33dc46-7d1d-4a59-87ca-028c59d9fc57")
VERSION = tomllib.loads((PROJECT / "pyproject.toml").read_text("utf8"))["project"]["version"]


def identity(path):
    return hashlib.sha256(path.as_posix().lower().encode()).hexdigest()[:24]


def build(app, wix, output):
    app = app.resolve(strict=True)
    if output.exists():
        raise FileExistsError(output)
    for name in ("StarWeave.exe", "_internal/starweave/StarWeave.ico",
                 "_internal/tetra3/data/default_database.npz"):
        if not (app / name).is_file():
            raise FileNotFoundError(name)
    xml = ET.parse(PROJECT / "windows" / "Setup.wxs")
    ns = "{http://schemas.microsoft.com/wix/2006/wi}"
    ET.register_namespace("", ns[1:-1])
    product = xml.find(ns + "Product")
    product.set("Version", VERSION)
    product.set("UpgradeCode", str(UPGRADE))
    feature = product.find(ns + "Feature")
    base = product.find(".//" + ns + "Directory[@Id='APPDIR']")
    dirs = {Path("."): base}
    components = {}
    for item in sorted(app.rglob("*")):
        rel = item.relative_to(app)
        if item.is_symlink() or item.stat(follow_symlinks=False).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Link in app folder {rel}")
        if len(rel.parts) == 1 and item.name not in ("StarWeave.exe", "_internal"):
            raise ValueError(f"Unexpected root item {rel}")
        if item.is_dir():
            dirs[rel] = ET.SubElement(dirs[rel.parent], ns+"Directory",
                                      Id="D"+identity(rel), Name=item.name)
            continue
        if not item.is_file() or item.suffix.lower() in {".nef", ".fit", ".fits", ".tiff", ".tif", ".lnk", ".env"}:
            raise ValueError(f"Unexpected app file {rel}")
        if rel.parent not in components:
            label = identity(rel.parent)
            comp = ET.SubElement(dirs[rel.parent], ns+"Component", Id="C"+label,
                                 Guid=str(uuid.uuid5(UPGRADE, label)), Win64="yes")
            components[rel.parent] = comp
            ET.SubElement(comp, ns+"RegistryValue", Root="HKCU", Key=r"Software\StarWeave\Components",
                          Name=label, Type="string", Value="[ProductVersion]", KeyPath="yes")
            ET.SubElement(comp, ns+"RemoveFolder", Id="R"+label, On="uninstall")
            ET.SubElement(feature, ns+"ComponentRef", Id="C"+label)
        ET.SubElement(components[rel.parent], ns+"File", Id="F"+identity(rel),
                      Source=str(item), Name=item.name)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix="StarWeave-MSI-") as tmp:
        xml.write(Path(tmp)/"Product.wxs", encoding="utf-8", xml_declaration=True)
        subprocess.run([wix / "candle.exe", "-nologo", "-arch", "x64",
                        "-dIconSource="+str(PROJECT / "starweave" / "StarWeave.ico"),
                        "Product.wxs"], cwd=tmp, check=True)
        subprocess.run([wix / "light.exe", "-nologo", "-ext", "WixUIExtension",
                        "-cultures:ko-kr", "-spdb", "-sval", "-o", output,
                        "Product.wixobj"], cwd=tmp, check=True)
    print(output.name, output.stat().st_size, "bytes")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("app", type=Path)
    args.add_argument("wix", type=Path)
    args.add_argument("output", type=Path)
    options = args.parse_args()
    build(options.app, options.wix.resolve(strict=True), options.output.resolve())
