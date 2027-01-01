"""Build the StarWeave public web installer. Only first-party code and notices go in the MSI."""
import argparse
import hashlib
import os
from pathlib import Path, PurePosixPath
import subprocess
import tempfile
import tomllib
import urllib.request
import uuid
import xml.etree.ElementTree as ET
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[1]
VERSION = tomllib.loads((PROJECT / "pyproject.toml").read_text("utf8"))["project"]["version"]
UPGRADE = uuid.UUID("4c17c732-d5f2-4540-bc76-5113843cbe94")
NS = "{http://schemas.microsoft.com/wix/2006/wi}"
ET.register_namespace("", NS[1:-1])

MODULES = """__init__ __main__ background background_io bg_gui bg_mask bright_cores
camera_color coma develop develop_gui develop_io display elliptical elongated
filaments finishing finishing_gui foreground formats gaia gui halos integration
mcp_jobs photometry photometry_gui pipeline platesolve products psf quality
registration restoration restoration_gui ridge ridge_gui rounding separation
spatial spcc stack_maps stellar terrain trails vignette""".split()
ROOT_FILES = """app.py NOTICE.md THIRD_PARTY_NOTICES.md GPL-3.0.txt LGPL-2.1.txt
LGPL-3.0.txt runtime.lock.tsv""".split()


def members(cache):
    """Read exact filenames for uninstall. Never embed the upstream payloads."""
    cache.mkdir(parents=True, exist_ok=True)
    names = {".starweave-verified"}
    for line in (PROJECT / "runtime.lock.tsv").read_text("utf8").splitlines():
        kind, file, size, digest, url = line.split("\t")
        if Path(file).name != file or not url.startswith(("https://www.python.org/ftp/python/",
                "https://files.pythonhosted.org/packages/", "https://codeload.github.com/esa/tetra3/zip/")):
            raise ValueError(file)
        archive = cache / file
        if not archive.exists():
            with urllib.request.urlopen(url, timeout=90) as response:
                data = response.read(int(size)+1)
            if len(data) != int(size) or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(file)
            archive.write_bytes(data)
        if archive.stat().st_size != int(size) or hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
            raise ValueError(file)
        site = "Lib/site-packages/"
        with ZipFile(archive) as z:
            files = [x.filename for x in z.infolist() if not x.is_dir()]
            if kind == "tetra3":
                for n in ("LICENSE.txt", "tetra3/__init__.py", "tetra3/tetra3.py",
                          "tetra3/data/default_database.npz"):
                    if "tetra3-"+url.split("/")[-1]+"/"+n not in files:
                        raise ValueError(n)
                    names.add(site + ("tetra3/LICENSE.txt" if n == "LICENSE.txt" else n))
                continue
            if kind not in ("wheel", "python"):
                raise ValueError(kind)
            for n in files:
                if any(c in n for c in '*?:\\[]$;|') or n.startswith("/") or ".." in n.split("/"):
                    raise ValueError(n)
                name = (site if kind == "wheel" else "")+n
                if name in names:
                    raise ValueError(name)
                names.add(name)
    return sorted(names)


def build(wix, cache, output):
    if output.exists():
        raise FileExistsError(output)
    tree = ET.parse(PROJECT / "windows" / "Setup.wxs")
    product = tree.find(NS+"Product")
    product.set("Version", VERSION)
    product.set("UpgradeCode", str(UPGRADE))
    feature = product.find(NS+"Feature")
    base = product.find(".//"+NS+"Directory[@Id='APPDIR']")
    dirs = {".": ("APPDIR", base)}

    def directory(path):
        key = path.as_posix()
        if key not in dirs:
            parent = directory(path.parent)[1]
            label = "D" + hashlib.sha256(key.encode()).hexdigest()[:24]
            dirs[key] = label, ET.SubElement(parent, NS+"Directory", Id=label, Name=path.name)
        return dirs[key]

    def component(path, name):
        node = ET.SubElement(directory(path)[1], NS+"Component", Id=name, Win64="yes",
                             Guid=str(uuid.uuid5(UPGRADE, name)))
        ET.SubElement(node, NS+"RegistryValue", Root="HKCU", Key=r"Software\StarWeave Public",
                      Name=name, Type="string", Value="[ProductVersion]", KeyPath="yes")
        ET.SubElement(feature, NS+"ComponentRef", Id=name)
        ET.SubElement(node, NS+"RemoveFolder", Id="Empty"+name, On="uninstall")
        return node

    main = component(PurePosixPath("."), "DesktopCode")
    pkg = component(PurePosixPath("starweave"), "PythonCode")
    for index,name in enumerate(members(cache)):
        rel = PurePosixPath("runtime") / name
        ET.SubElement(main, NS+"RemoveFile", Id="Clean"+str(index), Directory=directory(rel.parent)[0],
                      Name=rel.name, On="uninstall")
    for name,(key, node) in sorted(dirs.items(), reverse=True):
        if name == "runtime" or name.startswith("runtime/"):
            ET.SubElement(main, NS+"RemoveFolder", Id="Empty"+key, Directory=key, On="uninstall")

    output.parent.mkdir(parents=True, exist_ok=True)
    icon = PROJECT / "starweave" / "StarWeave.ico"
    with tempfile.TemporaryDirectory(prefix="SWbuild-") as tmp:
        exe = Path(tmp) / "StarWeave.exe"
        csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
        subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/optimize+",
                        "/codepage:65001", "/r:System.IO.Compression.dll",
                        "/r:System.IO.Compression.FileSystem.dll", "/win32icon:"+str(icon),
                        "/resource:"+str(PROJECT/"runtime.lock.tsv")+",packages", "/out:"+str(exe),
                        PROJECT/"windows/Launcher.cs", PROJECT/"windows/Welcome.cs"], cwd=tmp, check=True)
        payload=[(main, exe, exe.name), (main, PROJECT/"windows/Launcher.exe.config", "StarWeave.exe.config")]
        payload += [(main, PROJECT/n, n) for n in ROOT_FILES]
        payload += [(pkg, PROJECT/"starweave"/n, n) for n in ["StarWeave.ico"]+[m+".py" for m in MODULES]]
        for i,(group,path,name) in enumerate(payload):
            if not path.is_file() or path.resolve()!=path:
                raise ValueError(path)
            ET.SubElement(group, NS+"File", Name=name, Source=str(path), Id="Asset"+str(i))
        tree.write(Path(tmp)/"Product.wxs", encoding="utf-8", xml_declaration=True)
        subprocess.run([wix/"candle.exe", "-nologo", "-arch", "x64",
                        "-dIconSource="+str(icon), "Product.wxs"], cwd=tmp, check=True)
        subprocess.run([wix/"light.exe", "-nologo", "-spdb", "-sval", "-o", output,
                        "Product.wixobj"], cwd=tmp, check=True)
    print(output.name, output.stat().st_size, "bytes", hashlib.sha256(output.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wix", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.wix.resolve(strict=True), args.cache.resolve(), args.output.resolve())
