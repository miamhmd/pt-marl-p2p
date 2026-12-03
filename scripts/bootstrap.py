"""Provision the pinned Linux x86_64 environment without changing system Python."""

import hashlib
import io
import json
from pathlib import Path
import platform
import subprocess
import urllib.request
import zipfile

UV_VERSION = "0.13.12"
UV_WHEEL_SHA256 = "b474962e22ab0a1ee00921698763df427e944c166e27b0699c7f87db4dc80f7a"
ROOT = Path(__file__).resolve().parents[1]


def main():
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise SystemExit("The tested Phase 0 environment targets Linux x86_64 CPU.")
    binary = ROOT/".tools/uv"
    if not binary.exists():
        with urllib.request.urlopen(f"https://pypi.org/pypi/uv/{UV_VERSION}/json", timeout=30) as response:
            metadata = json.load(response)
        candidates = [item for item in metadata["urls"]
                      if "manylinux_2_17_x86_64" in item["filename"] and item["filename"].endswith(".whl")]
        if len(candidates) != 1 or candidates[0]["digests"]["sha256"] != UV_WHEEL_SHA256:
            raise SystemExit("Pinned uv wheel metadata mismatch")
        with urllib.request.urlopen(candidates[0]["url"], timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != UV_WHEEL_SHA256:
            raise SystemExit("Pinned uv wheel checksum mismatch")
        with zipfile.ZipFile(io.BytesIO(data)) as wheel:
            entries = [name for name in wheel.namelist() if name.endswith("/scripts/uv")]
            if len(entries) != 1:
                raise SystemExit("Unexpected uv wheel layout")
            binary.parent.mkdir(exist_ok=True)
            binary.write_bytes(wheel.read(entries[0]))
        binary.chmod(0o755)
    reported = subprocess.check_output([str(binary), "--version"], text=True).split()
    if reported[1] != UV_VERSION:
        raise SystemExit(f"Expected uv {UV_VERSION}, found {reported}")
    python_version = (ROOT/".python-version").read_text().strip()
    subprocess.run([str(binary), "python", "install", python_version], cwd=ROOT, check=True)
    subprocess.run([str(binary), "sync", "--locked", "--python", python_version], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
