#!/usr/bin/env python3
"""Regenerate feax-cudss's sources from a spineax checkout.

feax-cudss is spineax (MIT, John Viljoen) under another name, so that FEAX
users get a prebuilt wheel. This script copies the spineax sources it needs
and renames everything that would collide when both are installed in one
process: the Python package, the XLA FFI target names, the JAX primitive and
effect names, and the factor-cache environment variable.

    python tools/sync_from_spineax.py /path/to/spineax

Files written: CMakeLists.txt, feax_cudss/**, tests/test_solver.py.
pyproject.toml, README.md and LICENSE are maintained by hand.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

COPIES = {
    "spineax/__init__.py": "feax_cudss/__init__.py",
    "spineax/cudss/__init__.py": "feax_cudss/cudss/__init__.py",
    "spineax/cudss/solver.py": "feax_cudss/cudss/solver.py",
    "spineax/cudss/solver.cpp": "feax_cudss/cudss/solver.cpp",
    "spineax/cudss/csr_transpose.cpp": "feax_cudss/cudss/csr_transpose.cpp",
    "tests/cudss/test_solver.py": "tests/test_solver.py",
    "CMakeLists.txt": "CMakeLists.txt",
}

HEADER = {
    ".py": "# Generated from spineax by tools/sync_from_spineax.py; edit there or in spineax.\n",
    ".cpp": "// Generated from spineax by tools/sync_from_spineax.py; edit there or in spineax.\n",
    ".txt": "# Generated from spineax by tools/sync_from_spineax.py; edit there or in spineax.\n",
}


def rename_python(text: str) -> str:
    text = text.replace("SPINEAX_FACTOR_CACHE", "FEAX_CUDSS_FACTOR_CACHE")
    return re.sub(r"spineax", "feax_cudss", text)


def rename_cpp(text: str) -> str:
    old = 'const char* e = std::getenv("SPINEAX_FACTOR_CACHE");'
    new = (
        'const char* e = std::getenv("FEAX_CUDSS_FACTOR_CACHE");\n'
        '        if (!e) e = std::getenv("SPINEAX_FACTOR_CACHE");'
    )
    if old not in text and "FACTOR_CACHE" in text:
        raise SystemExit("solver.cpp: factor-cache getenv not found; update the script")
    text = text.replace(old, new)
    text = text.replace("spineax token", "feax-cudss token")
    text = text.replace("spineax pbatch token", "feax-cudss token")
    return re.sub(r"\bspineax\b", "feax-cudss", text)


def rename_cmake(text: str) -> str:
    text = text.replace("DESTINATION spineax", "DESTINATION feax_cudss")
    text = text.replace("spineax/cudss/", "feax_cudss/cudss/")
    text = text.replace("SPINEAX_TARGETS", "FEAX_CUDSS_TARGETS")
    text = text.replace("Modules install to site-packages/spineax/", "Modules install to site-packages/feax_cudss/")
    text = text.replace("not in spineax code", "not in feax-cudss code")
    text = text.replace("nvcc is NOT required to build spineax", "nvcc is NOT required to build feax-cudss")
    text = text.replace("(spineax/ and nvidia/ are siblings)", "(feax_cudss/ and nvidia/ are siblings)")
    if "spineax" in text:
        left = sorted(set(re.findall(r".{0,30}spineax.{0,30}", text)))
        raise SystemExit(f"CMakeLists.txt: unhandled spineax references: {left}")
    return text


def main(src: Path) -> None:
    for rel_src, rel_dst in COPIES.items():
        text = (src / rel_src).read_text()
        dst = HERE / rel_dst
        if dst.suffix == ".py":
            text = rename_python(text)
        elif dst.suffix == ".cpp":
            text = rename_cpp(text)
        else:
            text = rename_cmake(text)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(HEADER[dst.suffix] + text)
        print(f"wrote {rel_dst}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]).resolve())
