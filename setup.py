import io
import os
import re

from setuptools import find_packages, setup
from setuptools_rust import Binding, RustExtension

__version__ = re.search(
    r'__version__\s*=\s*[\'"]([^\'"]*)[\'"]',
    io.open("covjsonkit/version.py", encoding="utf_8_sig").read(),
).group(1)

with open("requirements.txt") as f:
    requirements = f.read().splitlines()

# The native helper (separator insertion for covjsonkit.stream) is optional by default: if the Rust build
# fails, or there is no Rust toolchain, the package installs without it and covjsonkit.stream falls back to
# pure Python.  COVJSONKIT_RUST selects the behaviour explicitly:
#   unset / "auto"  build it, but do not fail the install if that does not work
#   "1"             build it and fail if that does not work (used for the release wheels)
#   "0"             do not build it
_rust_mode = os.environ.get("COVJSONKIT_RUST", "auto").strip().lower()
if _rust_mode not in {"auto", "0", "1"}:
    raise SystemExit(f"COVJSONKIT_RUST must be unset, 'auto', '0' or '1', not {_rust_mode!r}")

rust_extensions = []
if _rust_mode != "0":
    rust_extensions.append(
        RustExtension(
            target="covjsonkit._rs",
            path="rust/Cargo.toml",
            binding=Binding.PyO3,
            py_limited_api=True,
            debug=False,
            optional=_rust_mode == "auto",
        )
    )

setup(
    name="covjsonkit",
    version=__version__,
    description="""ECMWF library for encoding and decoding coerageJSON files/objects of meteorlogical features such as
                   vertical profiles and time series.""",
    long_description="",
    url="https://github.com/ecmwf/covjsonkit",
    author="ECMWF",
    author_email="James.Hawkes@ecmwf.int, Adam.Warde@ecmwf.int, Mathilde.Leuridan@ecmwf.int",
    packages=find_packages(),
    zip_safe=False,
    include_package_data=True,
    install_requires=requirements,
    package_data={"covjsonkit": ["data/*.json"]},
    python_requires=">=3.10",
    rust_extensions=rust_extensions,
    # abi3 wheels: the extension is built against the Python 3.10 limited API (pyo3 feature abi3-py310), so
    # one wheel per platform serves every CPython >= 3.10 and is tagged cp310-abi3 explicitly.
    options={"bdist_wheel": {"py_limited_api": "cp310"}},
)
