"""The Python package: the C engine built as a plain shared library (loaded with ctypes, so it
uses no Python API), the Python module, and the model and span table as package data.

    pip install tasmee       # from PyPI; or `pip install .` in a checkout

The library uses no Python API, so it is built against the stable ABI: one wheel per platform
serves every Python 3.9+.
"""
import glob
import os
import re
import shutil
import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext
from setuptools.command.build_py import build_py

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = {
    "model.tsm": "Sources/TasmeeEngine/Model/tasmee/model.tsm",
    "word_spans.json": "Sources/TasmeeEngine/Resources/tasmee/word_spans.json",
}

with open(os.path.join(HERE, "android/tasmee/build.gradle.kts")) as f:
    VERSION = re.search(r'"VERSION"\)\.orElse\("([^"]*)"\)', f.read()).group(1)


class BuildPy(build_py):
    """Puts the model, the table and the version into the package."""

    def run(self):
        super().run()
        out = os.path.join(self.build_lib, "tasmee")
        os.makedirs(os.path.join(out, "data"), exist_ok=True)
        for name, source in DATA.items():
            shutil.copyfile(os.path.join(HERE, source), os.path.join(out, "data", name))
        with open(os.path.join(out, "_version.py"), "w") as f:
            f.write(f'version = "{VERSION}"\n')


class BuildExt(build_ext):
    """The library as c/CMakeLists.txt builds it, with whichever compiler the platform has."""

    def build_extension(self, ext):
        if self.compiler.compiler_type == "msvc":
            # No fused multiply-add the code did not ask for (tsm_math.h says the same in a pragma).
            ext.extra_compile_args = ["/std:c11", "/O2", "/fp:precise", "/utf-8"]
            ext.define_macros = ext.define_macros + [("_CRT_SECURE_NO_WARNINGS", None)]
        else:
            ext.extra_compile_args = ["-std=c11", "-O3", "-ffp-contract=off", "-fvisibility=hidden"]
            if sys.platform != "win32":      # MinGW has the math functions in its C runtime
                ext.libraries = ext.libraries + ["m"]
        super().build_extension(ext)

    def get_export_symbols(self, ext):
        # ctypes loads this library; it is no Python module, so there is no PyInit__native for
        # the linker to export. What it exports is the header's TSM_API functions.
        return ext.export_symbols


setup(
    version=VERSION,
    packages=["tasmee"],
    package_dir={"": "python"},
    cmdclass={"build_py": BuildPy, "build_ext": BuildExt},
    ext_modules=[Extension(
        "tasmee._native",
        sources=sorted(glob.glob("c/src/*.c")),
        include_dirs=["c/include", "c/src"],
        define_macros=[("_DEFAULT_SOURCE", None), ("NDEBUG", None), ("TSM_SHARED", None), ("TSM_BUILD", None)],
        py_limited_api=True,
    )],
    options={"bdist_wheel": {"py_limited_api": "cp39"}},
)
