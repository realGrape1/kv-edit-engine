"""Prepare AKV's pinned+verified native SGLang tree without installing packages."""
import importlib.util
from pathlib import Path
path=Path(__file__).resolve().parents[1]/'engines/akv/akv/system/_build.py'
spec=importlib.util.spec_from_file_location('akv_source_build',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
if __name__=='__main__':print(module.prepare())
