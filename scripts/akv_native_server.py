"""Launch the native SGLang runtime from AKV's verified prepared source tree."""
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
akv=root/'engines/akv'
source=akv/'akv/system/.sglang/python'
if not(source/'sglang').is_dir():
    raise SystemExit('Prepare the verified source tree first with scripts/prepare_akv_native.py')
sys.path[:0]=[str(source),str(akv)]
from akv.system.native.server import main
if __name__=='__main__':main()
