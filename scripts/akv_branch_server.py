"""Launch the vendored AKV branch fork without changing the experiment environment."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'engines/akv'))
from akv.system.branching.server import main
if __name__=='__main__':main()
