import os
import sys

# Tests run from WARP/ and import `src.*` from it (drivers put WARP/ on sys.path themselves).
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
