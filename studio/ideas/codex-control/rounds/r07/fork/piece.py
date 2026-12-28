from pathlib import Path
import sys
dest=Path(__file__).resolve().parent
sys.path.insert(0,str(dest.parents[0]))
import experiment
def piece():
    return experiment.piece(dest)
