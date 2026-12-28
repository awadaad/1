"""Small non-musical, decodable WAV fixtures for real preflight and queue tests."""
import os
from pathlib import Path
from unittest.mock import patch
import wave

import numpy as np


def recording(path, seconds=14, quiet=0):
    rate=8000
    data=np.zeros(seconds*rate,dtype="<i2")
    rng=np.random.default_rng(42)
    pulse=rng.integers(-4500,4500,800,dtype="<i2")
    for start in range(rate*quiet,len(data),rate//2):
        data[start:start+800]=pulse
    with wave.open(str(path),"wb") as stream:
        stream.setparams((1,2,rate,0,"NONE","not compressed"))
        stream.writeframes(data.tobytes())
    return Path(path)


def library(test, folder, title, seconds=14):
    root=Path(folder)/"fixtures"
    root.mkdir(exist_ok=True)
    test.enterContext(patch.dict(os.environ,EDITOR_MUSIC_LIBRARY=str(root)))
    return recording(root/(title+".wav"),seconds)
