"""Standalone comparison only. Run with the Space's Python dependencies on CUDA."""
import os
import sys
import time
import json
import random
from pathlib import Path
import argparse

parser=argparse.ArgumentParser()
parser.add_argument('space',type=Path)
parser.add_argument('checkpoints',type=Path)
parser.add_argument('reference',type=Path)
parser.add_argument('--gpu',default='0')
parser.add_argument('--runs',type=int,default=3)
args=parser.parse_args()
os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
os.environ['TQDM_DISABLE']='1'
sys.path.insert(0,str(args.space.resolve()))
import torch
import numpy as np
from src.chatterbox.mtl_tts import ChatterboxMultilingualTTS

text="Good morning! The first light is falling across the water, and the whole coast is waking up."
model=ChatterboxMultilingualTTS.from_local(args.checkpoints, 'cuda')
print(torch.cuda.get_device_name(0), torch.__version__,flush=True)
for run in range(args.runs+1):
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    torch.cuda.synchronize()
    t=time.perf_counter()
    wav=model.generate(text, 'en', audio_prompt_path=str(args.reference))
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-t
    seconds=wav.shape[-1]/model.sr
    print(json.dumps(dict(run=run,seconds=seconds,elapsed=elapsed,rtf=elapsed/seconds)),flush=True)
