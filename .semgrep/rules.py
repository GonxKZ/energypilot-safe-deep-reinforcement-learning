"""Examples of what the rules of this folder have to find, and of what they have to let through. Nobody runs this file."""

import os
import subprocess

# ruleid: pickle
import pickle

import numpy as np
import torch
import yaml

# ruleid: torch-load-without-weights-only
weights = torch.load("policy.pt")
# ruleid: torch-load-without-weights-only
weights = torch.load("policy.pt", weights_only=False)
# ok: torch-load-without-weights-only
weights = torch.load("policy.pt", map_location="cpu", weights_only=True)

# ruleid: pickle
rows = np.load("rows.npy", allow_pickle=True)
# ok: pickle
rows = np.load("rows.npy")

# ruleid: yaml-that-builds-objects
config = yaml.load(open("demo.yaml"), Loader=yaml.FullLoader)
# ruleid: yaml-that-builds-objects
config = yaml.unsafe_load("a: 1")
# ok: yaml-that-builds-objects
config = yaml.safe_load("a: 1")

# ruleid: command-through-a-shell
subprocess.run("git status", shell=True)
# ruleid: command-through-a-shell
os.system("git status")
# ok: command-through-a-shell
subprocess.run(["git", "status"], check=True)

# ruleid: path-of-one-machine
data = "/home/somebody/data/homes.csv"
# ruleid: path-of-one-machine
data = "C:\\data\\homes.csv"
# ok: path-of-one-machine
data = "data/homes.csv"
# ok: path-of-one-machine
processor = "/proc/cpuinfo"
# ok: path-of-one-machine
message = "km/home/week"
