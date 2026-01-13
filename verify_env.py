#!/usr/bin/env python
import os, sys, platform
os.environ["DGLBACKEND"] = "pytorch"
os.environ["DGL_GRAPHBOLT_USE"] = "0"
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

print("=== Environment Check ===")
print("Python:", sys.executable)
print("Platform:", platform.platform())

print("\n=== Core Stack ===")
import numpy as np
import torch
import dgl
import cv2
import histocartography
from histocartography.preprocessing import NucleiExtractor
print(f"NumPy: {np.__version__}")
print(f"Torch: {torch.__version__} (MPS: {torch.backends.mps.is_available()})")
print(f"DGL: {dgl.__version__}")
print(f"OpenCV: {cv2.__version__}")
print("Histocartography: NucleiExtractor ready")

print("\n=== PathFinder Ready ===")
print("✅ Run: python PathFinder/generate_hact_graphs.py")
