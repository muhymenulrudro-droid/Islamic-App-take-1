import os
import zipfile
import shutil

# --- Automatic Path Detection ---
if os.path.exists('/kaggle/input/fer2013'):
    DATA_DIR = '/kaggle/input/fer2013'
    print("Detected Kaggle environment. Using /kaggle/input/fer2013")
else:
    DATA_DIR = 'data'
    print(f"Using local data directory: {DATA_DIR}")

# --- Copy experiment.py logic here or import it ---
# For a single-cell Kaggle experience, we'll embed the logic.

import argparse
import csv
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ... (Paste experiment.py code here) ...
# Note: In Kaggle, you don't need argparse usually, 
# just set variables at the top.

EPOCHS = 10
BATCH_SIZE = 64
LR = 0.001

# --- (Rest of the experiment.py logic) ---

# ... [Training Code] ...

# --- Final Step: Zip results for easy download ---
def zip_results(output_filename='all_results.zip', source_dir='results'):
    with zipfile.ZipFile(output_filename, 'w', zipfile.ZIP_DEFLATED) as zipf:
        # Zip the results folder
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                zipf.write(os.path.join(root, file), 
                           os.path.relpath(os.path.join(root, file), os.path.join(source_dir, '..')))
        
        # Zip the model weights
        for file in os.listdir('.'):
            if file.endswith('.pth'):
                zipf.write(file)
    print(f"Created {output_filename} containing all models and plots.")

# zip_results()
