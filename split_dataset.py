# split_dataset.py
import os, shutil, random
from glob import glob

def make_splits(src_dir, dest_dir, val_ratio=0.15, test_ratio=0.15, seed=42):
    random.seed(seed)
    classes = [d for d in os.listdir(src_dir) if os.path.isdir(os.path.join(src_dir,d))]
    for cls in classes:
        imgs = glob(os.path.join(src_dir, cls, "*"))
        random.shuffle(imgs)
        n = len(imgs)
        n_val = int(n * val_ratio)
        n_test = int(n * test_ratio)
        train = imgs[n_val+n_test:]
        val = imgs[:n_val]
        test = imgs[n_val:n_val+n_test]
        for split, files in [('train',train), ('val',val), ('test',test)]:
            out_dir = os.path.join(dest_dir, split, cls)
            os.makedirs(out_dir, exist_ok=True)
            for f in files:
                shutil.copy(f, out_dir)
