#!/usr/bin/env python3
"""Prepare, label, and fine-tune SRG fruit YOLO using saved Raspberry Pi images.

Install: source ~/peach_env/bin/activate
Run: python3 ~/SRG_APPLE_RETRAIN_PI.py prepare
     python3 ~/SRG_APPLE_RETRAIN_PI.py label
     python3 ~/SRG_APPLE_RETRAIN_PI.py train
     python3 ~/SRG_APPLE_RETRAIN_PI.py test

DO NOT replace working weights automatically. Label apple boxes manually; do not train
against YOLO false positives. A Pi 5 CPU train may be slow and memory-intensive.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil

ROOT = Path.home() / 'srg_apple_retraining'
SOURCE = Path.home() / 'srg_apple_automation_results'
WEIGHTS = Path.home() / 'Desktop/peach_apple_detector_v10_best.pt'
ALLOWED = {'.jpg', '.jpeg', '.png'}


def model_and_class():
    from ultralytics import YOLO
    if not WEIGHTS.exists():
        raise FileNotFoundError(f'Model missing: {WEIGHTS}')
    model = YOLO(str(WEIGHTS))
    names = model.names
    found = [int(k) for k, v in names.items() if str(v).lower() == 'apple']
    if len(found) != 1:
        raise RuntimeError(f'Expected exactly one apple class in model.names, got {names}')
    return model, found[0], names


def images():
    return sorted(p for p in SOURCE.iterdir()
                  if p.is_file() and p.suffix.lower() in ALLOWED
                  and ('home_detection' in p.name or 'lower_image_alignment' in p.name)
                  and '_annotated_' not in p.name)


def prepare():
    if not SOURCE.is_dir():
        raise RuntimeError(f'No image folder: {SOURCE}')
    items = images()
    if not items:
        raise RuntimeError('No raw HOME/second images found')
    target = ROOT / 'raw'
    target.mkdir(parents=True, exist_ok=True)
    seen = set()
    n = 0
    for p in items:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        dest = target / p.name
        if not dest.exists():
            shutil.copy2(p, dest)
            n += 1
    print(f'Found {len(items)} captured images; copied {n} new unique images.')
    print('Files:', target)
    print('Next: run `label` to confirm where each apple actually is.')


def label():
    import cv2
    _, apple_class, names = model_and_class()
    if not (ROOT / 'raw').exists():
        raise RuntimeError('Run prepare first.')
    print('Class IDs:', names)
    print('For each photo: drag rectangle around APPLE, then press Enter/Space.')
    print('Press C to clear the rectangle and Esc to SKIP a photo.')
    print('Use a Raspberry Pi graphical desktop, not a headless SSH terminal.')
    label_dir = ROOT / 'verified_labels'
    label_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    skipped = 0
    for path in sorted((ROOT / 'raw').iterdir()):
        if path.suffix.lower() not in ALLOWED:
            continue
        lbl = label_dir / f'{path.stem}.txt'
        if lbl.exists():
            continue
        img = cv2.imread(str(path))
        if img is None:
            print('Cannot load', path)
            continue
        h, w = img.shape[:2]
        factor = min(1.0, 1200.0 / w, 750.0 / h)
        small = cv2.resize(img, (int(w*factor), int(h*factor))) if factor != 1 else img
        cv2.namedWindow('Label apple: Enter accept / Esc skip', cv2.WINDOW_NORMAL)
        print('Label:', path.name, 'image', w, 'x', h, flush=True)
        try:
            x, y, bw, bh = cv2.selectROI('Label apple: Enter accept / Esc skip', small, showCrosshair=True)
        finally:
            cv2.destroyAllWindows()
        if bw < 4 or bh < 4:
            skipped += 1
            print('  skipped (no apple box)')
            continue
        # Bounding box in original pixel dimensions -> normalized YOLO format
        cx = (x + bw/2) / (w*factor)
        cy = (y + bh/2) / (h*factor)
        nw = bw / (w*factor)
        nh = bh / (h*factor)
        if not all(0 < q < 1 for q in (cx, cy, nw, nh)):
            raise RuntimeError(f'Invalid box for {path.name}')
        lbl.write_text(f'{apple_class} {cx:.7f} {cy:.7f} {nw:.7f} {nh:.7f}\n')
        done += 1
        print('  saved', lbl.name)
    print(f'New verified annotations: {done}; skipped: {skipped}.')
    print('Run label again if you skipped any apple images.')


def build_dataset(names):
    labels = ROOT / 'verified_labels'
    raw = ROOT / 'raw'
    pairs = []
    for path in sorted(raw.iterdir()):
        lbl = labels / f'{path.stem}.txt'
        if path.suffix.lower() in ALLOWED and lbl.exists() and lbl.read_text().strip():
            pairs.append((path, lbl))
    if len(pairs) < 10:
        raise RuntimeError(f'Only {len(pairs)} labeled photos. Label at least 10 before training.')
    # Random split is practical but correlated frames may leak across folds.
    rng = random.Random(20261202)
    rng.shuffle(pairs)
    n_val = max(2, int(len(pairs) * 0.2))
    dest = ROOT / 'dataset'
    if dest.exists():
        shutil.rmtree(dest)
    for split, subset in (('val', pairs[:n_val]), ('train', pairs[n_val:])):
        for folder in ('images', 'labels'):
            (dest / folder / split).mkdir(parents=True, exist_ok=True)
        for pic, lbl in subset:
            shutil.copy2(pic, dest / 'images' / split / pic.name)
            shutil.copy2(lbl, dest / 'labels' / split / lbl.name)
    import yaml
    class_list = [str(names[i]) for i in range(max(names) + 1)]
    data = {'path': str(dest), 'train': 'images/train', 'val': 'images/val', 'names': class_list}
    (dest / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False))
    print(f'Train: {len(pairs)-n_val}, validation: {n_val}')
    print('WARNING: Similar sequential frames may overlap train and validation.')
    print('WARNING: This new dataset contains apples only. Preserve original peach+apple dataset for proper retraining.')
    return dest / 'data.yaml'


def train():
    model, _, names = model_and_class()
    data_yaml = build_dataset(names)
    print('Starting limited CPU fine-tune; original weights stay untouched.')
    print('If Pi becomes slow or runs out of RAM, interrupt with Ctrl+C and use Colab instead.')
    result = model.train(data=str(data_yaml), device='cpu', epochs=10, imgsz=640,
                         batch=2, workers=0, project=str(ROOT / 'runs'),
                         name='apple_finetune', exist_ok=False, cache=False,
                         patience=5)
    best = Path(result.save_dir) / 'weights' / 'best.pt'
    print('NEW MODEL (not installed):', best)
    print('Test before replacing the old model. Old model:', WEIGHTS)


def test():
    from ultralytics import YOLO
    runs = list((ROOT / 'runs').glob('*/weights/best.pt')) if (ROOT / 'runs').exists() else []
    if not runs:
        raise RuntimeError('No trained model found; run train first.')
    best = max(runs, key=lambda p: p.stat().st_mtime)
    model = YOLO(str(best))
    test_images = images()[-10:]
    print('New model:', best)
    for img in test_images:
        result = model.predict(source=str(img), imgsz=640, conf=.05, device='cpu', verbose=False)[0]
        apples = [float(b.conf[0]) for b in result.boxes if str(model.names[int(b.cls[0])]).lower() == 'apple']
        print(f'{img.name}: apple conf {max(apples):.3f}' if apples else f'{img.name}: no apple')
    print('Compare to the OLD model using the SAME images before changing automation.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['prepare', 'label', 'train', 'test'])
    args = p.parse_args()
    globals()[args.action]()

if __name__ == '__main__':
    main()
