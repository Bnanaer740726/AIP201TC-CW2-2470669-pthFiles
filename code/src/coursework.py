"""Oxford-IIIT Pet data, three ResNet-18 strategies, and a random-feature control.

Weichu Zeng, 2470669. No dataset wrappers are used.
"""
from __future__ import annotations

import os
os.environ.setdefault('TORCH_CUDNN_V8_API_DISABLED', '1')
import csv
import hashlib
import json
import random
import tarfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from torchvision.models import resnet18, ResNet18_Weights

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
SPLIT_SEED = 2470669
RUN_SEEDS = (42, 43, 44)
METHODS = ('scratch', 'frozen_random', 'frozen', 'finetune')
WEIGHTS = ResNet18_Weights.IMAGENET1K_V1


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding='utf-8')


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def worker_seed(_):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def transform(training=False):
    operations = [transforms.Resize(256, interpolation=InterpolationMode.BILINEAR,
                                    antialias=True)]
    if training:
        operations += [transforms.RandomCrop(224), transforms.RandomHorizontalFlip(0.5)]
    else:
        operations += [transforms.CenterCrop(224)]
    return transforms.Compose(operations + [transforms.ToTensor(),
                                           transforms.Normalize(MEAN, STD)])


def extract_raw(data_root):
    """Extract original archives, rejecting paths outside the data directory."""
    root = Path(data_root).resolve()
    mirror = root / 'oxford-iiit-pet.tgz'
    archives = [('oxford-iiit-pet.tgz', 'oxford-iiit-pet')] if mirror.exists() else [
        ('images.tar.gz', 'images'), ('annotations.tar.gz', 'annotations')]
    for filename, expected in archives:
        if not (root / expected).is_dir():
            with tarfile.open(root / filename, 'r:gz') as archive:
                for member in archive.getmembers():
                    target = (root / member.name).resolve()
                    if not target.is_relative_to(root) or member.issym() or member.islnk():
                        raise ValueError(f'Unsafe archive member: {member.name}')
                archive.extractall(root, filter='data')
    if mirror.exists():
        for name in ('images', 'annotations'):
            if not (root / name).exists():
                (root / 'oxford-iiit-pet' / name).rename(root / name)
    return [name for name, _ in archives]


def parse_annotations(path):
    rows = []
    for line in Path(path).read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        name, class_id, species, species_breed_id = line.split()
        rows.append({'image_id': name, 'filename': name + '.jpg',
                     'label': int(class_id) - 1, 'species': int(species),
                     'species_breed_id': int(species_breed_id),
                     'breed': name.rsplit('_', 1)[0]})
    return rows


def prepare_data(data_root, results_root):
    root, results = Path(data_root), Path(results_root)
    results.mkdir(parents=True, exist_ok=True)
    source_archives = extract_raw(root)
    trainval = parse_annotations(root / 'annotations/trainval.txt')
    test = parse_annotations(root / 'annotations/test.txt')
    assert len({r['image_id'] for r in trainval + test}) == len(trainval) + len(test)
    assert set(r['label'] for r in trainval + test) == set(range(37))
    names, species = [], []
    for label in range(37):
        group = [r for r in trainval + test if r['label'] == label]
        assert len({r['breed'] for r in group}) == len({r['species'] for r in group}) == 1
        names.append(group[0]['breed'])
        species.append(group[0]['species'])
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    splits = {'train': [], 'val': [], 'test': sorted(test, key=lambda r: r['image_id'])}
    for label in range(37):
        group = sorted([r for r in trainval if r['label'] == label], key=lambda r: r['image_id'])
        order = torch.randperm(len(group), generator=generator).tolist()
        n_val = round(len(group) * 0.2)
        splits['val'] += [group[i] for i in order[:n_val]]
        splits['train'] += [group[i] for i in order[n_val:]]
    for rows in splits.values():
        rows.sort(key=lambda r: r['image_id'])
    info = {'class_names': names, 'class_species': species, 'split_seed': SPLIT_SEED,
            'split_rule': 'Official test unchanged; seeded per-class 80/20 split of trainval',
            'preprocessing': {'resize_short_side': 256, 'crop': 224, 'interpolation': 'bilinear',
                              'antialias': True, 'mean': MEAN, 'std': STD,
                              'train': 'random crop; horizontal flip p=0.5',
                              'validation_test_inference': 'center crop'},
            'archives': {}, 'subsets': {}, 'image_modes': {}, 'image_sizes': {},
            'unlisted_jpeg_files': 0, 'exact_cross_split_duplicates': []}
    for name in source_archives:
        p = root / name
        info['archives'][name] = {'bytes': p.stat().st_size, 'sha256': sha256(p)}
    hash_to_sample, widths, heights = {}, [], []
    for split, rows in splits.items():
        counts = [sum(r['label'] == c for r in rows) for c in range(37)]
        info['subsets'][split] = {'n': len(rows), 'per_class': counts,
                                  'cats': sum(r['species'] == 1 for r in rows),
                                  'dogs': sum(r['species'] == 2 for r in rows)}
        for row in rows:
            path = root / 'images' / row['filename']
            with Image.open(path) as image:
                image.load()
                mode = image.mode
                widths.append(image.width)
                heights.append(image.height)
                info['image_modes'][mode] = info['image_modes'].get(mode, 0) + 1
                assert image.convert('RGB').getbands() == ('R', 'G', 'B')
            digest = sha256(path)
            if digest in hash_to_sample and hash_to_sample[digest][0] != split:
                info['exact_cross_split_duplicates'].append([hash_to_sample[digest], [split, row['image_id']]])
            hash_to_sample[digest] = (split, row['image_id'])
    if info['exact_cross_split_duplicates']:
        raise ValueError('Exact duplicate images cross official splits; revise the protocol explicitly.')
    listed = {r['filename'] for rows in splits.values() for r in rows}
    info['unlisted_jpeg_files'] = len({p.name for p in (root / 'images').glob('*.jpg')} - listed)
    info['image_sizes'] = {'width_min_max': [min(widths), max(widths)],
                           'height_min_max': [min(heights), max(heights)]}
    save_json(results / 'manifest.json', splits)
    save_json(results / 'data_summary.json', info)
    with (results / 'class_counts.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['class_index', 'breed', 'species', 'train', 'validation', 'test'])
        for c in range(37):
            writer.writerow([c, names[c], 'cat' if species[c] == 1 else 'dog',
                             *(info['subsets'][s]['per_class'][c] for s in ('train', 'val', 'test'))])
    return splits, info


class PetDataset(Dataset):
    """Read a raw JPEG and its annotation-derived label; no automatic downloads."""
    def __init__(self, data_root, rows, training=False):
        self.root, self.rows = Path(data_root) / 'images', rows
        self.transform = transform(training)
        self.after_resize = transforms.Compose(self.transform.transforms[1:])
        self.resized_cache = {}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        if index not in self.resized_cache:
            with Image.open(self.root / row['filename']) as image:
                self.resized_cache[index] = self.transform.transforms[0](image.convert('RGB'))
        tensor = self.after_resize(self.resized_cache[index])
        return tensor, row['label']


def create_model(method, pretrained=True):
    if method not in METHODS:
        raise ValueError(f'Unknown method: {method}')
    model = resnet18(weights=WEIGHTS if pretrained and method in {'frozen', 'finetune'} else None)
    if method in {'frozen', 'frozen_random'}:
        for parameter in model.parameters():
            parameter.requires_grad_(False)
    model.fc = nn.Linear(512, 37)
    return model


def make_loader(dataset, seed, batch_size, workers, shuffle=False):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),
                      num_workers=workers, pin_memory=torch.cuda.is_available(),
                      persistent_workers=workers > 0, worker_init_fn=worker_seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits_all, labels_all = [], []
    for images, labels in loader:
        logits_all.append(model(images.to(device, non_blocking=True)).float().cpu())
        labels_all.append(labels)
    logits, labels = torch.cat(logits_all), torch.cat(labels_all)
    probabilities = logits.softmax(1)
    predictions = logits.argmax(1)
    recalls = [(predictions[labels == c] == c).float().mean().item() for c in range(37)]
    return {'loss': nn.functional.cross_entropy(logits, labels).item(),
            'accuracy': (predictions == labels).float().mean().item(),
            'macro_recall': float(np.mean(recalls))}, probabilities, labels


def train_one(method, seed, data_root, output_root, epochs=40, batch_size=64, workers=6):
    root = Path(output_root)
    results, checkpoints = root / 'results', root / 'models'
    checkpoints.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoints / f'{method}_seed{seed}.pth'
    history_path = results / f'{method}_seed{seed}_history.json'
    if checkpoint_path.exists() and history_path.exists():
        history = json.loads(history_path.read_text())
        if history.get('completed_epochs') == epochs:
            print(f'SKIP completed {method} seed={seed}', flush=True)
            return history
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    manifest = json.loads((results / 'manifest.json').read_text())
    info = json.loads((results / 'data_summary.json').read_text())
    train_loader = make_loader(PetDataset(data_root, manifest['train'], True), seed,
                               batch_size, workers, shuffle=True)
    val_loader = make_loader(PetDataset(data_root, manifest['val']), seed, batch_size,
                             workers)
    model = create_model(method).to(device)
    lr = 1e-4 if method == 'finetune' else 1e-3
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                                  lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=0.1)
    use_amp = device.type == 'cuda' and torch.cuda.is_bf16_supported()
    config = {'method': method, 'seed': seed, 'epochs': epochs, 'batch_size': batch_size,
              'workers': workers, 'optimizer': 'Adam', 'learning_rate': lr,
              'betas': [0.9, 0.999], 'eps': 1e-8, 'weight_decay': 1e-4,
              'scheduler': {'name': 'StepLR', 'step_size': 15, 'gamma': 0.1},
              'loss': 'unweighted cross-entropy', 'training_precision': 'BF16 autocast' if use_amp else 'FP32',
              'validation_test_precision': 'FP32', 'selection': 'minimum validation CE; earliest tie',
              'torch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
              'numpy': np.__version__, 'gpu': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
              'gpu_total_bytes': torch.cuda.get_device_properties(0).total_memory if device.type == 'cuda' else 0,
              'total_parameters': sum(p.numel() for p in model.parameters()),
              'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
              'pretrained_weights': WEIGHTS.name if method in {'frozen', 'finetune'} else 'none',
              'pretrained_url': WEIGHTS.url if method in {'frozen', 'finetune'} else None,
              'manifest_sha256': sha256(results / 'manifest.json')}
    history = {'config': config, 'epochs': [], 'best_epoch': None}
    best_loss = float('inf')
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        if method in {'frozen', 'frozen_random'}:
            model.eval()
            model.fc.train()
        else:
            model.train()
        train_sum = train_correct = total = 0
        epoch_lr = optimizer.param_groups[0]['lr']
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            context = torch.autocast('cuda', dtype=torch.bfloat16) if use_amp else nullcontext()
            with context:
                logits = model(images)
                loss = nn.functional.cross_entropy(logits, labels)
            if not torch.isfinite(loss):
                raise RuntimeError('Non-finite training loss')
            loss.backward()
            optimizer.step()
            train_sum += loss.item() * len(labels)
            train_correct += (logits.argmax(1) == labels).sum().item()
            total += len(labels)
        val, _, _ = evaluate(model, val_loader, device)
        row = {'epoch': epoch, 'lr': epoch_lr, 'train_loss': train_sum / total,
               'train_accuracy': train_correct / total, 'val_loss': val['loss'],
               'val_accuracy': val['accuracy'], 'seconds': time.perf_counter() - epoch_start}
        history['epochs'].append(row)
        if val['loss'] < best_loss:
            best_loss, history['best_epoch'] = val['loss'], epoch
            checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                          'architecture': 'torchvision.models.resnet18; Linear(512,37)',
                          'class_names': info['class_names'], 'class_species': info['class_species'],
                          'preprocessing': info['preprocessing'], 'config': config,
                          'selected_epoch': epoch, 'validation_loss': best_loss,
                          'validation_accuracy': val['accuracy']}
            torch.save(checkpoint, checkpoint_path)
        scheduler.step()
        save_json(history_path, history)
        print(f'{method} seed={seed} epoch={epoch:02d}/{epochs} '
              f'train_CE={row["train_loss"]:.4f} val_CE={val["loss"]:.4f} '
              f'val_acc={100*val["accuracy"]:.2f}% seconds={row["seconds"]:.1f}', flush=True)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    history['training_seconds'] = time.perf_counter() - started
    history['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0
    history['completed_epochs'] = epochs
    history['checkpoint_sha256'] = sha256(checkpoint_path)
    save_json(history_path, history)
    return history


def evaluate_completed(data_root, output_root, workers=6):
    root = Path(output_root)
    results = root / 'results'
    manifest = json.loads((results / 'manifest.json').read_text())
    info = json.loads((results / 'data_summary.json').read_text())
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = make_loader(PetDataset(data_root, manifest['test']), 0, 64, workers)
    rows = []
    for method in METHODS:
        for seed in RUN_SEEDS:
            stem = f'{method}_seed{seed}'
            checkpoint = torch.load(root / 'models' / (stem + '.pth'), map_location='cpu', weights_only=True)
            model = create_model(method, pretrained=False).to(device)
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            metrics, probabilities, labels = evaluate(model, loader, device)
            history = json.loads((results / (stem + '_history.json')).read_text())
            row = {'method': method, 'seed': seed, **metrics,
                   'selected_epoch': checkpoint['selected_epoch'],
                   'validation_accuracy': checkpoint['validation_accuracy'],
                   'training_seconds': history['training_seconds'],
                   'peak_gpu_allocated_bytes': history['peak_gpu_allocated_bytes']}
            rows.append(row)
            with (results / (stem + '_predictions.csv')).open('w', newline='', encoding='utf-8') as stream:
                writer = csv.writer(stream)
                writer.writerow(['image_id', 'true_index', 'true_class', 'species',
                                 'predicted_index', 'predicted_class', 'confidence', 'correct'])
                predictions = probabilities.argmax(1)
                for sample, truth, pred, prob in zip(manifest['test'], labels, predictions, probabilities):
                    writer.writerow([sample['image_id'], int(truth), info['class_names'][truth],
                                     sample['species'], int(pred), info['class_names'][pred],
                                     float(prob[pred]), int(truth == pred)])
            torch.save({'probabilities': probabilities, 'labels': labels}, results / (stem + '_probabilities.pt'))
            print(f'TEST {method} seed={seed} accuracy={metrics["accuracy"]:.6f}', flush=True)
            del model
    save_json(results / 'test_results.json', rows)
    with (results / 'test_results.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
