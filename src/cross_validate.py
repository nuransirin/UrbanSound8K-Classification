"""UrbanSound8K: 10 dis test fold'u, 8/1/1 ayrimi.
VS Code terminali: python -u src/cross_validate.py --folds 1
Tum turlar:         python -u src/cross_validate.py
"""
import argparse
import csv
import json
import time
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             f1_score, confusion_matrix)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model import BasitCNN
from model_gru import CNNGRU

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results' / 'cv_final'
MODELS = ROOT / 'models' / 'cv_final'
CLASSES = ['air_conditioner', 'car_horn', 'children_playing', 'dog_bark',
           'drilling', 'engine_idling', 'gun_shot', 'jackhammer', 'siren',
           'street_music']
LABELS = list(range(10))
SEED, BATCH, EPOCHS, PATIENCE = 42, 64, 30, 7
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Adaylar onceki kontrollu deneylerden; test sonuclarina gore degistirilmez.
CNN_CONFIGS = [
    dict(name='referans', lr=0.001, dropout=0.3, augment=False),
    dict(name='lr_dusuk', lr=0.0003, dropout=0.3, augment=False),
    dict(name='dropout_yuksek', lr=0.001, dropout=0.5, augment=False),
    dict(name='dropout_yok', lr=0.001, dropout=0.0, augment=False),
    dict(name='specaugment', lr=0.001, dropout=0.3, augment=True),
]
GRU_CONFIGS = [CNN_CONFIGS[0].copy(), CNN_CONFIGS[4].copy()]


def save_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def seed_all():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)


def scores(y, pred):
    p, r, f, _ = precision_recall_fscore_support(
        y, pred, labels=LABELS, average='macro', zero_division=0)
    return {'accuracy': float(accuracy_score(y, pred)),
            'macro_precision': float(p), 'macro_recall': float(r),
            'macro_f1': float(f)}


def loader(x, y, shuffle=False):
    return DataLoader(TensorDataset(torch.from_numpy(x).unsqueeze(1),
                                    torch.from_numpy(y).long()),
                      batch_size=BATCH, shuffle=shuffle)


def spec_augment(x):
    x = x.clone()
    for i in range(x.size(0)):
        f = np.random.randint(0, 9)
        if f:
            start = np.random.randint(0, x.size(2) - f + 1)
            x[i, :, start:start + f, :] = 0
        t = np.random.randint(0, 21)
        if t:
            start = np.random.randint(0, x.size(3) - t + 1)
            x[i, :, :, start:start + t] = 0
    return x


def build_model(arch, cfg):
    if arch == 'cnn':
        return BasitCNN(dropout=cfg['dropout']).to(DEVICE)
    return CNNGRU(dropout=cfg['dropout'], hidden_size=64).to(DEVICE)


def run_epoch(model, data, loss_fn, optimizer=None, augment=False):
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    labels, predictions = [], []
    with torch.set_grad_enabled(training):
        for xb, yb in data:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            if training:
                if augment:
                    xb = spec_augment(xb)
                optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(yb)
            n += len(yb)
            predictions.extend(logits.argmax(1).detach().cpu().tolist())
            labels.extend(yb.cpu().tolist())
    return {'loss': total_loss / n, **scores(labels, predictions)}


def train_candidate(arch, cfg, xtr, ytr, xva, yva):
    seed_all()
    tr = loader(xtr, ytr, True)
    va = loader(xva, yva)
    model = build_model(arch, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
    loss_fn = nn.CrossEntropyLoss()
    best_loss, best, state, wait = float('inf'), None, None, 0
    history = []
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        train = run_epoch(model, tr, loss_fn, optimizer, cfg['augment'])
        val = run_epoch(model, va, loss_fn)
        history.append({'epoch': epoch, 'train': train, 'val': val})
        if val['loss'] < best_loss:
            best_loss = val['loss']
            best = {'epoch': epoch, **val}
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
        print(f'  {arch} {cfg["name"]} | {epoch:02d}/{EPOCHS} | '
              f'Val loss {val["loss"]:.4f} | Val F1 {val["macro_f1"]:.4f}', flush=True)
        if wait >= PATIENCE:
            break
    if state is None:
        raise RuntimeError('Gecerli checkpoint olusturulamadi.')
    record = {'config': cfg, 'best': best, 'epochs': len(history),
              'seconds': round(time.perf_counter() - start, 2), 'history': history}
    return record, state


def predict_deep(arch, cfg, state, x, y):
    model = build_model(arch, cfg)
    model.load_state_dict(state)
    model.eval()
    predictions, confidences = [], []
    with torch.inference_mode():
        for xb, _ in loader(x, y):
            prob = model(xb.to(DEVICE)).softmax(1)
            conf, pred = prob.max(1)
            predictions.extend(pred.cpu().tolist())
            confidences.extend(conf.cpu().tolist())
    return np.asarray(predictions), confidences


def plot_curve(path, rec):
    history = rec['history']
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, metric in zip(axes, ['loss', 'accuracy', 'macro_f1']):
        for split in ['train', 'val']:
            ax.plot([h['epoch'] for h in history], [h[split][metric] for h in history], label=split)
        ax.axvline(rec['best']['epoch'], color='gray', linestyle='--')
        ax.set(xlabel='Epoch', title=metric)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_fold(test_fold, mfcc, mel, y, fold, names):
    out = RESULTS / f'fold_{test_fold:02d}'
    mod = MODELS / f'fold_{test_fold:02d}'
    out.mkdir(parents=True, exist_ok=True)
    mod.mkdir(parents=True, exist_ok=True)
    done = out / 'sonuc.json'
    if done.exists():
        print(f'Fold {test_fold} tamamlanmis; atlaniyor.')
        return
    val_fold = 10 if test_fold == 1 else test_fold - 1
    tr = (fold != test_fold) & (fold != val_fold)
    va, te = fold == val_fold, fold == test_fold
    print(f'\n===== TEST FOLD {test_fold} | VAL {val_fold} | '
          f'Train {tr.sum()} / Val {va.sum()} / Test {te.sum()} =====', flush=True)
    # SVM: olcekleyici her adayda yalnizca egitim verisiyle fit edilir.
    svm_best, svm_record, svm_trials = None, None, []
    for c in [0.1, 1, 10, 100]:
        start = time.perf_counter()
        pipe = make_pipeline(StandardScaler(), SVC(C=c, kernel='rbf', gamma='scale'))
        pipe.fit(mfcc[tr], y[tr])
        val = scores(y[va], pipe.predict(mfcc[va]))
        rec = {'C': c, 'val': val, 'seconds': round(time.perf_counter() - start, 2)}
        svm_trials.append(rec)
        if svm_record is None or val['macro_f1'] > svm_record['val']['macro_f1']:
            svm_best, svm_record = pipe, rec
        print(f'  SVM C={c} | Val F1 {val["macro_f1"]:.4f}', flush=True)
    # Mel normalizasyonu yalnizca egitim fold'lariyla hesaplanir.
    xtr = mel[tr]
    mean, std = float(xtr.mean()), float(xtr.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError('Gecersiz normalizasyon standart sapmasi.')
    xtr -= mean
    xtr /= std
    xva = (mel[va] - mean) / std
    selected = {}
    all_trials = {'svm': svm_trials}
    for arch, configs in [('cnn', CNN_CONFIGS), ('cnn_gru', GRU_CONFIGS)]:
        best_rec, best_state = None, None
        trials = []
        for cfg in configs:
            rec, state = train_candidate(arch, cfg, xtr, y[tr], xva, y[va])
            trials.append(rec)
            # Checkpoint val loss ile, aday secimi val macro F1 ile.
            if best_rec is None or rec['best']['macro_f1'] > best_rec['best']['macro_f1']:
                best_rec, best_state = rec, state
        selected[arch] = (best_rec, best_state)
        all_trials[arch] = trials
        print(f'  SECILEN {arch}: {best_rec["config"]["name"]} | '
              f'Val F1 {best_rec["best"]["macro_f1"]:.4f}', flush=True)
    # Tum secimler bittikten sonra sadece secilen modeller test edilir.
    xte = (mel[te] - mean) / std
    true = y[te]
    indices = np.flatnonzero(te)
    predictions = {}
    test_results = {}
    svm_pred = svm_best.predict(mfcc[te])
    predictions['svm'] = (svm_pred, [None] * len(true))
    test_results['svm'] = {'selected': svm_record, 'test': scores(true, svm_pred)}
    joblib.dump(svm_best, mod / 'svm.joblib')
    for arch, (rec, state) in selected.items():
        cfg = rec['config']
        pred, conf = predict_deep(arch, cfg, state, xte, true)
        predictions[arch] = (pred, conf)
        test_results[arch] = {'selected': {k: v for k, v in rec.items() if k != 'history'},
                              'test': scores(true, pred)}
        torch.save({'model': state, 'ort': mean, 'std': std, 'mimari': arch,
                    'ayarlar': {**cfg, 'seed': SEED, 'batch': BATCH, 'epoch': EPOCHS,
                                'patience': PATIENCE, 'hidden_size': 64},
                    'test_fold': test_fold, 'val_fold': val_fold}, mod / f'{arch}.pt')
        plot_curve(out / f'{arch}_egriler.png', rec)
    for arch, (pred, conf) in predictions.items():
        rows = [dict(index=int(idx), fold=test_fold, dosya=str(names[idx]),
                     gercek=int(t), tahmin=int(p), guven=c)
                for idx, t, p, c in zip(indices, true, pred, conf)]
        write_csv(out / f'{arch}_tahminler.csv', rows)
        cm = confusion_matrix(true, pred, labels=LABELS)
        test_results[arch]['confusion_matrix'] = cm.tolist()
        print(f'  TEST {arch}: {test_results[arch]["test"]}', flush=True)
    save_json(out / 'adaylar.json', all_trials)
    # Tamamlanma isareti en son yazilir; yarim tur yeniden calistirilabilir.
    save_json(done, {'test_fold': test_fold, 'val_fold': val_fold,
                     'train_folds': sorted(set(fold[tr].tolist())),
                     'counts': {'train': int(tr.sum()), 'val': int(va.sum()), 'test': int(te.sum())},
                     'models': test_results})


def summarize():
    records = []
    for fold_id in range(1, 11):
        path = RESULTS / f'fold_{fold_id:02d}' / 'sonuc.json'
        if path.exists():
            records.append(json.loads(path.read_text(encoding='utf-8')))
    if not records:
        return
    rows, summary = [], []
    for arch in ['svm', 'cnn', 'cnn_gru']:
        model_records = [r['models'][arch] for r in records]
        for r, m in zip(records, model_records):
            sel = m['selected']
            rows.append({'model': arch, 'test_fold': r['test_fold'], 'val_fold': r['val_fold'],
                         'ayar': str(sel['C']) if arch == 'svm' else sel['config']['name'],
                         'val_macro_f1': sel['val']['macro_f1'] if arch == 'svm' else sel['best']['macro_f1'],
                         **m['test']})
        s = {'model': arch, 'tur_sayisi': len(records)}
        for metric in ['accuracy', 'macro_precision', 'macro_recall', 'macro_f1']:
            values = np.array([m['test'][metric] for m in model_records])
            s[metric + '_mean'] = float(values.mean())
            s[metric + '_std'] = float(values.std(ddof=1)) if len(values) > 1 else None
        summary.append(s)
        cm = np.sum([m['confusion_matrix'] for m in model_records], axis=0)
        np.savetxt(RESULTS / f'{arch}_cm.csv', cm, fmt='%d', delimiter=',')
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(cm, cmap='Blues')
        ax.set(xticks=LABELS, yticks=LABELS, xticklabels=CLASSES, yticklabels=CLASSES,
               xlabel='Tahmin', ylabel='Gercek', title=f'{arch} | {len(records)} fold')
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
        for i in LABELS:
            for j in LABELS:
                ax.text(j, i, str(cm[i, j]), ha='center', va='center',
                        color='white' if cm[i, j] > cm.max() / 2 else 'black', fontsize=8)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(RESULTS / f'{arch}_cm.png', dpi=150)
        plt.close(fig)
        per_class = []
        for i, name in enumerate(CLASSES):
            tp = int(cm[i, i]); support = int(cm[i, :].sum()); predicted = int(cm[:, i].sum())
            p = tp / predicted if predicted else 0.0
            r = tp / support if support else 0.0
            per_class.append({'class': name, 'precision': p, 'recall': r,
                              'f1': 2*p*r/(p+r) if p+r else 0.0, 'support': support})
        write_csv(RESULTS / f'{arch}_sinif_sonuclari.csv', per_class)
    write_csv(RESULTS / 'fold_sonuclari.csv', rows)
    write_csv(RESULTS / 'ozet.csv', summary)
    print(f'\n===== {len(records)}/10 TAMAMLANAN FOLD =====')
    for s in summary:
        print(f'{s["model"]}: Accuracy {s["accuracy_mean"]:.4f} | '
              f'Macro F1 {s["macro_f1_mean"]:.4f} | F1 std {s["macro_f1_std"]}')
    print('Sonuclar:', RESULTS)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folds', nargs='+', type=int, choices=range(1, 11), default=list(range(1, 11)))
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    print('Cihaz:', DEVICE, flush=True)
    with np.load(ROOT / 'data' / 'ozellikler.npz', allow_pickle=False) as data:
        mfcc, mel, y, fold, names = (data[k] for k in ['mfcc', 'mel', 'etiket', 'fold', 'dosya'])
    n = len(y)
    if mfcc.shape != (n, 80) or mel.shape != (n, 64, 173) or len(fold) != n or len(names) != n:
        raise ValueError('Ozellik boyutlari beklenen bicimde degil.')
    if set(np.unique(fold)) != set(range(1, 11)) or set(np.unique(y)) != set(LABELS):
        raise ValueError('Fold veya sinif etiketleri beklenen bicimde degil.')
    print(f'Kayit sayisi: {n}', flush=True)
    for f in sorted(set(args.folds)):
        run_fold(f, mfcc, mel, y, fold, names)
        summarize()


if __name__ == '__main__':
    main()
