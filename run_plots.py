"""IDRiD plots. Also embedded in the standalone Colab notebook."""
import warnings
from functools import wraps

import numpy as np
from matplotlib.figure import Figure


def optional_plot(func):
    @wraps(func)
    def render(*args, **kwargs):
        try:
            func(*args, **kwargs)
        except Exception as error:
            warnings.warn(f"{func.__name__}: {error}")
    return render


def save_chart(fig, folder, name):
    folder.mkdir(parents=True, exist_ok=True)
    for extension in ('png', 'svg'):
        target = folder / f'{name}.{extension}'
        temp = target.with_suffix('.tmp')
        fig.savefig(temp, format=extension, dpi=150, bbox_inches='tight')
        temp.replace(target)
    fig.clear()


SCORES = {'dice': 'Dice', 'iou': 'IoU', 'auprc_approx': 'AUPRC (approx.)'}


@optional_plot
def training_charts(folder, history, classes):
    if not history:
        return
    epochs = [row['epoch'] for row in history]
    validation = [row.get('val', row.get('validation')) for row in history]
    fig = Figure(figsize=(9, 6), constrained_layout=True)
    loss, means = fig.subplots(2, sharex=True)
    loss.plot(epochs, [row['train_loss'] for row in history], '.-', color='darkorange')
    loss.set(ylabel='Training loss', title='Training and validation')
    for key, title in SCORES.items():
        values = np.array([[v[c].get(key, np.nan) for c in classes] for v in validation], dtype=float)
        if not np.isfinite(values).any():
            continue
        count = np.isfinite(values).sum(axis=1)
        mean = np.nansum(values, axis=1) / np.where(count, count, np.nan)
        if key == 'dice':
            mean = np.array([r.get('mean_val_dice', m) for r, m in zip(history, mean)])
            if np.isfinite(mean).any():
                best = epochs[np.nanargmax(mean)]
                means.axvline(best, color='gray', ls='--', label=f'Best Dice: epoch {best}')
        means.plot(epochs, mean, '.-', label=title)
        chart = Figure(figsize=(9, 4))
        ax = chart.subplots()
        for c, line in zip(classes, values.T):
            ax.plot(epochs, line, '.-', label=c)
        ax.set(title=f'Validation {title}', xlabel='Epoch', ylim=(-.02, 1.02))
        ax.legend(ncol=len(classes), loc='upper center', bbox_to_anchor=(.5, -.15))
        ax.grid(alpha=.2)
        save_chart(chart, folder, 'class_' + key)
    means.set(xlabel='Epoch', ylabel='Mean validation score', ylim=(-.02, 1.02))
    means.legend(loc='upper left', bbox_to_anchor=(1, 1))
    save_chart(fig, folder, 'loss_dice')


@optional_plot
def evaluation_charts(folder, results, positive, negative, tp, fp, fn, threshold, split='Test'):
    classes = list(results)
    x = np.arange(len(classes))
    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    for offset, (key, title) in enumerate(SCORES.items()):
        values = [results[c][key] for c in classes]
        ax.bar(x + (offset - 1)*.26, values, width=.26, label=title)
    ax.set(xticks=x, xticklabels=classes, ylim=(0, 1.05), title=f'{split} scores | threshold {threshold:g}')
    ax.legend(loc='upper left', bbox_to_anchor=(1, 1))
    save_chart(fig, folder, 'metrics')
    fig = Figure(figsize=(7, 4))
    ax = fig.subplots()
    bars = ax.bar(classes, [results[c]['auprc_approx'] for c in classes])
    ax.bar_label(bars, fmt='%.3f')
    ax.set(title=f'{split} AUPRC (approx.)', ylim=(0, 1.1))
    save_chart(fig, folder, 'auprc')

    fig = Figure(figsize=(13, 3), constrained_layout=True)
    for i, (c, ax) in enumerate(zip(classes, fig.subplots(1, len(classes), squeeze=False)[0])):
        counts = np.array([[negative[i].sum()-fp[i], fp[i]], [fn[i], tp[i]]])
        rates = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
        ax.imshow(rates, vmin=0, vmax=1, cmap='Blues')
        for (r, col), value in np.ndenumerate(counts):
            ax.text(col, r, f'{value:,}', ha='center', va='center', fontsize=8,
                    color='white' if rates[r, col] > .55 else 'black')
        ax.set(title=c, xticks=[0, 1], yticks=[0, 1], xlabel='Predicted', ylabel='True')
    fig.suptitle(f'{split} pixels | threshold {threshold:g} | row-normalized shading')
    save_chart(fig, folder, 'confusion')

    # Descending bin edges approximate the sweep; the first point predicts nothing.
    bins = positive.shape[1]
    edges = np.arange(bins, 0, -1) / bins - 1 / bins
    t = np.cumsum(positive[:, ::-1], axis=1).astype(float)
    f = np.cumsum(negative[:, ::-1], axis=1).astype(float)
    total = t[:, -1:]
    def ratio(a, b):
        return a / np.where(b > 0, b, np.nan)
    recall = ratio(t, total)
    precision = ratio(t, t+f)
    fpr = ratio(f, f[:, -1:])
    dice = ratio(2*t, total+t+f)
    iou = ratio(t, total+f)
    fig = Figure(figsize=(11, 8), constrained_layout=True)
    roc, pr, hist, calibration = fig.subplots(2, 2).flat
    curves = Figure(figsize=(11, 8), constrained_layout=True)
    axes = curves.subplots(2, 2).flatten()
    centers = (np.arange(bins)+.5)/bins
    for i, c in enumerate(classes):
        if total[i, 0] and f[i, -1]:
            roc.plot(np.r_[0, fpr[i]], np.r_[0, recall[i]], label=c, color=f'C{i}')
        if total[i, 0]:
            valid = np.isfinite(precision[i])
            pr.step(np.r_[0, recall[i, valid]], np.r_[1, precision[i, valid]], label=c, color=f'C{i}')
        counts = positive[i]+negative[i]
        hist.plot(centers, np.where(counts, counts, np.nan), label=c)
        calibration.plot(centers, ratio(positive[i], counts), label=c)
        for ax, data in zip(axes, [precision, recall, dice, iou]):
            ax.plot(edges, data[i], label=c)
    for ax, title in zip(axes, ['Precision', 'Recall', 'Dice', 'IoU']):
        ax.axvline(threshold, ls='--', color='gray')
        ax.set(xlabel='Threshold', ylabel=title, ylim=(-.02, 1.02))
    axes[0].legend()
    curves.suptitle(f'{split} threshold sweep ({bins} bins)')
    save_chart(curves, folder, 'thresholds')
    for ax in [roc, calibration]:
        ax.plot([0, 1], [0, 1], '--', color='gray')
    roc.set(xlabel='False positive rate', ylabel='True positive rate', title='ROC')
    pr.set(xlabel='Recall', ylabel='Precision', title='Precision–recall')
    hist.set(xlabel='Probability', ylabel='Pixels', yscale='log', title='Score distribution')
    hist.legend()
    calibration.set(xlabel='Probability bin center', ylabel='Positive fraction', title='Calibration')
    fig.suptitle(f'{split} diagnostics ({bins} bins)')
    save_chart(fig, folder, 'diagnostics')


@optional_plot
def prediction_chart(folder, image, probabilities, classes, threshold, truth=None):
    # Subsample only for display to avoid embedding full-resolution fundus arrays.
    step = max(1, max(image.shape[:2]) // 420)
    fig = Figure(figsize=(14, 8 if truth is not None else 6), constrained_layout=True)
    axes = fig.subplots(3 if truth is not None else 2, len(classes))
    for i, c in enumerate(classes):
        scores = probabilities[i, ::step, ::step]
        heat = axes[0, i].imshow(scores, cmap='inferno', vmin=0, vmax=1)
        axes[0, i].set_title(c)
        axes[1, i].imshow(image[::step, ::step])
        axes[1, i].imshow(scores >= threshold, cmap='autumn', alpha=(scores >= threshold)*.7, vmin=0, vmax=1)
        if truth is not None:
            axes[2, i].imshow(truth[::step, ::step, i], cmap='gray', vmin=0, vmax=1)
    for ax in axes.flat:
        ax.set(xticks=[], yticks=[])
    axes[0, 0].set_ylabel('Probability')
    axes[1, 0].set_ylabel(f'Prediction ≥ {threshold:g}')
    if truth is not None:
        axes[2, 0].set_ylabel('Ground truth')
    fig.colorbar(heat, ax=axes[0].tolist(), shrink=.7)
    save_chart(fig, folder, 'probability_maps')