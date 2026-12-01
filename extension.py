"""Evaluate the fixed split and replay the supplied states; no replay training."""
from pathlib import Path
import argparse
import csv
import json
import platform
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from tasks import plot_regions, plot_probabilities, draw_frame, boundary_mesh

ROOT = Path(__file__).resolve().parent


def setup():
    """Exactly the supplied main.py split, models, scaler and probe limits."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, val = train_test_split(np.arange(len(y)), test_size=.3,
                                 stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])
    xx, yy = np.meshgrid(np.linspace(.6, 7.3, 160), np.linspace(-.1, 2.8, 120))
    raw = np.c_[xx.ravel(), yy.ravel()]
    grid = {'raw': raw, 'standardized': scaler.transform(raw)}
    models = {
        'logistic': LogisticRegression(max_iter=500),
        'forest': RandomForestClassifier(n_estimators=100, random_state=42),
    }
    for model in models.values():
        model.fit(scaler.transform(X[train]), y[train])
    return iris, X, y, train, val, scaler, xx, yy, grid, models


def load_replay(X, y, train, val, scaler):
    """Verify all 301 recorded accuracies from the actual saved parameters."""
    with np.load(ROOT / 'data/learning_states.npz', allow_pickle=False) as state:
        weights, biases = state['weights'], state['biases']
    history = np.genfromtxt(ROOT / 'data/learning_history.csv', delimiter=',', names=True)
    if weights.shape != (301, 2, 3) or biases.shape != (301, 3):
        raise ValueError('Unexpected saved-state dimensions.')
    predictions = (np.einsum('nd,edc->enc', scaler.transform(X), weights)
                   + biases[:, None, :]).argmax(axis=-1)
    train_accuracy = (predictions[:, train] == y[train]).mean(axis=1)
    val_accuracy = (predictions[:, val] == y[val]).mean(axis=1)
    np.testing.assert_array_equal(history['epoch'], np.arange(301))
    np.testing.assert_allclose(train_accuracy, history['train_accuracy'], atol=1e-12, rtol=0)
    np.testing.assert_allclose(val_accuracy, history['val_accuracy'], atol=1e-12, rtol=0)
    return weights, biases, train_accuracy, val_accuracy


def evaluate(out, iris, X, y, train, val, scaler, models):
    """Export exact predictions, misclassifications and confusion matrices."""
    import PIL
    metrics = {'split': {'train': train.tolist(), 'validation': val.tolist(),
                         'random_state': 42, 'scaler_mean': scaler.mean_.tolist(),
                         'scaler_scale': scaler.scale_.tolist()},
               'environment': {'python': platform.python_version(), 'numpy': np.__version__,
                               'matplotlib': matplotlib.__version__, 'scikit-learn': sklearn.__version__,
                               'Pillow': PIL.__version__}, 'models': {}}
    with (out / 'validation_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['model', 'iris_row_0based', 'petal_length_cm', 'petal_width_cm',
                         'true_species', 'predicted_species', 'p_setosa', 'p_versicolor', 'p_virginica'])
        for name, model in models.items():
            probabilities = model.predict_proba(scaler.transform(X[val]))
            pred = model.classes_[probabilities.argmax(axis=1)]
            wrong = val[pred != y[val]]
            metrics['models'][name] = {
                'class_order': model.classes_.tolist(), 'correct': int((pred == y[val]).sum()),
                'total': len(val), 'accuracy': float((pred == y[val]).mean()),
                'train_accuracy': float(model.score(scaler.transform(X[train]), y[train])),
                'confusion_matrix': confusion_matrix(y[val], pred, labels=[0, 1, 2]).tolist(),
                'error_indices_0based': wrong.tolist(),
                'errors': [{'row': int(i), 'features_cm': X[i].tolist(), 'true': str(iris.target_names[y[i]]),
                            'predicted': str(iris.target_names[pred[j]]), 'probabilities': probabilities[j].tolist()}
                           for j, i in enumerate(val) if pred[j] != y[i]],
            }
            for j, i in enumerate(val):
                writer.writerow([name, int(i), *X[i], iris.target_names[y[i]],
                                 iris.target_names[pred[j]], *probabilities[j]])
    mask = y > 0
    X3, y3 = iris.data[mask][:, [1, 2, 3]], y[mask]
    model3 = LogisticRegression(max_iter=1000).fit(X3, y3)
    xyz = np.column_stack([g.ravel() for g in boundary_mesh(model3, X3)])
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    q = model3.predict_proba(xyz)[:, np.flatnonzero(model3.classes_ == 2)[0]]
    w, b = model3.coef_[0], model3.intercept_[0]
    z = -(w[0]*3 + w[1]*5 + b)/w[2]
    metrics['binary_geometry'] = {
        'samples_fitted': 100, 'class_order': model3.classes_.tolist(),
        'feature_order': ['sepal_width_cm', 'petal_length_cm', 'petal_width_cm'],
        'coefficients': w.tolist(), 'intercept': float(b),
        'max_plane_probability_error': float(np.max(np.abs(q-.5))),
        'example_tie_point_cm': [3, 5, float(z)],
        'held_out_evaluation': False,
    }
    return metrics


def comparison_figure(out, iris, X, y, val, scaler, xx, yy, grid, models):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
    for ax, (name, model) in zip(axes, models.items()):
        p = model.predict_proba(grid['standardized'])
        region = model.classes_[p.argmax(1)].reshape(xx.shape)
        plot_regions(ax, xx, yy, region, X, y)
        pred = model.predict(scaler.transform(X[val]))
        wrong = val[pred != y[val]]
        ax.scatter(*X[val].T, facecolors='none', edgecolors='#25334a', s=42,
                   linewidths=.65, label='Validation (ring)')
        ax.scatter(*X[wrong].T, marker='x', c='#c02432', s=70, linewidths=1.6,
                   label='Validation error')
        ax.set_title(f'{name.title()}: {(pred == y[val]).sum()}/45 validation correct', fontsize=11)
        ax.legend(fontsize=7, loc='upper left')
    fig.savefig(out/'classifier_comparison.png', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout='constrained')
    for row, (name, model) in zip(axes, models.items()):
        p = model.predict_proba(grid['standardized']).reshape(*xx.shape, -1)
        plot_probabilities(row, xx, yy, p, iris.target_names[model.classes_])
        for ax, k in zip(row, model.classes_):
            ax.set_title(f'{name.title()} | P({iris.target_names[k]})', fontsize=10)
            ax.tick_params(labelsize=8)
    fig.savefig(out/'probability_comparison.png', dpi=180)
    plt.close(fig)


def replay(out, X, y, grid, shape, weights, biases, train_acc, val_acc, skip_gif=False):
    epochs = [0, 15, 300]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout='constrained')
    for ax, epoch in zip(axes, epochs):
        draw_frame(ax, (weights[epoch], biases[epoch]), grid, shape, X, y)
        ax.set_title(f'Epoch {epoch} | validation {val_acc[epoch]:.1%}', fontsize=11)
        ax.legend(fontsize=7)
    fig.savefig(out/'learning_snapshots.png', dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 3.4), layout='constrained')
    ax.plot(train_acc, label='Training (105 rows)', color='#2878b5', lw=2)
    ax.plot(val_acc, label='Validation (45 rows)', color='#de8f05', lw=2)
    for epoch in epochs:
        ax.scatter(epoch, val_acc[epoch], color='#de8f05', edgecolors='white', zorder=3)
    ax.set(xlabel='Saved epoch', ylabel='Accuracy', ylim=(0, 1.04), xlim=(0, 300),
           title='Replay of supplied states: no new training')
    ax.legend(loc='lower right'); ax.grid(alpha=.2)
    fig.savefig(out/'learning_accuracy.png', dpi=180)
    plt.close(fig)
    if not skip_gif:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained',
                                 gridspec_kw={'width_ratios': [1.3, 1]})
        axes[1].plot(train_acc, label='Training', color='#2878b5')
        axes[1].plot(val_acc, label='Validation', color='#de8f05')
        axes[1].set(xlabel='Saved epoch', ylabel='Accuracy', xlim=(0, 300), ylim=(0, 1.04))
        axes[1].legend(loc='lower right'); axes[1].grid(alpha=.2)
        cursor = axes[1].axvline(0, color='#c02432', lw=1)
        dot, = axes[1].plot([], [], 'o', color='#c02432')
        def update(epoch):
            draw_frame(axes[0], (weights[epoch], biases[epoch]), grid, shape, X, y)
            axes[0].set_title(f'Epoch {epoch} | validation {val_acc[epoch]:.1%}', fontsize=11)
            cursor.set_xdata([epoch, epoch]); dot.set_data([epoch], [val_acc[epoch]])
            axes[1].set_title(f'Train {train_acc[epoch]:.1%} | Val {val_acc[epoch]:.1%}', fontsize=11)
        # All 301 states are checked; 61 frames every five epochs keep the GIF small.
        animation = FuncAnimation(fig, update, frames=range(0, 301, 5), interval=120,
                                  repeat=True, cache_frame_data=False)
        animation.save(out/'learning_replay.gif', writer=PillowWriter(fps=8), dpi=100)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('outputs'))
    parser.add_argument('--skip-gif', action='store_true', help='Quick static preview only; omit for submission.')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    iris, X, y, train, val, scaler, xx, yy, grid, models = setup()
    weights, biases, train_acc, val_acc = load_replay(X, y, train, val, scaler)
    metrics = evaluate(args.out, iris, X, y, train, val, scaler, models)
    metrics['replay'] = {'verified_states': 301, 'gif_frames': 0 if args.skip_gif else 61,
                         'epochs': {str(e): {'train_accuracy': float(train_acc[e]),
                                            'validation_accuracy': float(val_acc[e])} for e in [0, 15, 300]},
                         'new_training_performed': False}
    comparison_figure(args.out, iris, X, y, val, scaler, xx, yy, grid, models)
    replay(args.out, X, y, grid, xx.shape, weights, biases, train_acc, val_acc, args.skip_gif)
    (args.out/'metrics.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    for name, result in metrics['models'].items():
        print(f'{name}: {result["correct"]}/{result["total"]}, confusion={result["confusion_matrix"]}')
    print('Verified all 301 saved states against the supplied accuracy history.')
    print('Saved extension, comparison figures and metrics to', args.out)


if __name__ == '__main__':
    main()
