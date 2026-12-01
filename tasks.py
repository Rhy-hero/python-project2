"""Project 2 plotting implementations; fitting stays in the driver.

Measured points use species colors; synthetic probes use species regions or a
named probability. All plotting coordinates remain in centimeters.
"""
import numpy as np
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize
from matplotlib.patches import Patch

CLASS_NAMES = np.array(['setosa', 'versicolor', 'virginica'])
COLORS = ['#2878b5', '#de8f05', '#8b4a9f']
PASTELS = ['#dbeafa', '#fff0cf', '#eddef2']
CLASS_CMAP = ListedColormap(PASTELS)
CLASS_NORM = BoundaryNorm([-.5, .5, 1.5, 2.5], 3)
PROB_NORM = Normalize(0, 1)
LEVELS = np.linspace(0, 1, 21)


def _axes_2d(ax, xx, yy):
    ax.set(xlabel='Petal length (cm)', ylabel='Petal width (cm)',
           xlim=(xx.min(), xx.max()), ylim=(yy.min(), yy.max()))


def plot_regions(ax, xx, yy, region, X, y):
    """Task 1A: background = predicted species; points = measured species."""
    surface = ax.contourf(xx, yy, region, levels=[-.5, .5, 1.5, 2.5],
                          cmap=CLASS_CMAP, norm=CLASS_NORM)
    for k in np.unique(y):
        selected = y == k
        ax.scatter(X[selected, 0], X[selected, 1], s=24, c=COLORS[k],
                   label=CLASS_NAMES[k], edgecolors='white', linewidths=.45)
    _axes_2d(ax, xx, yy)
    ax.set_title('Predicted regions and all 150 measured flowers', fontsize=11)
    ax.legend(loc='upper left', fontsize=8, framealpha=.96)
    return surface


def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Task 1B: class_names must follow predict_proba's column order."""
    axes = np.asarray(axes).ravel()
    if probabilities.shape != (*xx.shape, len(class_names)) or len(axes) != len(class_names):
        raise ValueError('One probability layer and one axis are required per class.')
    artists = []
    for k, (ax, name) in enumerate(zip(axes, class_names)):
        im = ax.contourf(xx, yy, probabilities[..., k], levels=LEVELS,
                         cmap='viridis', norm=PROB_NORM)
        _axes_2d(ax, xx, yy)
        ax.set_title(f'P({name})', fontsize=11)
        bar = ax.figure.colorbar(im, ax=ax, ticks=[0, .25, .5, .75, 1], shrink=.85)
        bar.set_label('Predicted probability', fontsize=9)
        artists.append(im)
    return artists


def feature_limits(X):
    """Shared padded, nonnegative raw-unit box for both 3D tasks."""
    pad = np.maximum(np.ptp(X, axis=0) * .08, .08)
    return np.maximum(0, X.min(axis=0) - pad), X.max(axis=0) + pad


def boundary_mesh(model, X, resolution=55):
    """Intersect w.x+b=0 with the box, solving the largest coefficient.

    This avoids division by a tiny coefficient. NaNs clip the plane to the box
    instead of allowing distant plane vertices to stretch the displayed axes.
    """
    w = np.asarray(model.coef_[0], dtype=float)
    b = float(model.intercept_[0])
    if w.shape != (3,) or len(model.classes_) != 2:
        raise ValueError('Expected a linear binary model with three features.')
    solved = int(np.argmax(np.abs(w)))
    if abs(w[solved]) < 1e-12:
        raise ValueError('Zero normal vector: there is no unique decision plane.')
    free = [i for i in range(3) if i != solved]
    low, high = feature_limits(X)
    a, c = np.meshgrid(*[np.linspace(low[i], high[i], resolution) for i in free])
    z = -(w[free[0]] * a + w[free[1]] * c + b) / w[solved]
    z = np.where((z >= low[solved]) & (z <= high[solved]), z, np.nan)
    coordinates = [None] * 3
    coordinates[free[0]], coordinates[free[1]], coordinates[solved] = a, c, z
    return tuple(coordinates)


def probability_probes(model, X):
    """1815 synthetic inputs; locate virginica explicitly in classes_."""
    low, high = feature_limits(X)
    grids = np.meshgrid(*[np.linspace(lo, hi, n)
                         for lo, hi, n in zip(low, high, (11, 15, 11))], indexing='ij')
    probes = np.column_stack([g.ravel() for g in grids])
    columns = np.flatnonzero(np.asarray(model.classes_) == 2)
    if len(columns) != 1:
        raise ValueError('The model must contain the virginica label (2).')
    return probes, model.predict_proba(probes)[:, int(columns[0])]


def _axes_3d(ax, X):
    low, high = feature_limits(X)
    ax.set(xlabel='Sepal width (cm)', ylabel='Petal length (cm)',
           zlabel='Petal width (cm)', xlim=(low[0], high[0]),
           ylim=(low[1], high[1]), zlim=(low[2], high[2]))
    ax.view_init(elev=23, azim=-56)
    ax.set_box_aspect((1, 1.25, .9))
    ax.tick_params(labelsize=8)


def _flowers_3d(ax, X, y, hollow=False):
    handles = []
    for k in np.unique(y):
        points = X[y == k]
        handles.append(ax.scatter(*points.T, s=31, depthshade=False,
                                  facecolors='none' if hollow else COLORS[k],
                                  edgecolors=COLORS[k] if hollow else 'white',
                                  linewidths=1.1 if hollow else .45,
                                  label=f'Measured {CLASS_NAMES[k]}'))
    return handles


def plot_boundary_3d(ax, model, X, y):
    """Task 2: flowers and the exact P(virginica)=0.5 plane."""
    surface = ax.plot_surface(*boundary_mesh(model, X), color='#788b9c', alpha=.27,
                              linewidth=0, shade=False)
    handles = _flowers_3d(ax, X, y)
    _axes_3d(ax, X)
    ax.set_title('Binary model geometry: P(virginica) = 0.5', fontsize=11)
    handles.append(Patch(facecolor='#788b9c', alpha=.5, label='Decision plane'))
    ax.legend(handles=handles, loc='upper left', fontsize=8)
    ax.figure.subplots_adjust(left=.01, right=.90, bottom=.08, top=.90)
    return surface


def plot_probability_3d(ax, model, X, y):
    """Task 3: probes use fixed 0..1 colors; outlined flowers are observations."""
    probes, q = probability_probes(model, X)
    im = ax.scatter(*probes.T, c=q, cmap='viridis', norm=PROB_NORM,
                    s=9, alpha=.20, depthshade=False, edgecolors='none')
    _flowers_3d(ax, X, y, hollow=True)
    _axes_3d(ax, X)
    ax.set_title('P(virginica) at 1,815 synthetic probes', fontsize=11)
    # An opaque colorbar avoids the pale colors from scatter transparency.
    from matplotlib.cm import ScalarMappable
    bar = ax.figure.colorbar(ScalarMappable(norm=PROB_NORM, cmap='viridis'),
                             ax=ax, shrink=.60, pad=.10, ticks=[0, .5, 1])
    bar.set_label('P(virginica)')
    ax.legend(loc='upper left', fontsize=8)
    ax.figure.subplots_adjust(left=.0, right=.90, bottom=.08, top=.90)
    return im


def draw_frame(ax, state, grid, shape, X, y):
    """Task 4: replay one supplied (W,b), without retraining.

    grid['raw'] is (N,2) in cm; grid['standardized'] uses the training scaler.
    Keeping both representations avoids labeling standardized coordinates cm.
    """
    W, b = state
    raw = np.asarray(grid['raw'])
    labels = (np.asarray(grid['standardized']) @ W + b).argmax(axis=1).reshape(shape)
    xx, yy = raw[:, 0].reshape(shape), raw[:, 1].reshape(shape)
    ax.clear()
    plot_regions(ax, xx, yy, labels, X, y)
    return labels
