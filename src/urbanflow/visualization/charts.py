"""Reusable Matplotlib figures (object API, safe for Streamlit)."""
from matplotlib.figure import Figure


def _figure(title, xlabel, ylabel):
    fig = Figure(figsize=(9, 4), layout="constrained")
    ax = fig.subplots()
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def line(data, title, xlabel, ylabel):
    """Line chart of a Series or of each DataFrame column against the index."""
    fig, ax = _figure(title, xlabel, ylabel)
    frame = data.to_frame() if data.ndim == 1 else data
    for name in frame.columns:
        ax.plot(frame.index, frame[name], label=str(name), linewidth=1.3)
    if data.ndim > 1:
        ax.legend(frameon=False)
    if frame.index.dtype.kind == "M":
        fig.autofmt_xdate()
    return fig


def bar(labels, values, title, xlabel, ylabel, horizontal=False):
    fig, ax = _figure(title, xlabel, ylabel)
    labels = [str(x) for x in labels]
    if horizontal:
        fig.set_size_inches(9, max(4, 0.3 * len(labels)))
        ax.barh(labels[::-1], list(values)[::-1])
    else:
        ax.bar(labels, values)
        if len(labels) > 8:
            ax.tick_params(axis="x", labelrotation=45)
    return fig


def histogram(values, title, xlabel, bins=40):
    fig, ax = _figure(title, xlabel, "Number of readings")
    ax.hist(values, bins=bins)
    return fig


def heatmap(matrix, title, xlabel, ylabel, colorbar_label):
    fig, ax = _figure(title, xlabel, ylabel)
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="viridis")
    ax.set_xticks(range(matrix.shape[1]), [str(c) for c in matrix.columns])
    ax.set_yticks(range(matrix.shape[0]), [str(i) for i in matrix.index])
    fig.colorbar(image, ax=ax, label=colorbar_label)
    return fig
