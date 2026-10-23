import json
import matplotlib.pyplot as plt


def plot_evaluation_results(json_path, save_prefix=None):
    """
    Charge un fichier evaluation_results.json et retourne 4 figures
    matplotlib distinctes :

      1. Retrieval  : recall@1..recall@50, map, mrr
      2. Retrieval std : recall@1_std..recall@50_std, map_std, mrr_std
      3. Temporal   : toutes les métriques temporal
      4. Performance: toutes les métriques performance

    Parameters
    ----------
    json_path : str
        Chemin vers le fichier JSON contenant les résultats.
    save_prefix : str, optional
        Si fourni, chaque figure est sauvegardée sous
        "{save_prefix}_retrieval.png", "{save_prefix}_retrieval_std.png",
        "{save_prefix}_temporal.png", "{save_prefix}_performance.png".

    Returns
    -------
    list[matplotlib.figure.Figure]
        [fig_retrieval, fig_retrieval_std, fig_temporal, fig_performance]
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    retrieval = data["retrieval"]
    temporal = data["temporal"]
    performance = data["performance"]

    def bar_figure(title, labels, values, color, ylabel="Score", ylim=None):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(labels, values, color=color)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if ylim:
            ax.set_ylim(*ylim)
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        return fig

    # --- 1. Retrieval : recall@1..50, map, mrr ---
    retrieval_labels = ["recall@1", "recall@5", "recall@10", "recall@20", "recall@50", "map", "mrr"]
    retrieval_values = [retrieval[k] for k in retrieval_labels]
    fig_retrieval = bar_figure(
        "Retrieval — recall@k, map, mrr",
        retrieval_labels, retrieval_values, "steelblue", ylim=(0, 1),
    )

    # --- 2. Retrieval std : recall@1_std..50_std, map_std, mrr_std ---
    retrieval_std_labels = [f"{k}_std" for k in retrieval_labels]
    retrieval_std_values = [retrieval[k] for k in retrieval_std_labels]
    fig_retrieval_std = bar_figure(
        "Retrieval — écarts-types (std)",
        retrieval_std_labels, retrieval_std_values, "lightsteelblue", ylim=(0, 1),
    )

    # --- 3. Temporal : toutes les métriques ---
    temporal_labels = list(temporal.keys())
    temporal_values = [temporal[k] for k in temporal_labels]
    fig_temporal = bar_figure(
        "Temporal — toutes les métriques",
        temporal_labels, temporal_values, "darkorange",
        ylabel="Valeur", ylim=None,
    )

    # --- 4. Performance : toutes les métriques ---
    performance_labels = list(performance.keys())
    performance_values = [performance[k] for k in performance_labels]
    fig_performance = bar_figure(
        "Performance — toutes les métriques",
        performance_labels, performance_values, "seagreen",
        ylabel="Valeur (ms / qps)", ylim=None,
    )

    figures = [fig_retrieval, fig_retrieval_std, fig_temporal, fig_performance]
    names = ["retrieval", "retrieval_std", "temporal", "performance"]

    if save_prefix:
        for fig, name in zip(figures, names):
            path = f"{save_prefix}_{name}.png"
            fig.savefig(path, dpi=150)
            print(f"Figure sauvegardée dans {path}")

    return figures


if __name__ == "__main__":
    figs = plot_evaluation_results("evaluation_results.json", save_prefix="evaluation")
    plt.show()