from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
import matplotlib.pyplot as plt
import plotly.graph_objects as go
from plotly.subplots import make_subplots


rng = np.random.default_rng(67)
data_dir = Path(__file__).resolve().parent / "data"
data_dir.mkdir(exist_ok=True)


a = rng.normal(0, 1, 1000)
b = rng.uniform(-3, 3, 1000)
c = np.concatenate([rng.normal(-2, 0.5, 500), rng.normal(2, 0.5, 500)])
rng.shuffle(c)

samples = pd.DataFrame({"A": a, "B": b, "C": c})
samples.to_csv(data_dir / "samples.csv", index=False)

print("Число наблюдений в каждой выборке:")
print(samples.count().to_string())


dataset = load_iris(as_frame=True)
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]

iris = dataset.data.copy()
iris.columns = features
iris["species"] = dataset.target_names[dataset.target]
iris.to_csv(data_dir / "iris.csv", index=False)

print("\nПервые пять строк Iris:")
print(iris.head().to_string(index=False))
print("\nРазмер таблицы Iris:", iris.shape)
print("\nТипы данных и число пропусков:")
print(pd.DataFrame({"Тип": iris.dtypes, "Пропуски": iris.isna().sum()}))
print("\nЧисло растений каждого вида:")
print(iris["species"].value_counts().to_string())

results_dir = data_dir.parent / "results"
results_dir.mkdir(exist_ok=True)

stats = pd.concat([samples.describe().T, iris[features].describe().T])
stats["count"] = stats["count"].astype(int)
stats["R"] = stats["max"] - stats["min"]
stats["IQR"] = stats["75%"] - stats["25%"]
print("\nОсновные характеристики:")
print(stats[["count", "min", "max", "mean", "50%", "std"]].round(4).to_string())
print("\nКвартили и размахи:")
print(stats[["25%", "75%", "R", "IQR"]].round(4).to_string())
stats.to_csv(results_dir / "stats.csv")


petal_groups = iris.groupby("species")["petal_length"]
petal_stats = petal_groups.agg(["count", "mean", "median", "std"])
petal_stats["IQR"] = petal_groups.quantile(0.75) - petal_groups.quantile(0.25)
print("\nДлина лепестка по видам, см:")
print(petal_stats.round(4).to_string())
petal_stats.to_csv(results_dir / "petal_stats.csv")


a_sorted = np.sort(a)

print("\nПервые 5 элементов A:", a_sorted[:5].round(4))
print("Последние 5 элементов A:", a_sorted[-5:].round(4))
print("Выборка с наибольшим std:", stats.loc[samples.columns, "std"].idxmax())
print("Признак с наибольшим IQR:", stats.loc[features, "IQR"].idxmax())


plots_dir = data_dir.parent / "plots"
plots_dir.mkdir(exist_ok=True)

edges = np.histogram_bin_edges(samples.to_numpy(), bins=20)
centers = (edges[:-1] + edges[1:]) / 2
width = edges[1] - edges[0]
title = "Распределение значений в выборках A, B и C"

fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
interactive = make_subplots(
    rows=1,
    cols=3,
    shared_yaxes=True,
    subplot_titles=list(samples.columns)
)

for i, name in enumerate(samples.columns, start=1):
    mean = stats.loc[name, "mean"]
    median = stats.loc[name, "50%"]
    ax = axes[i - 1]
    counts, _, _ = ax.hist(
        samples[name],
        bins=edges,
        color="steelblue",
        edgecolor="white"
    )
    ax.axvline(mean, color="darkred", lw=2.5, label="Среднее")
    ax.axvline(median, color="black", ls="--", lw=1.8, label="Медиана")
    ax.set(title=name, xlabel="Значение", xlim=(edges[0], edges[-1]))
    interactive.add_trace(
        go.Bar(
            x=centers,
            y=counts,
            width=width,
            marker_color="steelblue",
            marker_line_color="white",
            marker_line_width=1,
            showlegend=False,
            hovertemplate="Центр интервала: %{x:.3f}<br>Наблюдений: %{y}<extra></extra>"
        ),
        row=1, col=i
    )
    interactive.add_vline(
        x=mean,
        line_color="darkred",
        line_width=3,
        name="Среднее",
        showlegend=(i == 1),
        row=1, col=i
    )
    interactive.add_vline(
        x=median,
        line_color="black",
        line_dash="dash",
        name="Медиана",
        showlegend=(i == 1),
        row=1, col=i
    )



axes[0].set_ylabel("Число наблюдений")
fig.suptitle(title, fontsize=15)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2)
fig.tight_layout(rect=(0, 0.1, 1, 1))
fig.savefig(plots_dir / "histograms.png", dpi=300)
plt.close(fig)


interactive.update_xaxes(title_text="Значение", range=[edges[0], edges[-1]])
interactive.update_yaxes(title_text="Число наблюдений", row=1, col=1)
interactive.update_layout(title=title, template="plotly_white")
interactive.write_html(plots_dir / "histograms.html", include_plotlyjs=True)


fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharex=True)
hist_range = (edges[0], edges[-1])
for ax, bins in zip(axes, [5, 15, 40]):
    ax.hist(
        c,
        bins=bins,
        range=hist_range,
        color="steelblue",
        edgecolor="white"
    )
    ax.set(
        title=f"{bins} интервалов",
        xlabel="Значение",
        xlim=hist_range
    )

axes[0].set_ylabel("Число наблюдений")
fig.suptitle("Гистограммы выборки C при разном числе интервалов", fontsize=15)
fig.tight_layout()
fig.savefig(plots_dir / "histograms_c.png", dpi=300)
plt.close(fig)


species_colors = {
    "setosa": "steelblue",
    "versicolor": "darkorange",
    "virginica": "seagreen"
}

species_counts = petal_stats["count"]
species_percent = species_counts / len(iris) * 100
fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(
    species_counts.index,
    species_counts,
    color=[species_colors[name] for name in species_counts.index],
    width=0.6
)

labels = [f"{count} ({percent:.2f}%)" for count, percent in zip(species_counts, species_percent)]
ax.bar_label(bars, labels=labels, padding=4)
ax.set(
    title="Распределение растений по видам",
    xlabel="Вид растения",
    ylabel="Число растений",
    ylim=(0, species_counts.max() * 1.15)
)
fig.tight_layout()
fig.savefig(plots_dir / "species_counts.png", dpi=300)
plt.close(fig)


species = petal_stats.index
fig, ax = plt.subplots(figsize=(8, 4.5))
boxplot = ax.boxplot(
    [petal_groups.get_group(name) for name in species],
    whis=1.5,
    widths=0.5,
    patch_artist=True,
    medianprops={"color": "black", "linewidth": 2}
)
for box, name in zip(boxplot["boxes"], species):
    box.set_facecolor(species_colors[name])
ax.set_xticks(range(1, len(species) + 1), labels=species)
ax.set(
    title="Распределение длины лепестка по видам ирисов",
    xlabel="Вид растения",
    ylabel="Длина лепестка, см"
)
fig.tight_layout()
fig.savefig(plots_dir / "petal_boxplot.png", dpi=300)
plt.close(fig)


title = "Связь длины и ширины лепестка у трёх видов ирисов"
xlabel = "Длина лепестка, см"
ylabel = "Ширина лепестка, см"
fig, ax = plt.subplots(figsize=(8, 4.5))
interactive = go.Figure()
for name in species:
    group = iris[iris["species"] == name]
    x = group["petal_length"]
    y = group["petal_width"]
    color = species_colors[name]
    ax.scatter(
        x, y,
        color=color,
        label=name,
        s=40,
        alpha=0.75
    )
    interactive.add_trace(
        go.Scatter(
            x=x,
            y=y,
            mode="markers",
            name=name,
            marker=dict(color=color, size=9, opacity=0.75),
            hovertemplate="Длина: %{x:.1f} см<br>Ширина: %{y:.1f} см"
        )
    )


ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
ax.legend(title="Вид растения")
ax.grid(alpha=0.25)
ax.set_axisbelow(True)
fig.tight_layout()
fig.savefig(plots_dir / "petal_scatter.png", dpi=300)
plt.close(fig)
interactive.update_layout(
    title=title,
    xaxis_title=xlabel,
    yaxis_title=ylabel,
    legend_title_text="Вид растения",
    template="plotly_white"
)
interactive.write_html(plots_dir / "petal_scatter.html", include_plotlyjs=True)


corr = iris[features].corr(method="pearson")
corr.to_csv(results_dir / "correlation.csv")
print("\nКорреляционная матрица:")
print(corr.round(4).to_string())
title = "Корреляции Пирсона между признаками Iris"
values = corr.to_numpy()


fig, ax = plt.subplots(figsize=(7, 5))
heatmap = ax.imshow(
    values,
    cmap="RdBu_r",
    vmin=-1,
    vmax=1
)
ticks = range(len(features))
ax.set_xticks(ticks, labels=features, rotation=25, ha="right")
ax.set_yticks(ticks, labels=features)
ax.set_title(title, pad=12)
for (i, j), r in np.ndenumerate(values):
    color = "white" if abs(r) > 0.6 else "black"
    ax.text(
        j, i,
        f"{r:.2f}",
        ha="center",
        va="center",
        color=color,
        fontsize=12
    )
fig.colorbar(heatmap, ax=ax, label="Коэффициент корреляции")
fig.tight_layout()
fig.savefig(plots_dir / "correlation.png", dpi=300)
plt.close(fig)


interactive = go.Figure(
    go.Heatmap(
        z=values,
        x=features,
        y=features,
        colorscale="RdBu_r",
        zmin=-1,
        zmax=1,
        texttemplate="%{z:.2f}",
        hovertemplate="%{x} и %{y}<br>r = %{z:.4f}<extra></extra>",
        colorbar=dict(title="r")
    )
)
interactive.update_yaxes(autorange="reversed")
interactive.update_layout(title=title, template="plotly_white")
interactive.write_html(plots_dir / "correlation.html", include_plotlyjs=True)


rows, cols = np.triu_indices_from(values, k=1)
max_idx = np.argmax(np.abs(values[rows, cols]))
i, j = rows[max_idx], cols[max_idx]
print("\nНаиболее связанные признаки:", features[i], features[j])
print(f"Коэффициент корреляции: {values[i, j]:.4f}")


def plot_ecdf(groups, medians, limits, title, xlabel, filename, threshold=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    left, right = limits
    for name, data in groups:
        x, counts = np.unique(data, return_counts=True)
        y = np.cumsum(counts) / len(data)
        median = medians[name]
        line, = ax.step(
            np.r_[left, x, right],
            np.r_[0, y, 1],
            where="post",
            label=f"{name} (медиана {median:.4f})",
            color=species_colors.get(name)
        )
        ax.vlines(
            median, 0, 0.5,
            color=line.get_color(),
            ls=":",
            lw=1.6
        )
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    if threshold is not None:
        ax.axvline(
            threshold,
            color="black",
            ls="--",
            lw=1,
            label=f"{threshold} см"
        )
    ax.set(
        title=title,
        xlabel=xlabel,
        ylabel="Накопленная доля наблюдений",
        xlim=limits,
        ylim=(-0.015, 1.015)
    )
    ax.set_yticks(np.linspace(0, 1, 11))
    ax.set_axisbelow(True)
    ax.grid(alpha=0.25)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=2
    )
    fig.tight_layout()
    fig.savefig(plots_dir / filename, dpi=300)
    plt.close(fig)

plot_ecdf(
    samples.items(),
    stats["50%"],
    (-4, 4),
    "Эмпирические функции распределения выборок A, B и C",
    "Значение",
    "ecdf_samples.png"
)

plot_ecdf(
    petal_groups,
    petal_stats["median"],
    (0.5, 7.2),
    "Эмпирические функции распределения длины лепестка",
    "Длина лепестка, см",
    "ecdf_iris.png",
    threshold=4
)

for name, lengths in petal_groups:
    count = (lengths <= 4).sum()
    print(f"{name}: {count} из {len(lengths)} ({count / len(lengths):.0%})")


kind = "versicolor"
lengths = petal_groups.get_group(kind).to_numpy()
n = len(lengths)
original = petal_stats.loc[kind, ["mean", "median"]]
resamples = rng.choice(lengths, size=(1000, n), replace=True)
bootstrap = pd.DataFrame({
    "mean": resamples.mean(axis=1),
    "median": np.median(resamples, axis=1)
})
bootstrap.to_csv(results_dir / "bootstrap.csv", index=False)
summary = pd.DataFrame({"Исходное значение": original, "Стандартное отклонение": bootstrap.std(ddof=1)})
print(f"\n{kind}, n = {n}")
print(summary.round(4).to_string())

fig, axes = plt.subplots(
    1, 2,
    figsize=(10, 4),
    sharex=True,
    sharey=True
)
bins = np.histogram_bin_edges(bootstrap.to_numpy(), bins=20)
for ax, key, label in zip(axes, bootstrap.columns, ["Среднее", "Медиана"]):
    ax.hist(
        bootstrap[key],
        bins=bins,
        color="steelblue",
        edgecolor="white"
    )
    ax.axvline(
        original[key],
        color="darkred",
        lw=2,
        label=f"Исходное значение {original[key]:.2f} см"
    )
    ax.set_xlabel(f"{label}, см")
    ax.legend()
axes[0].set_ylabel("Число бутстреп-выборок")
fig.suptitle(f"Распределения среднего и медианы длины лепестка {kind}")
fig.tight_layout()
fig.savefig(plots_dir / "bootstrap.png", dpi=300)
plt.close(fig)