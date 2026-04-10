import os
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

# =========================================================
# CONFIGURAÇÃO
# =========================================================
CSV_4BIT = "maq2-llm_quantization_experiment_results_4bit.csv"
CSV_8BIT = "maq2-llm_quantization_experiment_results_8bit.csv"
OUTPUT_DIR = "figures"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Paleta Okabe-Ito (amigável para daltonismo)
COLOR_4BIT = "#0072B2"   # azul
COLOR_8BIT = "#E69F00"   # laranja
COLOR_RAM = "#009E73"    # verde
COLOR_TOTAL = "#CC79A7"  # roxo

COLOR_BOX_4BIT = "#56B4E9"
COLOR_BOX_8BIT = "#F0B73E"

QUANT_ORDER = ["4-bit", "8-bit"]
COLOR_MAP = {
    "4-bit": COLOR_4BIT,
    "8-bit": COLOR_8BIT,
}
BOX_COLOR_MAP = {
    "4-bit": COLOR_BOX_4BIT,
    "8-bit": COLOR_BOX_8BIT,
}

# =========================================================
# LEITURA DOS DADOS
# =========================================================
df4 = pd.read_csv(CSV_4BIT, encoding="utf-8-sig")
df8 = pd.read_csv(CSV_8BIT, encoding="utf-8-sig")
df = pd.concat([df4, df8], ignore_index=True)

# =========================================================
# LIMPEZA
# =========================================================
df = df[df["model_name"] != "SYSTEM"].copy()

def to_bool(x):
    if pd.isna(x):
        return False
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() == "true"

df["success"] = df["success"].apply(to_bool)
df = df[df["success"]].copy()

numeric_cols = [
    "num_ctx",
    "latency_s",
    "throughput_tokens_s",
    "model_ram_mb",
    "model_vram_mb",
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["num_ctx"]).copy()
df["num_ctx"] = df["num_ctx"].astype(int)
df["quantization"] = df["quantization"].astype(str).str.strip()

ctx_order = sorted(df["num_ctx"].dropna().unique().tolist())

# =========================================================
# AGREGAÇÃO
# =========================================================
agg = (
    df.groupby(["quantization", "num_ctx"], as_index=False)
      .agg(
          latency_mean=("latency_s", "mean"),
          throughput_mean=("throughput_tokens_s", "mean"),
          ram_mean=("model_ram_mb", "mean"),
          vram_mean=("model_vram_mb", "mean"),
      )
)

agg["total_memory_mean"] = agg["ram_mean"] + agg["vram_mean"]

# =========================================================
# FUNÇÕES AUXILIARES
# =========================================================
def style_axis(ax):
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)

def add_external_legend(ax, handles, ncol=2, y=-0.24, fontsize=9):
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol,
        frameon=False,
        fontsize=fontsize,
        borderaxespad=0.0
    )

def add_panel_letter(ax, letter):
    ax.text(
        -0.12, 1.05, f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=12,
        fontweight="bold"
    )

def get_quant_legend_handles():
    return [
        Line2D([0], [0], color=COLOR_4BIT, lw=2, marker="o", label="4-bit"),
        Line2D([0], [0], color=COLOR_8BIT, lw=2, marker="o", label="8-bit"),
    ]

def get_memory_legend_handles(vram_color):
    return [
        Patch(facecolor=COLOR_RAM, edgecolor="none", alpha=0.25, label="RAM area"),
        Patch(facecolor=vram_color, edgecolor="none", alpha=0.25, label="VRAM area"),
        Line2D([0], [0], color=COLOR_RAM, lw=2, marker="s", label="RAM"),
        Line2D([0], [0], color=vram_color, lw=2, marker="o", label="VRAM"),
        Line2D([0], [0], color=COLOR_TOTAL, lw=2.2, linestyle="--", marker="D", label="Total memory"),
    ]

def get_boxplot_legend_handles():
    return [
        Patch(facecolor=BOX_COLOR_MAP["4-bit"], edgecolor="black", alpha=0.85, label="4-bit"),
        Patch(facecolor=BOX_COLOR_MAP["8-bit"], edgecolor="black", alpha=0.85, label="8-bit"),
    ]

# =========================================================
# PLOTS BÁSICOS
# =========================================================
def plot_line_metric(ax, agg_df, y_col, ylabel, title):
    for quant in QUANT_ORDER:
        sub = agg_df[agg_df["quantization"] == quant].sort_values("num_ctx")
        if len(sub) == 0:
            continue

        ax.plot(
            sub["num_ctx"],
            sub[y_col],
            marker="o",
            linewidth=2,
            markersize=6,
            color=COLOR_MAP[quant],
        )

    ax.set_title(title)
    ax.set_xlabel("Context window size (num_ctx)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(ctx_order)
    style_axis(ax)

# =========================================================
# MEMÓRIA POR QUANTIZAÇÃO
# =========================================================
def plot_memory_single_quant(ax, agg_df, quantization, subtitle):
    sub = agg_df[agg_df["quantization"] == quantization].sort_values("num_ctx").copy()
    if len(sub) == 0:
        return

    x = sub["num_ctx"].tolist()
    ram = sub["ram_mean"].tolist()
    vram = sub["vram_mean"].tolist()
    total = sub["total_memory_mean"].tolist()

    # Áreas
    ax.fill_between(x, 0, ram, color=COLOR_RAM, alpha=0.25)
    ax.fill_between(x, ram, total, color=COLOR_MAP[quantization], alpha=0.25)

    # Linhas
    ax.plot(
        x, ram,
        color=COLOR_RAM,
        linewidth=2,
        marker="s",
        markersize=5
    )
    ax.plot(
        x, vram,
        color=COLOR_MAP[quantization],
        linewidth=2,
        marker="o",
        markersize=6
    )
    ax.plot(
        x, total,
        color=COLOR_TOTAL,
        linewidth=2.2,
        linestyle="--",
        marker="D",
        markersize=5
    )

    ax.set_title(subtitle)
    ax.set_xlabel("Context window size (num_ctx)")
    ax.set_ylabel("Memory usage (MB)")
    ax.set_xticks(ctx_order)
    style_axis(ax)

# =========================================================
# BOXPLOT
# =========================================================
def build_latency_boxplot_groups(df):
    data = []
    positions = []
    colors = []

    base_positions = list(range(1, len(ctx_order) + 1))
    offset = 0.18
    width = 0.28

    for i, ctx in enumerate(ctx_order):
        base = base_positions[i]

        sub4 = df[
            (df["num_ctx"] == ctx) &
            (df["quantization"] == "4-bit")
        ]["latency_s"].dropna()

        sub8 = df[
            (df["num_ctx"] == ctx) &
            (df["quantization"] == "8-bit")
        ]["latency_s"].dropna()

        if len(sub4) > 0:
            data.append(sub4.values)
            positions.append(base - offset)
            colors.append(BOX_COLOR_MAP["4-bit"])

        if len(sub8) > 0:
            data.append(sub8.values)
            positions.append(base + offset)
            colors.append(BOX_COLOR_MAP["8-bit"])

    return data, positions, colors, base_positions, width

def plot_latency_boxplot(ax, df, title):
    data, positions, colors, base_positions, width = build_latency_boxplot_groups(df)

    bp = ax.boxplot(
        data,
        positions=positions,
        widths=width,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=1.5),
        whiskerprops=dict(color="black", linewidth=1),
        capprops=dict(color="black", linewidth=1),
        boxprops=dict(linewidth=1),
        flierprops=dict(
            marker="o",
            markersize=4,
            markerfacecolor="gray",
            markeredgecolor="gray",
            alpha=0.6
        ),
    )

    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor("black")

    ax.set_title(title)
    ax.set_xlabel("Context window size (num_ctx)")
    ax.set_ylabel("Latency (s)")
    ax.set_xticks(base_positions)
    ax.set_xticklabels([str(ctx) for ctx in ctx_order])
    style_axis(ax)

# =========================================================
# FIGURAS SEPARADAS
# =========================================================
def save_separate_figures():
    # Latência
    fig, ax = plt.subplots(figsize=(7, 4.8))
    plot_line_metric(
        ax,
        agg,
        "latency_mean",
        "Average latency (s)",
        "Average latency vs context size"
    )
    add_external_legend(ax, get_quant_legend_handles(), ncol=2, y=-0.24)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_latency_vs_ctx.pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

    # Throughput
    fig, ax = plt.subplots(figsize=(7, 4.8))
    plot_line_metric(
        ax,
        agg,
        "throughput_mean",
        "Average throughput (tokens/s)",
        "Average throughput vs context size"
    )
    add_external_legend(ax, get_quant_legend_handles(), ncol=2, y=-0.24)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_throughput_vs_ctx.pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

    # Memória 4-bit
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    plot_memory_single_quant(ax, agg, "4-bit", "Memory usage (4-bit)")
    add_external_legend(
        ax,
        get_memory_legend_handles(COLOR_4BIT),
        ncol=3,
        y=-0.28,
        fontsize=8.5
    )
    fig.subplots_adjust(bottom=0.34)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_memory_vs_ctx_4bit.pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

    # Memória 8-bit
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    plot_memory_single_quant(ax, agg, "8-bit", "Memory usage (8-bit)")
    add_external_legend(
        ax,
        get_memory_legend_handles(COLOR_8BIT),
        ncol=3,
        y=-0.28,
        fontsize=8.5
    )
    fig.subplots_adjust(bottom=0.34)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_memory_vs_ctx_8bit.pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

    # Boxplot
    fig, ax = plt.subplots(figsize=(8, 4.9))
    plot_latency_boxplot(ax, df, "Latency distribution by context size and quantization")
    add_external_legend(ax, get_boxplot_legend_handles(), ncol=2, y=-0.24)
    fig.subplots_adjust(bottom=0.28)
    fig.savefig(os.path.join(OUTPUT_DIR, "fig_latency_boxplot.pdf"), format="pdf", bbox_inches="tight")
    plt.close(fig)

# =========================================================
# PAINEL PRINCIPAL
# =========================================================
def save_main_panel():
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.22)

    # (a) Latência
    ax_a = fig.add_subplot(gs[0, 0])
    plot_line_metric(
        ax_a,
        agg,
        "latency_mean",
        "Average latency (s)",
        "Average latency vs context size"
    )
    add_panel_letter(ax_a, "a")
    add_external_legend(ax_a, get_quant_legend_handles(), ncol=2, y=-0.23)

    # (b) Throughput
    ax_b = fig.add_subplot(gs[0, 1])
    plot_line_metric(
        ax_b,
        agg,
        "throughput_mean",
        "Average throughput (tokens/s)",
        "Average throughput vs context size"
    )
    add_panel_letter(ax_b, "b")
    add_external_legend(ax_b, get_quant_legend_handles(), ncol=2, y=-0.23)

    # (c) Memória com dois subgráficos internos
    subgs_c = gs[1, 0].subgridspec(1, 2, wspace=0.32)

    ax_c1 = fig.add_subplot(subgs_c[0, 0])
    plot_memory_single_quant(ax_c1, agg, "4-bit", "Memory usage (4-bit)")
    add_panel_letter(ax_c1, "c")
    add_external_legend(
        ax_c1,
        get_memory_legend_handles(COLOR_4BIT),
        ncol=2,
        y=-0.33,
        fontsize=8
    )

    ax_c2 = fig.add_subplot(subgs_c[0, 1], sharey=ax_c1)
    plot_memory_single_quant(ax_c2, agg, "8-bit", "Memory usage (8-bit)")
    add_external_legend(
        ax_c2,
        get_memory_legend_handles(COLOR_8BIT),
        ncol=2,
        y=-0.33,
        fontsize=8
    )

    # (d) Boxplot
    ax_d = fig.add_subplot(gs[1, 1])
    plot_latency_boxplot(ax_d, df, "Latency distribution by context size and quantization")
    add_panel_letter(ax_d, "d")
    add_external_legend(ax_d, get_boxplot_legend_handles(), ncol=2, y=-0.23)

    fig.subplots_adjust(left=0.08, bottom=0.13, top=0.95)
    fig.savefig(
        os.path.join(OUTPUT_DIR, "fig_panel_main_results.pdf"),
        format="pdf",
        bbox_inches="tight"
    )
    plt.close(fig)

# =========================================================
# EXECUÇÃO
# =========================================================
save_separate_figures()
save_main_panel()

print(f"Figuras salvas em: {OUTPUT_DIR}")
print("Arquivos gerados:")
for name in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", name)