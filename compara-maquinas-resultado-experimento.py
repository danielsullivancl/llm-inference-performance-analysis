import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# =========================================================
# 1) Configurações
# =========================================================
OUTPUT_DIR = "figures_comparison"
os.makedirs(OUTPUT_DIR, exist_ok=True)

FILE_M1_4 = "llm_quantization_experiment_results_4bit.csv"
FILE_M1_8 = "llm_quantization_experiment_results_8bit.csv"
FILE_M2_4 = "maq2-llm_quantization_experiment_results_4bit.csv"
FILE_M2_8 = "maq2-llm_quantization_experiment_results_8bit.csv"

MACHINE_1_NAME = "Desktop"
MACHINE_2_NAME = "Notebook"

CTX_ORDER = [1024, 2048, 3072, 4096]
SERIES_ORDER = [
    (MACHINE_1_NAME, "4-bit"),
    (MACHINE_1_NAME, "8-bit"),
    (MACHINE_2_NAME, "4-bit"),
    (MACHINE_2_NAME, "8-bit"),
]

# Paleta mais elegante e legível:
# máquina = família de cor
# quantização = claro/escuro
SERIES_COLORS = {
    (MACHINE_1_NAME, "4-bit"): "#4C78A8",   # azul claro
    (MACHINE_1_NAME, "8-bit"): "#1F3B73",   # azul escuro
    (MACHINE_2_NAME, "4-bit"): "#59A14F",   # verde claro
    (MACHINE_2_NAME, "8-bit"): "#2E6B2E",   # verde escuro
}

plt.rcParams.update({
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "figure.titlesize": 15,
})

# =========================================================
# 2) Carregar CSVs
# =========================================================
m1_4 = pd.read_csv(FILE_M1_4)
m1_8 = pd.read_csv(FILE_M1_8)
m2_4 = pd.read_csv(FILE_M2_4)
m2_8 = pd.read_csv(FILE_M2_8)

m1_4["machine"] = MACHINE_1_NAME
m1_8["machine"] = MACHINE_1_NAME
m2_4["machine"] = MACHINE_2_NAME
m2_8["machine"] = MACHINE_2_NAME

m1_4["quantization"] = "4-bit"
m1_8["quantization"] = "8-bit"
m2_4["quantization"] = "4-bit"
m2_8["quantization"] = "8-bit"

df = pd.concat([m1_4, m1_8, m2_4, m2_8], ignore_index=True)

# =========================================================
# 3) Limpeza
# =========================================================
df = df[df["prompt_id"] != "initial_state"].copy()

df["success"] = df["success"].astype(str).str.lower().map({
    "true": True,
    "false": False
})
df = df[df["success"] == True].copy()

numeric_cols = [
    "num_ctx",
    "latency_s",
    "throughput_tokens_s",
    "peak_ram_mb",
    "peak_vram_mb",
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["num_ctx", "latency_s", "throughput_tokens_s"]).copy()
df["num_ctx"] = df["num_ctx"].astype(int)
df = df[df["num_ctx"].isin(CTX_ORDER)].copy()

# Memória total absoluta
df["total_peak_memory_mb"] = (
    df["peak_ram_mb"].fillna(0) + df["peak_vram_mb"].fillna(0)
)

# =========================================================
# 4) Agregação
# =========================================================
agg = (
    df.groupby(["machine", "quantization", "num_ctx"], as_index=False)
      .agg({
          "latency_s": "mean",
          "throughput_tokens_s": "mean",
          "peak_ram_mb": "mean",
          "peak_vram_mb": "mean",
          "total_peak_memory_mb": "mean",
      })
)

# =========================================================
# 5) Função auxiliar
# =========================================================
def get_metric_values(data, machine, quantization, metric):
    subset = data[
        (data["machine"] == machine) &
        (data["quantization"] == quantization)
    ][["num_ctx", metric]].copy()

    subset = subset.set_index("num_ctx").reindex(CTX_ORDER)
    return subset[metric].values

# =========================================================
# 6) Barras agrupadas simples
# =========================================================
def plot_grouped_bars(ax, data, metric, ylabel, title, panel_letter):
    x = np.arange(len(CTX_ORDER))
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (machine, quant), offset in zip(SERIES_ORDER, offsets):
        values = get_metric_values(data, machine, quant, metric)
        color = SERIES_COLORS[(machine, quant)]
        label = f"{machine} - {quant}"

        ax.bar(
            x + offset,
            values,
            width=width,
            label=label,
            color=color,
            edgecolor="white",
            linewidth=0.9,
        )

    ax.set_title(title)
    ax.set_xlabel("Context window size (num_ctx)")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(CTX_ORDER)
    ax.grid(True, axis="y", alpha=0.28)

    ax.text(
        -0.12, 1.06, panel_letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        va="top"
    )

# =========================================================
# 7) Barras agrupadas empilhadas para memória total
#    VRAM = sólido
#    RAM = hatch
# =========================================================
def plot_grouped_stacked_memory(ax, data, title, panel_letter):
    x = np.arange(len(CTX_ORDER))
    width = 0.18
    offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]

    for (machine, quant), offset in zip(SERIES_ORDER, offsets):
        vram_values = get_metric_values(data, machine, quant, "peak_vram_mb")
        ram_values = get_metric_values(data, machine, quant, "peak_ram_mb")
        color = SERIES_COLORS[(machine, quant)]

        # VRAM na base
        ax.bar(
            x + offset,
            vram_values,
            width=width,
            color=color,
            edgecolor="white",
            linewidth=0.9,
        )

        # RAM empilhada com hatch
        ax.bar(
            x + offset,
            ram_values,
            width=width,
            bottom=vram_values,
            color=color,
            edgecolor="white",
            linewidth=0.9,
            hatch="///",
        )

    ax.set_title(title)
    ax.set_xlabel("Context window size (num_ctx)")
    ax.set_ylabel("Average total peak memory usage (MB)")
    ax.set_xticks(x)
    ax.set_xticklabels(CTX_ORDER)
    ax.grid(True, axis="y", alpha=0.28)

    ax.text(
        -0.12, 1.06, panel_letter,
        transform=ax.transAxes,
        fontsize=15,
        fontweight="bold",
        va="top"
    )

# =========================================================
# 8) Figura principal com 3 subgráficos
# =========================================================
fig = plt.figure(figsize=(18, 11))
gs = fig.add_gridspec(
    2, 2,
    height_ratios=[1, 1.05],
    hspace=0.42,
    wspace=0.22
)

ax1 = fig.add_subplot(gs[0, 0])   # (a)
ax2 = fig.add_subplot(gs[0, 1])   # (b)
ax3 = fig.add_subplot(gs[1, :])   # (c) largura total

plot_grouped_bars(
    ax1,
    agg,
    metric="latency_s",
    ylabel="Average latency (s)",
    title="Average latency by machine, quantization and context size",
    panel_letter="(a)"
)

plot_grouped_bars(
    ax2,
    agg,
    metric="throughput_tokens_s",
    ylabel="Average throughput (tokens/s)",
    title="Average throughput by machine, quantization and context size",
    panel_letter="(b)"
)

plot_grouped_stacked_memory(
    ax3,
    agg,
    title="Average total peak memory usage by machine, quantization and context size",
    panel_letter="(c)"
)

# =========================================================
# 9) Legendas
# =========================================================
# Série = máquina + quantização
series_handles = [
    Patch(
        facecolor=SERIES_COLORS[(machine, quant)],
        edgecolor="white",
        linewidth=0.9,
        label=f"{machine} - {quant}"
    )
    for (machine, quant) in SERIES_ORDER
]

# Composição da barra de memória
memory_handles = [
    Patch(facecolor="#808080", edgecolor="white", linewidth=0.9, label="VRAM"),
    Patch(facecolor="#808080", edgecolor="white", linewidth=0.9, hatch="///", label="RAM"),
]

fig.legend(
    handles=series_handles,
    loc="lower center",
    bbox_to_anchor=(0.42, 0.02),
    ncol=4,
    frameon=False
)

fig.legend(
    handles=memory_handles,
    loc="lower center",
    bbox_to_anchor=(0.88, 0.02),
    ncol=2,
    frameon=False
)

plt.tight_layout(rect=[0, 0.08, 1, 1])

# =========================================================
# 10) Salvar em PDF e SVG
# =========================================================
out_pdf = os.path.join(OUTPUT_DIR, "machines_comparison_3panels.pdf")
out_svg = os.path.join(OUTPUT_DIR, "machines_comparison_3panels.svg")

plt.savefig(out_pdf, format="pdf", bbox_inches="tight")
plt.savefig(out_svg, format="svg", bbox_inches="tight")
plt.show()

print(f"Figura salva em: {out_pdf}")
print(f"Figura salva em: {out_svg}")