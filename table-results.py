import pandas as pd

# =========================================================
# Configurações
# =========================================================
FILE_M1_4 = "llm_quantization_experiment_results_4bit.csv"
FILE_M1_8 = "llm_quantization_experiment_results_8bit.csv"
FILE_M2_4 = "maq2-llm_quantization_experiment_results_4bit.csv"
FILE_M2_8 = "maq2-llm_quantization_experiment_results_8bit.csv"

OUTPUT_AGGREGATED_TEX = "results_table_aggregated.tex"
OUTPUT_DETAILED_TEX = "appendix_table_detailed.tex"

MACHINE_1_NAME = "Desktop"
MACHINE_2_NAME = "Notebook"

CTX_ORDER = [1024, 2048, 3072, 4096]
QUANT_ORDER = ["4-bit", "8-bit"]
MACHINE_ORDER = [MACHINE_1_NAME, MACHINE_2_NAME]

# =========================================================
# Leitura dos CSVs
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
# Limpeza
# =========================================================
df = df[df["prompt_id"] != "initial_state"].copy()

df["success"] = df["success"].astype(str).str.lower().map({
    "true": True,
    "false": False
})
df = df[df["success"] == True].copy()

numeric_cols = [
    "num_ctx",
    "repetition",
    "latency_s",
    "throughput_tokens_s",
    "peak_ram_mb",
    "peak_vram_mb"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["num_ctx", "latency_s", "throughput_tokens_s"]).copy()
df["num_ctx"] = df["num_ctx"].astype(int)
df = df[df["num_ctx"].isin(CTX_ORDER)].copy()

df["total_peak_memory_mb"] = (
    df["peak_ram_mb"].fillna(0) + df["peak_vram_mb"].fillna(0)
)

df["machine"] = pd.Categorical(df["machine"], categories=MACHINE_ORDER, ordered=True)
df["quantization"] = pd.Categorical(df["quantization"], categories=QUANT_ORDER, ordered=True)

# =========================================================
# Agregação
# =========================================================
agg = (
    df.groupby(["machine", "quantization", "num_ctx"], as_index=False)
      .agg(
          latency_s=("latency_s", "mean"),
          throughput_tokens_s=("throughput_tokens_s", "mean"),
          peak_ram_mb=("peak_ram_mb", "mean"),
          peak_vram_mb=("peak_vram_mb", "mean"),
          total_peak_memory_mb=("total_peak_memory_mb", "mean"),
          n=("success", "count")
      )
)

agg["machine"] = pd.Categorical(agg["machine"], categories=MACHINE_ORDER, ordered=True)
agg["quantization"] = pd.Categorical(agg["quantization"], categories=QUANT_ORDER, ordered=True)
agg = agg.sort_values(["machine", "quantization", "num_ctx"]).reset_index(drop=True)

# =========================================================
# Dados detalhados
# =========================================================
detailed_cols = [
    "machine",
    "quantization",
    "num_ctx",
    "prompt_id",
    "repetition",
    "latency_s",
    "throughput_tokens_s",
    "peak_ram_mb",
    "peak_vram_mb",
    "total_peak_memory_mb",
]

detailed = df[detailed_cols].copy()
detailed = detailed.sort_values(
    ["machine", "quantization", "num_ctx", "prompt_id", "repetition"]
).reset_index(drop=True)

# =========================================================
# Formatação
# =========================================================
def fmt(value):
    if pd.isna(value):
        return "--"
    return f"{value:.2f}"

# =========================================================
# Construção do LaTeX - Tabela agregada
# =========================================================
agg_lines = []

agg_lines.append(r"\section{Resultados Agregados}")
agg_lines.append(r"\label{sec:aggregated_results}")
agg_lines.append("")
agg_lines.append(
    r"A Tabela~\ref{tab:aggregated_results} apresenta os resultados agregados "
    r"utilizados na construção das figuras do artigo. Para cada combinação de "
    r"ambiente de execução, nível de quantização e tamanho da janela de contexto, "
    r"são reportadas as médias de latência, throughput, pico de uso de RAM, pico "
    r"de uso de VRAM e memória total de pico."
)
agg_lines.append("")
agg_lines.append(r"\begin{table*}[htbp]")
agg_lines.append(r"\centering")
agg_lines.append(r"\caption{Resultados agregados por máquina, quantização e tamanho da janela de contexto}")
agg_lines.append(r"\label{tab:aggregated_results}")
agg_lines.append(r"\resizebox{\textwidth}{!}{%")
agg_lines.append(r"\begin{tabular}{llrrrrrrr}")
agg_lines.append(r"\hline")
agg_lines.append(
    r"\textbf{Máquina} & \textbf{Quant.} & \textbf{num\_ctx} & "
    r"\textbf{Latência (s)} & \textbf{Throughput (tokens/s)} & "
    r"\textbf{Pico RAM (MB)} & \textbf{Pico VRAM (MB)} & "
    r"\textbf{Memória total (MB)} & \textbf{n} \\"
)
agg_lines.append(r"\hline")

for _, row in agg.iterrows():
    agg_lines.append(
        f"{row['machine']} & "
        f"{row['quantization']} & "
        f"{int(row['num_ctx'])} & "
        f"{fmt(row['latency_s'])} & "
        f"{fmt(row['throughput_tokens_s'])} & "
        f"{fmt(row['peak_ram_mb'])} & "
        f"{fmt(row['peak_vram_mb'])} & "
        f"{fmt(row['total_peak_memory_mb'])} & "
        f"{int(row['n'])} \\\\"
    )

agg_lines.append(r"\hline")
agg_lines.append(r"\end{tabular}%")
agg_lines.append(r"}")
agg_lines.append(r"\end{table*}")
agg_lines.append("")
agg_lines.append(
    r"Os valores apresentados correspondem às médias calculadas a partir das execuções "
    r"bem-sucedidas de cada configuração experimental. O campo \textit{n} indica o número "
    r"de execuções válidas consideradas em cada caso."
)

aggregated_latex = "\n".join(agg_lines)

# =========================================================
# Construção do LaTeX - Tabela detalhada
# =========================================================
detailed_lines = []

detailed_lines.append(r"\appendix")
detailed_lines.append("")
detailed_lines.append(r"\section{Dados Detalhados dos Experimentos}")
detailed_lines.append(r"\label{sec:detailed_results}")
detailed_lines.append("")
detailed_lines.append(
    r"As Tabelas~\ref{tab:detailed_results_part1} e~\ref{tab:detailed_results_part2} "
    r"apresentam os dados detalhados utilizados no cálculo das médias reportadas na "
    r"seção de Resultados. Foram mantidas apenas as colunas diretamente relacionadas "
    r"às métricas analisadas no artigo."
)
detailed_lines.append("")

# Quebra a tabela detalhada em 2 partes para não ficar gigantesca demais
mid = len(detailed) // 2
detailed_parts = [
    ("tab:detailed_results_part1", "Dados detalhados dos experimentos (parte 1)", detailed.iloc[:mid]),
    ("tab:detailed_results_part2", "Dados detalhados dos experimentos (parte 2)", detailed.iloc[mid:]),
]

for label, caption, part_df in detailed_parts:
    detailed_lines.append(r"\begin{longtable}{llrcrrrrr}")
    detailed_lines.append(rf"\caption{{{caption}}}\label{{{label}}}\\")
    detailed_lines.append(r"\hline")
    detailed_lines.append(
        r"\textbf{Máquina} & \textbf{Quant.} & \textbf{num\_ctx} & "
        r"\textbf{Prompt} & \textbf{Rep.} & \textbf{Latência (s)} & "
        r"\textbf{Throughput} & \textbf{Pico RAM} & \textbf{Pico VRAM} & \textbf{Mem. total} \\"
    )
    detailed_lines.append(r"\hline")
    detailed_lines.append(r"\endfirsthead")

    detailed_lines.append(r"\hline")
    detailed_lines.append(
        r"\textbf{Máquina} & \textbf{Quant.} & \textbf{num\_ctx} & "
        r"\textbf{Prompt} & \textbf{Rep.} & \textbf{Latência (s)} & "
        r"\textbf{Throughput} & \textbf{Pico RAM} & \textbf{Pico VRAM} & \textbf{Mem. total} \\"
    )
    detailed_lines.append(r"\hline")
    detailed_lines.append(r"\endhead")

    detailed_lines.append(r"\hline")
    detailed_lines.append(r"\endfoot")

    for _, row in part_df.iterrows():
        repetition = int(row["repetition"]) if pd.notna(row["repetition"]) else "--"
        detailed_lines.append(
            f"{row['machine']} & "
            f"{row['quantization']} & "
            f"{int(row['num_ctx'])} & "
            f"{row['prompt_id']} & "
            f"{repetition} & "
            f"{fmt(row['latency_s'])} & "
            f"{fmt(row['throughput_tokens_s'])} & "
            f"{fmt(row['peak_ram_mb'])} & "
            f"{fmt(row['peak_vram_mb'])} & "
            f"{fmt(row['total_peak_memory_mb'])} \\\\"
        )

    detailed_lines.append(r"\end{longtable}")
    detailed_lines.append("")

detailed_latex = "\n".join(detailed_lines)

# =========================================================
# Salvar arquivos
# =========================================================
with open(OUTPUT_AGGREGATED_TEX, "w", encoding="utf-8") as f:
    f.write(aggregated_latex)

with open(OUTPUT_DETAILED_TEX, "w", encoding="utf-8") as f:
    f.write(detailed_latex)

print(f"Arquivo gerado com sucesso: {OUTPUT_AGGREGATED_TEX}")
print(f"Arquivo gerado com sucesso: {OUTPUT_DETAILED_TEX}")

print("\nPrévia da tabela agregada:\n")
print(aggregated_latex[:2000])

print("\nPrévia da tabela detalhada:\n")
print(detailed_latex[:2000])