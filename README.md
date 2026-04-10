# llm-inference-performance-analysis
Performance evaluation of LLM quantization (4-bit vs 8-bit) under different context window sizes in local environments.

This repository contains the code and experimental results for evaluating the impact of quantization (4-bit vs 8-bit) on the inference performance of Large Language Models (LLMs) in local environments.

The experiments analyze latency, throughput, and memory usage (RAM and VRAM) under different context window sizes.

---

## 📌 Overview

This project evaluates the performance of the **LLaMA 3.1 (8B-Instruct)** model using the **Ollama** framework, considering:

- Quantization levels: **4-bit and 8-bit**
- Context window sizes: **1024, 2048, 3072, 4096**
- Metrics:
  - Latency (seconds)
  - Throughput (tokens/second)
  - RAM usage (MB)
  - VRAM usage (MB)

The experiments were executed on two different machines:

- Desktop
- Notebook

---

## 🧪 Experimental Pipeline

The experiment is executed in multiple stages:

---

### 1. Run experiments (data collection)

Script:

    python ads-experimento-ollama.py

This script:
- Sends prompts to the model via Ollama
- Measures latency, throughput, RAM and VRAM
- Saves results into CSV files

---

### ⚠️ IMPORTANT

You MUST run this script **4 times**:

| Machine   | Quantization | Output CSV |
|----------|-------------|-----------|
| Desktop  | 4-bit       | llm_quantization_experiment_results_4bit.csv |
| Desktop  | 8-bit       | llm_quantization_experiment_results_8bit.csv |
| Notebook | 4-bit       | maq2-llm_quantization_experiment_results_4bit.csv |
| Notebook | 8-bit       | maq2-llm_quantization_experiment_results_8bit.csv |

---

## ⚙️ Configuration (VERY IMPORTANT)

Inside `ads-experimento-ollama.py`, you must update:

### Quantization

    SELECTED_EXPERIMENT = {
        "model_name": "llama3.1:8b-instruct-q4_K_M",  # or q8_0
        "quantization": "4-bit"
    }

---

### GPU index (for VRAM monitoring)

    GPU_INDEX = 0

Make sure this matches your GPU.

- If incorrect → VRAM monitoring will fail or return wrong values
- Check using `nvidia-smi`

---

## 📊 2. Generate results per machine

Script:

    python resultado-experimento.py

This script:
- Reads CSVs from a single machine (4-bit + 8-bit)
- Generates plots:
  - Latency
  - Throughput
  - Memory usage
  - Latency distribution

---

## 🔄 3. Compare machines

Script:

    python compara-maquinas-resultado-experimento.py

This script:
- Uses all 4 CSV files
- Generates comparison plots between:
  - Desktop vs Notebook
  - 4-bit vs 8-bit

---

## 📋 4. Generate tables (LaTeX)

Script:

    python table-results.py

This script:
- Reads all CSVs
- Filters only successful runs
- Computes averages
- Generates LaTeX tables for the paper

---

## ⚙️ Requirements

- Python 3.10+
- Conda (recommended)
- Ollama
- NVIDIA GPU (optional)

---

## 🚀 Environment Setup

    conda create -n llm_exp python=3.10 -y
    conda activate llm_exp
    pip install pandas psutil matplotlib requests pynvml

---

## 🧠 Install Ollama

Download:
https://ollama.com/download

Start:

    ollama serve

---

## 📦 Download model

    ollama pull llama3.1:8b-instruct-q4_K_M
    ollama pull llama3.1:8b-instruct-q8_0

---

## ▶️ Running the full experiment

1. Run experiment 4 times (different configs)
2. Generate machine-specific plots
3. Generate comparison plots
4. Generate LaTeX tables

---

## ⚠️ Important Notes

- VRAM monitoring depends on NVML (`pynvml`)
- If GPU is not available:
  - VRAM values may be empty or zero
- Incorrect GPU index will produce invalid measurements
- Some configurations (especially 8-bit on low VRAM) may fail

---

## 📈 Reproducibility

All experiments use:

- Temperature = 0
- Max tokens = 1000
- Same prompts
- Same number of repetitions

---

## 📜 License

MIT License
