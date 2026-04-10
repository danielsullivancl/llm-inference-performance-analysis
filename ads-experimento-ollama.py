import csv
import os
import time
import socket
import threading
from datetime import datetime

import requests
import psutil

try:
    from pynvml import (
        nvmlInit,
        nvmlShutdown,
        nvmlDeviceGetHandleByIndex,
        nvmlDeviceGetMemoryInfo,
        nvmlDeviceGetCount,
        NVMLError,
    )
    NVML_AVAILABLE = True
except Exception:
    NVML_AVAILABLE = False


OLLAMA_URL = "http://127.0.0.1:11434/api/generate"

# No teu caso, o teste mostrou que a GPU NVIDIA no NVML é índice 0.
# Se quiser mudar no futuro, altera aqui.
GPU_INDEX = 0

INITIAL_RAM_MB = None
INITIAL_VRAM_MB = None

NUM_CTX_VALUES = [1024, 2048, 3072, 4096]
TEMPERATURE = 0
NUM_REPETITIONS = 10
PAUSE_BETWEEN_RUNS_S = 2
WARMUP_PROMPT = "Diga apenas: ok"
MAX_OUTPUT_TOKENS = 1000

#SELECTED_EXPERIMENT = {
#    "model_name": "llama3.1:8b-instruct-q4_K_M",
#    "quantization": "4-bit"
#}

SELECTED_EXPERIMENT = {
    "model_name": "llama3.1:8b-instruct-q8_0",
    "quantization": "8-bit"
}

MACHINE_NAME = socket.gethostname()
OUTPUT_CSV = (
    f"llm_quantization_experiment_results_"
    f"{SELECTED_EXPERIMENT['quantization'].replace('-', '').lower()}.csv"
)

PROMPTS = [
    {
        "prompt_id": "p1",
        "prompt_category": "concept_explanation",
        "prompt_text": "Explique o que é memória virtual em 3 frases."
    },
    {
        "prompt_id": "p2",
        "prompt_category": "concept_explanation",
        "prompt_text": "Explique a diferença entre processo e thread em até 100 palavras."
    },
    {
        "prompt_id": "p3",
        "prompt_category": "machine_learning",
        "prompt_text": "O que é overfitting em machine learning?"
    },
    {
        "prompt_id": "p4",
        "prompt_category": "llm",
        "prompt_text": "Explique o que é quantização de LLMs e por que ela reduz uso de memória."
    },
    {
        "prompt_id": "p5",
        "prompt_category": "hardware",
        "prompt_text": "Compare CPU e GPU para inferência de modelos de linguagem em até 120 palavras."
    },
    {
        "prompt_id": "p6",
        "prompt_category": "summary",
        "prompt_text": "Resuma em 4 tópicos: computação em nuvem permite provisionamento sob demanda de recursos computacionais com elasticidade e cobrança sob uso."
    },
    {
        "prompt_id": "p7",
        "prompt_category": "long_input",
        "prompt_text": (
            "Leia o texto a seguir e explique seu conteúdo em até 5 frases: "
            "A computação distribuída permite que múltiplos sistemas computacionais "
            "trabalhem em conjunto para resolver problemas complexos. Esse paradigma "
            "é amplamente utilizado em sistemas de larga escala, como serviços de nuvem, "
            "processamento de big data e aplicações científicas. No entanto, desafios "
            "como sincronização, tolerância a falhas e balanceamento de carga tornam o "
            "projeto desses sistemas mais complexo. Além disso, a comunicação entre os nós "
            "pode se tornar um gargalo, impactando o desempenho geral do sistema. Por isso, "
            "técnicas de otimização e monitoramento são essenciais para garantir eficiência "
            "e escalabilidade."
        )
    },
    {
        "prompt_id": "p8",
        "prompt_category": "long_output",
        "prompt_text": (
            "Explique detalhadamente como funciona o treinamento de modelos de linguagem "
            "de grande porte (LLMs), incluindo coleta de dados, pré-processamento, "
            "treinamento, ajuste fino e inferência. Sua resposta deve ter pelo menos 200 palavras."
        )
    },
]

# Campo fixo para o CSV ficar consistente em todas as linhas
FIELDNAMES = [
    "timestamp",
    "machine_name",
    "model_name",
    "quantization",
    "num_ctx",
    "prompt_id",
    "prompt_category",
    "repetition",
    "temperature",
    "success",
    "oom",
    "error",
    "latency_s",
    "generation_time_ns",
    "total_time_ns",
    "prompt_token_count",
    "output_token_count",
    "throughput_tokens_s",
    "initial_ram_mb",
    "initial_vram_mb",
    "baseline_ram_mb",
    "peak_ram_mb",
    "ram_usage_mb",
    "model_ram_mb",
    "gpu_monitoring_available",
    "baseline_vram_mb",
    "peak_vram_mb",
    "vram_delta_mb",
    "vram_peak_absolute_mb",
    "model_vram_mb",
    "response_preview",
]

monitoring = False
peak_ram_mb = 0.0
peak_vram_mb = 0.0
gpu_monitoring_available = False


def get_ollama_processes():
    processes = []
    for process in psutil.process_iter(["pid", "name"]):
        try:
            process_name = (process.info["name"] or "").lower()
            if "ollama" in process_name:
                processes.append(process)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return processes


def get_current_ram_mb():
    total_ram_mb = 0.0
    for process in get_ollama_processes():
        try:
            total_ram_mb += process.memory_info().rss / (1024 * 1024)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return total_ram_mb


def get_current_vram_mb():
    if not NVML_AVAILABLE:
        return None

    try:
        nvmlInit()

        device_count = nvmlDeviceGetCount()
        if device_count == 0:
            nvmlShutdown()
            return None

        if GPU_INDEX < 0 or GPU_INDEX >= device_count:
            nvmlShutdown()
            return None

        gpu_handle = nvmlDeviceGetHandleByIndex(GPU_INDEX)
        memory_info = nvmlDeviceGetMemoryInfo(gpu_handle)
        used_vram_mb = memory_info.used / (1024 * 1024)

        nvmlShutdown()
        return used_vram_mb
    except Exception:
        try:
            nvmlShutdown()
        except Exception:
            pass
        return None


def monitor_ram():
    global peak_ram_mb, monitoring

    while monitoring:
        current_ram_mb = get_current_ram_mb()
        if current_ram_mb > peak_ram_mb:
            peak_ram_mb = current_ram_mb
        time.sleep(0.1)


def monitor_vram():
    global peak_vram_mb, monitoring, gpu_monitoring_available

    gpu_monitoring_available = False

    if not NVML_AVAILABLE:
        return

    try:
        nvmlInit()

        device_count = nvmlDeviceGetCount()
        if device_count == 0:
            return

        if GPU_INDEX < 0 or GPU_INDEX >= device_count:
            return

        gpu_handle = nvmlDeviceGetHandleByIndex(GPU_INDEX)
        gpu_monitoring_available = True
    except Exception:
        return

    try:
        while monitoring:
            try:
                memory_info = nvmlDeviceGetMemoryInfo(gpu_handle)
                used_vram_mb = memory_info.used / (1024 * 1024)
                if used_vram_mb > peak_vram_mb:
                    peak_vram_mb = used_vram_mb
            except NVMLError:
                pass
            time.sleep(0.1)
    finally:
        try:
            nvmlShutdown()
        except Exception:
            pass


def build_empty_result():
    return {field: "" for field in FIELDNAMES}


def save_result(result, output_csv):
    row = build_empty_result()
    row.update(result)

    file_exists = os.path.exists(output_csv)

    with open(output_csv, "a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def call_ollama(model_name, prompt_text, num_ctx):
    payload = {
        "model": model_name,
        "prompt": prompt_text,
        "stream": False,
        "options": {
            "num_ctx": num_ctx,
            "temperature": TEMPERATURE,
            "num_predict": MAX_OUTPUT_TOKENS
        },
    }

    response = requests.post(OLLAMA_URL, json=payload, timeout=600)
    response.raise_for_status()
    return response.json()


def warmup_model(model_name, quantization, num_ctx):
    try:
        _ = call_ollama(model_name, WARMUP_PROMPT, num_ctx)
        print(f"WARMUP OK -> model={model_name} | quant={quantization} | num_ctx={num_ctx}")
        return True, ""
    except Exception as exception:
        error = str(exception)
        print(f"WARMUP FAIL -> model={model_name} | quant={quantization} | num_ctx={num_ctx} | error={error}")
        return False, error


def run_single_experiment(model_name, quantization, prompt_data, repetition, num_ctx):
    global monitoring, peak_ram_mb, peak_vram_mb, gpu_monitoring_available

    prompt_id = prompt_data["prompt_id"]
    prompt_category = prompt_data["prompt_category"]
    prompt_text = prompt_data["prompt_text"]

    baseline_ram_mb = get_current_ram_mb()
    baseline_vram_mb = get_current_vram_mb()

    if INITIAL_RAM_MB is not None:
        model_ram_mb = max(0.0, baseline_ram_mb - INITIAL_RAM_MB)
    else:
        model_ram_mb = ""

    if INITIAL_VRAM_MB is not None and baseline_vram_mb is not None:
        model_vram_mb = max(0.0, baseline_vram_mb - INITIAL_VRAM_MB)
    else:
        model_vram_mb = ""

    peak_ram_mb = baseline_ram_mb
    peak_vram_mb = baseline_vram_mb if baseline_vram_mb is not None else 0.0
    monitoring = True
    gpu_monitoring_available = False

    ram_thread = threading.Thread(target=monitor_ram, daemon=True)
    vram_thread = threading.Thread(target=monitor_vram, daemon=True)

    ram_thread.start()
    vram_thread.start()

    start_time = time.perf_counter()

    success = True
    error = ""
    response_text = ""

    prompt_token_count = None
    output_token_count = None
    generation_time_ns = None
    total_time_ns = None

    try:
        data = call_ollama(model_name, prompt_text, num_ctx)

        response_text = data.get("response", "")
        prompt_token_count = data.get("prompt_eval_count")
        output_token_count = data.get("eval_count")
        generation_time_ns = data.get("eval_duration")
        total_time_ns = data.get("total_duration")

    except Exception as exception:
        success = False
        error = str(exception)

    latency_s = time.perf_counter() - start_time

    monitoring = False
    ram_thread.join(timeout=1)
    vram_thread.join(timeout=1)

    ram_usage_mb = max(0.0, peak_ram_mb - baseline_ram_mb)

    if baseline_vram_mb is None:
        baseline_vram_mb_result = ""
        peak_vram_mb_result = ""
        vram_delta_mb = ""
        vram_peak_absolute_mb = ""
    else:
        baseline_vram_mb_result = round(baseline_vram_mb, 2)
        peak_vram_mb_result = round(peak_vram_mb, 2)
        vram_delta_mb = max(0.0, peak_vram_mb - baseline_vram_mb)
        vram_peak_absolute_mb = peak_vram_mb

    throughput_tokens_s = None
    if (
        output_token_count is not None
        and generation_time_ns is not None
        and generation_time_ns > 0
    ):
        throughput_tokens_s = output_token_count / (generation_time_ns / 1e9)

    result = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "machine_name": MACHINE_NAME,
        "model_name": model_name,
        "quantization": quantization,
        "num_ctx": num_ctx,
        "prompt_id": prompt_id,
        "prompt_category": prompt_category,
        "repetition": repetition,
        "temperature": TEMPERATURE,
        "success": success,
        "oom": "out of memory" in error.lower() if error else False,
        "error": error,
        "latency_s": round(latency_s, 4),
        "generation_time_ns": generation_time_ns,
        "total_time_ns": total_time_ns,
        "prompt_token_count": prompt_token_count,
        "output_token_count": output_token_count,
        "throughput_tokens_s": round(throughput_tokens_s, 4) if throughput_tokens_s is not None else "",
        "initial_ram_mb": round(INITIAL_RAM_MB, 2) if INITIAL_RAM_MB is not None else "",
        "initial_vram_mb": round(INITIAL_VRAM_MB, 2) if INITIAL_VRAM_MB is not None else "",
        "baseline_ram_mb": round(baseline_ram_mb, 2),
        "peak_ram_mb": round(peak_ram_mb, 2),
        "ram_usage_mb": round(ram_usage_mb, 2),
        "model_ram_mb": round(model_ram_mb, 2) if model_ram_mb != "" else "",
        "gpu_monitoring_available": gpu_monitoring_available,
        "baseline_vram_mb": baseline_vram_mb_result,
        "peak_vram_mb": peak_vram_mb_result,
        "vram_delta_mb": round(vram_delta_mb, 2) if vram_delta_mb != "" else "",
        "vram_peak_absolute_mb": round(vram_peak_absolute_mb, 2) if vram_peak_absolute_mb != "" else "",
        "model_vram_mb": round(model_vram_mb, 2) if model_vram_mb != "" else "",
        "response_preview": response_text[:200].replace("\n", " "),
    }

    save_result(result, OUTPUT_CSV)

    print("\n==================================================")
    print(f"machine_name: {result['machine_name']}")
    print(f"model_name: {result['model_name']}")
    print(f"quantization: {result['quantization']}")
    print(f"num_ctx: {result['num_ctx']}")
    print(f"prompt_id: {result['prompt_id']}")
    print(f"prompt_category: {result['prompt_category']}")
    print(f"repetition: {result['repetition']}")
    print(f"success: {result['success']}")
    print(f"latency_s: {result['latency_s']}")
    print(f"throughput_tokens_s: {result['throughput_tokens_s']}")
    print(f"initial_ram_mb: {result['initial_ram_mb']}")
    print(f"baseline_ram_mb: {result['baseline_ram_mb']}")
    print(f"peak_ram_mb: {result['peak_ram_mb']}")
    print(f"ram_usage_mb: {result['ram_usage_mb']}")
    print(f"model_ram_mb: {result['model_ram_mb']}")
    print(f"gpu_monitoring_available: {result['gpu_monitoring_available']}")
    print(f"initial_vram_mb: {result['initial_vram_mb']}")
    print(f"baseline_vram_mb: {result['baseline_vram_mb']}")
    print(f"peak_vram_mb: {result['peak_vram_mb']}")
    print(f"vram_delta_mb: {result['vram_delta_mb']}")
    print(f"vram_peak_absolute_mb: {result['vram_peak_absolute_mb']}")
    print(f"model_vram_mb: {result['model_vram_mb']}")
    if result["error"]:
        print(f"error: {result['error']}")
    print("==================================================")

    return result


def main():
    global INITIAL_RAM_MB, INITIAL_VRAM_MB

    print("==============================================")
    print("Iniciando experimento...")
    print(f"machine_name = {MACHINE_NAME}")
    print(f"output_csv = {OUTPUT_CSV}")
    print(f"selected_model = {SELECTED_EXPERIMENT['model_name']}")
    print(f"selected_quantization = {SELECTED_EXPERIMENT['quantization']}")
    print(f"num_ctx_values = {NUM_CTX_VALUES}")
    print(f"temperature = {TEMPERATURE}")
    print(f"repetitions = {NUM_REPETITIONS}")
    print(f"pause_between_runs_s = {PAUSE_BETWEEN_RUNS_S}")
    print(f"nvml_available = {NVML_AVAILABLE}")
    print(f"gpu_index = {GPU_INDEX}")

    INITIAL_RAM_MB = get_current_ram_mb()
    INITIAL_VRAM_MB = get_current_vram_mb()

    print("\n========== ESTADO INICIAL DO SISTEMA ==========")
    print(f"initial_ram_mb: {round(INITIAL_RAM_MB, 2)}")
    if INITIAL_VRAM_MB is not None:
        print(f"initial_vram_mb: {round(INITIAL_VRAM_MB, 2)}")
    else:
        print("initial_vram_mb: N/A")
    print("==============================================\n")

    save_result({
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "machine_name": MACHINE_NAME,
        "model_name": "SYSTEM",
        "quantization": "",
        "num_ctx": "",
        "prompt_id": "initial_state",
        "prompt_category": "",
        "repetition": "",
        "temperature": "",
        "success": True,
        "oom": "",
        "error": "",
        "latency_s": "",
        "generation_time_ns": "",
        "total_time_ns": "",
        "prompt_token_count": "",
        "output_token_count": "",
        "throughput_tokens_s": "",
        "initial_ram_mb": round(INITIAL_RAM_MB, 2),
        "initial_vram_mb": round(INITIAL_VRAM_MB, 2) if INITIAL_VRAM_MB is not None else "",
        "baseline_ram_mb": round(INITIAL_RAM_MB, 2),
        "peak_ram_mb": "",
        "ram_usage_mb": "",
        "model_ram_mb": 0.0,
        "gpu_monitoring_available": NVML_AVAILABLE,
        "baseline_vram_mb": round(INITIAL_VRAM_MB, 2) if INITIAL_VRAM_MB is not None else "",
        "peak_vram_mb": "",
        "vram_delta_mb": "",
        "vram_peak_absolute_mb": "",
        "model_vram_mb": 0.0 if INITIAL_VRAM_MB is not None else "",
        "response_preview": "initial_system_state",
    }, OUTPUT_CSV)

    valid_num_ctx_values = []

    print("\nIniciando warm-up por combinação...")
    for num_ctx in NUM_CTX_VALUES:
        ok, warmup_error = warmup_model(
            model_name=SELECTED_EXPERIMENT["model_name"],
            quantization=SELECTED_EXPERIMENT["quantization"],
            num_ctx=num_ctx,
        )

        if ok:
            valid_num_ctx_values.append(num_ctx)
        else:
            save_result({
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "machine_name": MACHINE_NAME,
                "model_name": SELECTED_EXPERIMENT["model_name"],
                "quantization": SELECTED_EXPERIMENT["quantization"],
                "num_ctx": num_ctx,
                "prompt_id": "",
                "prompt_category": "",
                "repetition": "",
                "temperature": TEMPERATURE,
                "success": False,
                "oom": "out of memory" in warmup_error.lower() if warmup_error else False,
                "error": f"warmup_failed: {warmup_error}",
                "initial_ram_mb": round(INITIAL_RAM_MB, 2) if INITIAL_RAM_MB is not None else "",
                "initial_vram_mb": round(INITIAL_VRAM_MB, 2) if INITIAL_VRAM_MB is not None else "",
            }, OUTPUT_CSV)

        time.sleep(PAUSE_BETWEEN_RUNS_S)

    print("\nIniciando coleta oficial...")
    for num_ctx in valid_num_ctx_values:
        print(f"\n========== INICIANDO BLOCO num_ctx={num_ctx} ==========")

        for prompt_data in PROMPTS:
            for repetition in range(1, NUM_REPETITIONS + 1):
                print(
                    f"DEBUG -> ctx={num_ctx} | "
                    f"prompt={prompt_data['prompt_id']} | "
                    f"rep={repetition} | "
                    f"model={SELECTED_EXPERIMENT['model_name']} | "
                    f"quant={SELECTED_EXPERIMENT['quantization']}"
                )

                run_single_experiment(
                    model_name=SELECTED_EXPERIMENT["model_name"],
                    quantization=SELECTED_EXPERIMENT["quantization"],
                    prompt_data=prompt_data,
                    repetition=repetition,
                    num_ctx=num_ctx,
                )

                time.sleep(PAUSE_BETWEEN_RUNS_S)

    print("\nExperimento concluído.")
    print(f"Arquivo salvo em: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()