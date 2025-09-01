import os
import subprocess
import threading
import time
from datetime import datetime
import pandas as pd
import torch

def query_single_gpu_stats(gpu_index):
    """
    Query power, temperature, and utilization for a single physical GPU index.
    Return dict with timestamp + fields, or None if fail.
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    query_fields = [
        "power.draw",
        "temperature.gpu",
        "utilization.gpu"
    ]
    cmd = [
        "nvidia-smi",
        f"--id={gpu_index}",
        f"--query-gpu={','.join(query_fields)}",
        "--format=csv,noheader,nounits"
    ]
    try:
        output = subprocess.check_output(cmd, encoding='utf-8').strip()
        if not output:
            return None
        parts = output.split(', ')
        return {
            "timestamp": timestamp,
            "index": gpu_index,
            "power_draw_watts": float(parts[0]),
            "temp_gpu_c": float(parts[1]),
            "util_gpu_percent": float(parts[2])
        }
    except subprocess.CalledProcessError as e:
        print(f"Failed to run nvidia-smi for GPU {gpu_index}: {e}")
        return None

def monitor_single_gpu(interval_sec, duration_sec, gpu_index, stats_list, stop_event):
    start_time = time.time()
    while not stop_event.is_set() and (time.time() - start_time < duration_sec):
        stat = query_single_gpu_stats(gpu_index)
        if stat:
            stats_list.append(stat)
        time.sleep(interval_sec)

def run_gpu_load(duration_sec, device):
    print(f"Running GPU workload on device {device} for {duration_sec}s...")
    size = 2048
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)
    start_time = time.time()
    while time.time() - start_time < duration_sec:
        c = torch.matmul(a, b)
        torch.cuda.synchronize()
    print("GPU workload complete.")

def main():
    # Determine physical GPU index from CUDA_VISIBLE_DEVICES env var
    cuda_visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if cuda_visible is None:
        print("CUDA_VISIBLE_DEVICES is not set. Defaulting to GPU 0")
        physical_gpu_index = 0
    else:
        # Assume CUDA_VISIBLE_DEVICES is comma-separated physical indices
        # Monitor only the first listed device (as your workload runs on device 0 in this env)
        physical_gpu_index = int(cuda_visible.split(",")[0])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("No CUDA device available - exiting.")
        return

    monitor_interval = 2
    
    load_duration = 120
    cooldown_duration = 240

    stats = []
    stop_event = threading.Event()
    total_monitor_time = load_duration + cooldown_duration

    monitor_thread = threading.Thread(
        target=monitor_single_gpu,
        args=(monitor_interval, total_monitor_time, physical_gpu_index, stats, stop_event)
    )
    monitor_thread.start()

    run_gpu_load(load_duration, device)

    print(f"Workload finished, monitoring cooldown for {cooldown_duration}s...")
    monitor_thread.join()

    df = pd.DataFrame(stats)
    filename = f"gpu{physical_gpu_index}_stats.csv"
    df.to_csv(filename, index=False)
    print(f"Stats saved to {filename}")

if __name__ == "__main__":
    main()