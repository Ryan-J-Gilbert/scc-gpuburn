import os
import subprocess
import threading
import time
from datetime import datetime
import pandas as pd
import torch

def query_gpu_stats():
    """
    Run nvidia-smi query command and parse output.
    Returns a list of dicts with keys:
    ['timestamp', 'index', 'name', 'power_draw_watts', 'temp_gpu_c']
    """
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    query_fields = [
        "index",
        "name",
        "power.draw",
        "temperature.gpu"
    ]
    cmd = [
        "nvidia-smi",
        f"--query-gpu={','.join(query_fields)}",
        "--format=csv,noheader,nounits"
    ]
    try:
        output = subprocess.check_output(cmd, encoding='utf-8')
        # Each line corresponds to one GPU
        gpu_stats = []
        for line in output.strip().split('\n'):
            parts = [x.strip() for x in line.split(',')]
            gpu_info = {
                "timestamp": timestamp,
                "index": int(parts[0]),
                "name": parts[1],
                "power_draw_watts": float(parts[2]),
                "temp_gpu_c": float(parts[3])
            }
            gpu_stats.append(gpu_info)
        return gpu_stats
    except subprocess.CalledProcessError as e:
        print("Failed to run nvidia-smi:", e)
        return []

def monitor_gpus(interval_sec, duration_sec, stats_list, stop_event):
    """
    Poll nvidia-smi at interval_sec intervals, for duration_sec seconds or until stop_event is set.
    Append results to stats_list.
    """
    start_time = time.time()
    while not stop_event.is_set() and (time.time() - start_time < duration_sec):
        stats = query_gpu_stats()
        if stats:
            stats_list.extend(stats)
        time.sleep(interval_sec)

def run_gpu_load(duration_sec):
    """
    Run a heavy tensor operation on GPU to generate workload.
    The workload runs for duration_sec seconds.
    """
    device = torch.device(int(os.getenv("CUDA_VISIBLE_DEVICES")) if torch.cuda.is_available() else "cpu")
    # print("SOMETHING WRONG WITH ENV, MANUALLY SETTING!")
    # device = torch.device(0)
    if device.type == "cpu":
        print("CUDA device not found. Exiting workload.")
        return

    print(f"Starting GPU load on device {device} for {duration_sec} seconds...")
    # Pre-allocate large tensors for matrix multiplication
    size = 2048
    a = torch.randn(size, size, device=device)
    b = torch.randn(size, size, device=device)

    start_time = time.time()
    while time.time() - start_time < duration_sec:
        c = torch.matmul(a, b)
        # Optionally force synchronization to ensure workload is processed
        torch.cuda.synchronize()
    print("GPU load completed.")

def main():
    monitor_interval = 2  # seconds between samples
    load_duration = 60    # seconds GPU will work
    cooldown_duration = 60 # seconds to monitor after workload ends

    all_stats = []
    stop_event = threading.Event()

    # Start monitoring thread that monitors throughout workload + cooldown
    total_monitor_time = load_duration + cooldown_duration
    monitor_thread = threading.Thread(target=monitor_gpus,
                                      args=(monitor_interval, total_monitor_time, all_stats, stop_event))
    monitor_thread.start()

    # Run the GPU workload
    run_gpu_load(load_duration)

    print(f"GPU load finished. Continuing to monitor for cooldown ({cooldown_duration} seconds)...")
    # Wait for cooldown period to finish monitoring
    monitor_thread.join()

    print("Monitoring finished. Saving stats to gpu_stats.csv")

    # Save results to CSV using pandas
    df = pd.DataFrame(all_stats)
    df.to_csv("gpu_stats.csv", index=False)
    print("Saved gpu_stats.csv")

if __name__ == "__main__":
    main()