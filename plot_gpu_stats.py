import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import sys
from datetime import datetime

def plot_gpu_stats(csv_filepath, output_png=None):
    # Load CSV data
    df = pd.read_csv(csv_filepath)

    # Convert timestamp to datetime
    df['timestamp'] = pd.to_datetime(df['timestamp'])

    # Create figure and axis objects
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot Power Draw (Watts) on left y-axis
    color_power = 'tab:red'
    ax1.set_xlabel('Time')
    ax1.set_ylabel('Power Draw (W)', color=color_power)
    ax1.plot(df['timestamp'], df['power_draw_watts'], color=color_power, label='Power Draw')
    ax1.tick_params(axis='y', labelcolor=color_power)
    ax1.grid(True, which='both', axis='x', linestyle='--', alpha=0.6)

    # Create a second y-axis for Temperature (°C)
    ax2 = ax1.twinx()
    color_temp = 'tab:blue'
    ax2.set_ylabel('Temperature (°C)', color=color_temp)
    ax2.plot(df['timestamp'], df['temp_gpu_c'], color=color_temp, label='Temp (°C)')
    ax2.tick_params(axis='y', labelcolor=color_temp)

    # Create a third y-axis for Utilization (%) on the right, offset a bit
    ax3 = ax1.twinx()
    color_util = 'tab:green'
    ax3.spines.right.set_position(("axes", 1.15))  # offset right spine
    ax3.set_ylabel('GPU Utilization (%)', color=color_util)
    ax3.plot(df['timestamp'], df['util_gpu_percent'], color=color_util, label='Utilization (%)')
    ax3.tick_params(axis='y', labelcolor=color_util)

    # Format x-axis dates nicely
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
    fig.autofmt_xdate()

    # Title and legends
    gpu_index = df['index'].iloc[0] if 'index' in df.columns else 'Unknown GPU'
    gpu_name = ''
    if 'name' in df.columns:
        gpu_name = df['name'].iloc[0]

    plt.title(f'GPU {gpu_index} Usage Stats Over Time {("- " + gpu_name) if gpu_name else ""}')
    
    # Combine legends from all axes
    lines = []
    labels = []
    for ax in [ax1, ax2, ax3]:
        line, label = ax.get_legend_handles_labels()
        lines.extend(line)
        labels.extend(label)
    ax1.legend(lines, labels, loc='upper left')

    plt.tight_layout()

    # Save the figure
    if output_png is None:
        output_png = csv_filepath.replace('.csv', '.png')
    plt.savefig(output_png, dpi=150)
    print(f"Plot saved to {output_png}")

    plt.close(fig)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python plot_gpu_stats.py <gpu_stats.csv> [output.png]")
        sys.exit(1)
    csv_file = sys.argv[1]
    output_file = sys.argv[2] if len(sys.argv) >= 3 else None
    plot_gpu_stats(csv_file, output_file)