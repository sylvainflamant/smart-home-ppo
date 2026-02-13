"""
Build histogram image from the last 1000 iterations of training data.
Uses per-hour columns from the CSV (e.g. shower_person0_hour00..hour23).
Each CSV row = 10 iterations x 10 episodes x 7 days = 700 days.
Last 1000 iterations = last 100 rows. Total days = 100 * 700 = 70,000.
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import glob
import os

# Find the latest CSV
csv_files = glob.glob('training_metrics_*iter_delay_*.csv')
csv_files.sort(key=os.path.getmtime)
csv_path = csv_files[-1]
print(f"Using CSV: {csv_path}")

df = pd.read_csv(csv_path)
# Last 1000 iterations = last 100 rows (each row = 10 iterations)
last_n = 100
df_last = df.tail(last_n)

n_days = last_n * 700  # 70,000 days
hours = np.arange(24)
hour_labels = [f"{h:02d}" for h in hours]

fig, axes = plt.subplots(2, 2, figsize=(16, 11))
fig.suptitle(f"Training Histograms — Opus 4.6 — Last 1000 Iterations\n({csv_path})",
             fontsize=13, fontweight='bold')

# --- Plot 1: Showers per person ---
ax = axes[0, 0]
colors = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63']
width = 0.2
for p in range(4):
    cols = [f'shower_person{p}_hour{h:02d}' for h in hours]
    vals = df_last[cols].sum().values / n_days
    ax.bar(hours + p * width - 0.3, vals, width, label=f'Person {p}', color=colors[p], alpha=0.85)
ax.set_title('Shower Activities per Person (avg/day)', fontsize=11)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Avg Showers per Day')
ax.set_xticks(hours)
ax.set_xticklabels(hour_labels, fontsize=7)
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)

# --- Plot 2: Washer load transitions + starts ---
ax = axes[0, 1]
load_cols = [f'washer_load_transition_hour{h:02d}' for h in hours]
start_cols = [f'washer_start_hour{h:02d}' for h in hours]
loads = df_last[load_cols].sum().values / n_days
starts = df_last[start_cols].sum().values / n_days
width = 0.35
ax.bar(hours - width/2, loads, width, label='Load Transitions', color='#42A5F5', alpha=0.85)
ax.bar(hours + width/2, starts, width, label='Starts', color='#EF5350', alpha=0.85)
ax.set_title('Washer: Load Transitions & Starts (avg/day)', fontsize=11)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Avg per Day')
ax.set_xticks(hours)
ax.set_xticklabels(hour_labels, fontsize=7)
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)

# --- Plot 3: Dishwasher load transitions + starts ---
ax = axes[1, 0]
load_cols = [f'dishwasher_load_transition_hour{h:02d}' for h in hours]
start_cols = [f'dishwasher_start_hour{h:02d}' for h in hours]
loads = df_last[load_cols].sum().values / n_days
starts = df_last[start_cols].sum().values / n_days
ax.bar(hours - width/2, loads, width, label='Load Transitions', color='#66BB6A', alpha=0.85)
ax.bar(hours + width/2, starts, width, label='Starts', color='#FFA726', alpha=0.85)
ax.set_title('Dishwasher: Load Transitions & Starts (avg/day)', fontsize=11)
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Avg per Day')
ax.set_xticks(hours)
ax.set_xticklabels(hour_labels, fontsize=7)
ax.legend(fontsize=8)
ax.grid(axis='y', alpha=0.3)

# --- Plot 4: Avg Top Temp + Avg Heating per hour (dual axis) ---
ax = axes[1, 1]
top_cols = [f'top_temp_hour{h:02d}' for h in hours]
heat_cols = [f'heating_action_hour{h:02d}' for h in hours]
avg_top = df_last[top_cols].sum().values / n_days
avg_heat = df_last[heat_cols].sum().values / n_days

ax.plot(hours, avg_top, 'o-', color='#E53935', linewidth=2, markersize=4, label='Avg Top Temp (°C)')
ax.set_ylabel('Temperature (°C)', color='#E53935')
ax.tick_params(axis='y', labelcolor='#E53935')
ax.set_xlabel('Hour of Day')
ax.set_xticks(hours)
ax.set_xticklabels(hour_labels, fontsize=7)

ax2 = ax.twinx()
ax2.plot(hours, avg_heat, 's-', color='#1E88E5', linewidth=2, markersize=4, label='Avg Heating Level')
ax2.set_ylabel('Heating Level (0-4)', color='#1E88E5')
ax2.tick_params(axis='y', labelcolor='#1E88E5')

ax.set_title('Avg Top Tank Temp & Heating Level per Hour', fontsize=11)
# Combined legend
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8, loc='lower left')
ax.grid(axis='y', alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output = f"opus46_histograms_v22_last1000_{timestamp}.png"
plt.savefig(output, dpi=150, bbox_inches='tight')
print(f"Saved: {output}")
plt.close()
