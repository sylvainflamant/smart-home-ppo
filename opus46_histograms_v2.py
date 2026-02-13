"""
Generate comprehensive histograms from the last 1000 iterations of training data.
Model: Opus 4.6
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

# Configuration
CSV_FILE = 'training_metrics_1000iter_delay_20260212_122134.csv'
SHORT_REPORT_INTERVAL = 10  # CSV rows written every 10 iterations
ITERATIONS_PER_ROW = 10
DAYS_PER_ITERATION = 70  # Each iteration = 10 episodes × 7 days

# Read the CSV file
print(f"Reading {CSV_FILE}...")
df = pd.read_csv(CSV_FILE)

# Get the last 1000 iterations (last 100 rows since each row = 10 iterations)
rows_for_1000_iter = 1000 // ITERATIONS_PER_ROW
df_last = df.tail(rows_for_1000_iter)

print(f"Loaded {len(df_last)} rows representing {len(df_last) * ITERATIONS_PER_ROW} iterations")
print(f"Total days in data: {len(df_last) * ITERATIONS_PER_ROW * DAYS_PER_ITERATION}")

# Calculate total number of days for averaging
n_rows = len(df_last)
n_days = n_rows * ITERATIONS_PER_ROW * DAYS_PER_ITERATION

print(f"Number of days for averaging: {n_days}")

# Extract histogram data (stored as strings, need to parse)
def parse_histogram(hist_str):
    """Parse histogram string '[1.0, 2.0, ...]' into numpy array"""
    if pd.isna(hist_str):
        return np.zeros(24)
    # Remove brackets and split by comma
    values = hist_str.strip('[]').split(',')
    return np.array([float(v.strip()) for v in values if v.strip()])

# Parse all histogram columns
print("Parsing histogram data...")

# Shower histograms (per person and total)
shower_p0 = np.zeros(24)
shower_p1 = np.zeros(24)
shower_p2 = np.zeros(24)
shower_p3 = np.zeros(24)
shower_total = np.zeros(24)

# Appliance histograms
washer_loads = np.zeros(24)
washer_starts = np.zeros(24)
dishwasher_loads = np.zeros(24)
dishwasher_starts = np.zeros(24)

# Temperature and heating histograms
avg_top_temp = np.zeros(24)
avg_heating = np.zeros(24)

# Sum across all rows
for idx, row in df_last.iterrows():
    # Showers
    shower_p0 += parse_histogram(row['shower_p0_histogram'])
    shower_p1 += parse_histogram(row['shower_p1_histogram'])
    shower_p2 += parse_histogram(row['shower_p2_histogram'])
    shower_p3 += parse_histogram(row['shower_p3_histogram'])
    shower_total += parse_histogram(row['shower_total_histogram'])
    
    # Appliances
    washer_loads += parse_histogram(row['washer_load_histogram'])
    washer_starts += parse_histogram(row['washer_start_histogram'])
    dishwasher_loads += parse_histogram(row['dishwasher_load_histogram'])
    dishwasher_starts += parse_histogram(row['dishwasher_start_histogram'])
    
    # Temperature and heating (these are accumulated sums, need to divide by days)
    avg_top_temp += parse_histogram(row['avg_top_temp_histogram'])
    avg_heating += parse_histogram(row['avg_heating_histogram'])

# Divide temperature and heating by number of days
avg_top_temp = avg_top_temp / n_days
avg_heating = avg_heating / n_days * 4.0  # Multiply by 4 to restore 0-4 scale (stored as 0-1)

print("Creating visualization...")

# Create figure with 3x3 grid
fig, axes = plt.subplots(3, 3, figsize=(18, 12))
fig.suptitle('Training Histograms - Last 1000 Iterations (Opus 4.6)', 
             fontsize=16, fontweight='bold', y=0.995)

hours = np.arange(24)
bar_width = 0.8

# Color scheme
color_person = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
color_total = '#8c564b'
color_washer = '#e377c2'
color_dishwasher = '#7f7f7f'
color_temp = '#17becf'
color_heating = '#bcbd22'

# Row 1: Showers by person
for i in range(4):
    ax = axes[0, i] if i < 3 else axes[1, 0]
    if i < 4:
        data = [shower_p0, shower_p1, shower_p2, shower_p3][i]
        ax.bar(hours, data, width=bar_width, color=color_person[i], alpha=0.7, edgecolor='black')
        ax.set_title(f'Showers - Person {i+1}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Hour of Day')
        ax.set_ylabel('Count')
        ax.set_xticks(range(0, 24, 3))
        ax.grid(axis='y', alpha=0.3)

# Row 1, Col 4: Total showers
ax = axes[0, 3] if True else axes[1, 1]
# Actually, let's use position [1, 1] for total showers
ax = axes[1, 1]
ax.bar(hours, shower_total, width=bar_width, color=color_total, alpha=0.7, edgecolor='black')
ax.set_title('Total Showers', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 3))
ax.grid(axis='y', alpha=0.3)

# Row 2: Appliances
# Washer loads
ax = axes[1, 2]
ax.bar(hours, washer_loads, width=bar_width, color=color_washer, alpha=0.7, edgecolor='black')
ax.set_title('Washer Loads', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 3))
ax.grid(axis='y', alpha=0.3)

# Washer starts
ax = axes[2, 0]
ax.bar(hours, washer_starts, width=bar_width, color=color_washer, alpha=0.7, edgecolor='black')
ax.set_title('Washer Starts', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 3))
ax.grid(axis='y', alpha=0.3)

# Dishwasher loads
ax = axes[2, 1]
ax.bar(hours, dishwasher_loads, width=bar_width, color=color_dishwasher, alpha=0.7, edgecolor='black')
ax.set_title('Dishwasher Loads', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 3))
ax.grid(axis='y', alpha=0.3)

# Dishwasher starts
ax = axes[2, 2]
ax.bar(hours, dishwasher_starts, width=bar_width, color=color_dishwasher, alpha=0.7, edgecolor='black')
ax.set_title('Dishwasher Starts', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 3))
ax.grid(axis='y', alpha=0.3)

# Row 3: Temperature and heating
# Average top temperature
ax = axes[0, 2]
ax.bar(hours, avg_top_temp, width=bar_width, color=color_temp, alpha=0.7, edgecolor='black')
ax.set_title('Avg Top Tank Temp per Hour (°C)', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Temperature (°C)')
ax.set_xticks(range(0, 24, 3))
ax.set_ylim([0, max(avg_top_temp) * 1.1])
ax.grid(axis='y', alpha=0.3)

# Average heating level
ax = axes[1, 3]
# Actually use position [0, 3]
ax = axes[0, 3]
ax.bar(hours, avg_heating, width=bar_width, color=color_heating, alpha=0.7, edgecolor='black')
ax.set_title('Avg Heating Level per Hour', fontsize=11, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Heating Level (0-4)')
ax.set_xticks(range(0, 24, 3))
ax.set_ylim([0, 4])
ax.grid(axis='y', alpha=0.3)

# Summary statistics in the last panel
ax = axes[1, 3]
ax.axis('off')
summary_text = f"""
Summary Statistics (Last 1000 Iterations)

Total Days: {n_days:,}
Total Iterations: {len(df_last) * ITERATIONS_PER_ROW}

Showers:
  Person 1: {int(shower_p0.sum())}
  Person 2: {int(shower_p1.sum())}
  Person 3: {int(shower_p2.sum())}
  Person 4: {int(shower_p3.sum())}
  Total: {int(shower_total.sum())}

Appliances:
  Washer Loads: {int(washer_loads.sum())}
  Washer Starts: {int(washer_starts.sum())}
  Dishwasher Loads: {int(dishwasher_loads.sum())}
  Dishwasher Starts: {int(dishwasher_starts.sum())}

Temperature:
  Avg Top Temp: {avg_top_temp.mean():.1f}°C
  Peak Hour Temp: {avg_top_temp.max():.1f}°C

Heating:
  Avg Level: {avg_heating.mean():.2f}
  Peak Hour Level: {avg_heating.max():.2f}
"""
ax.text(0.1, 0.95, summary_text, transform=ax.transAxes, 
        fontsize=10, verticalalignment='top', fontfamily='monospace',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

plt.tight_layout()

# Save the figure
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f'opus46_histograms_last1000_{timestamp}.png'
plt.savefig(filename, dpi=150, bbox_inches='tight')
print(f"Saved: {filename}")

plt.show()
