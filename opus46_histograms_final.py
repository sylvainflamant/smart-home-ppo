"""
Generate comprehensive histograms from the last 1000 iterations of training data.
Model: V2.1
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

# Calculate total number of days for averaging
n_rows = len(df_last)
n_days = n_rows * ITERATIONS_PER_ROW * DAYS_PER_ITERATION

print(f"Number of days for averaging: {n_days}")

# Initialize histograms (24 hours)
hours = np.arange(24)

# Shower histograms per person
shower_p0 = np.zeros(24)
shower_p1 = np.zeros(24)
shower_p2 = np.zeros(24)
shower_p3 = np.zeros(24)

# Appliance histograms
washer_loads = np.zeros(24)
washer_starts = np.zeros(24)
dishwasher_loads = np.zeros(24)
dishwasher_starts = np.zeros(24)

# Temperature and heating histograms
top_temps = np.zeros(24)
bottom_temps = np.zeros(24)
heating_levels = np.zeros(24)

# Sum across all rows
print("Aggregating hourly data...")
for idx, row in df_last.iterrows():
    for hour in range(24):
        # Showers per person
        shower_p0[hour] += row[f'shower_person0_hour{hour:02d}']
        shower_p1[hour] += row[f'shower_person1_hour{hour:02d}']
        shower_p2[hour] += row[f'shower_person2_hour{hour:02d}']
        shower_p3[hour] += row[f'shower_person3_hour{hour:02d}']
        
        # Appliances
        washer_loads[hour] += row[f'washer_load_transition_hour{hour:02d}']
        washer_starts[hour] += row[f'washer_start_hour{hour:02d}']
        dishwasher_loads[hour] += row[f'dishwasher_load_transition_hour{hour:02d}']
        dishwasher_starts[hour] += row[f'dishwasher_start_hour{hour:02d}']
        
        # Temperature and heating
        top_temps[hour] += row[f'top_temp_hour{hour:02d}']
        heating_levels[hour] += row[f'heating_action_hour{hour:02d}']

# Divide temperature by number of days to get average
top_temps = top_temps / n_days
# Divide heating by number of days to get average (already in 0-4 scale)
heating_levels = heating_levels / n_days

print("Creating visualization...")

# Create figure with 2x2 grid
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle('Training Histograms - Last 1000 Iterations (V2.1)', 
             fontsize=16, fontweight='bold', y=0.995)

bar_width = 0.2

# Color scheme for persons
colors_persons = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# ===== Panel 1: Shower activities per person =====
ax = axes[0, 0]
x = np.arange(24)
ax.bar(x - 1.5*bar_width, shower_p0, bar_width, label='Person 1', color=colors_persons[0], alpha=0.8)
ax.bar(x - 0.5*bar_width, shower_p1, bar_width, label='Person 2', color=colors_persons[1], alpha=0.8)
ax.bar(x + 0.5*bar_width, shower_p2, bar_width, label='Person 3', color=colors_persons[2], alpha=0.8)
ax.bar(x + 1.5*bar_width, shower_p3, bar_width, label='Person 4', color=colors_persons[3], alpha=0.8)
ax.set_title('Shower Activities per Person', fontsize=12, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 2))
ax.legend(loc='upper left', fontsize=9)
ax.grid(axis='y', alpha=0.3)

# ===== Panel 2: Washer loads and starts =====
ax = axes[0, 1]
x = np.arange(24)
ax.bar(x - bar_width/2, washer_loads, bar_width, label='Loads', color='#e377c2', alpha=0.8)
ax.bar(x + bar_width/2, washer_starts, bar_width, label='Starts', color='#d62728', alpha=0.8)
ax.set_title('Washer Load Transitions & Starts', fontsize=12, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 2))
ax.legend(loc='upper left', fontsize=9)
ax.grid(axis='y', alpha=0.3)

# ===== Panel 3: Dishwasher loads and starts =====
ax = axes[1, 0]
x = np.arange(24)
ax.bar(x - bar_width/2, dishwasher_loads, bar_width, label='Loads', color='#7f7f7f', alpha=0.8)
ax.bar(x + bar_width/2, dishwasher_starts, bar_width, label='Starts', color='#bcbd22', alpha=0.8)
ax.set_title('Dishwasher Load Transitions & Starts', fontsize=12, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Count')
ax.set_xticks(range(0, 24, 2))
ax.legend(loc='upper left', fontsize=9)
ax.grid(axis='y', alpha=0.3)

# ===== Panel 4: Temperature and heating =====
ax = axes[1, 1]
ax2 = ax.twinx()

# Plot temperatures on left axis
line1 = ax.plot(hours, top_temps, marker='o', linewidth=2, markersize=5, 
                label='Avg Top Temp', color='#17becf')
line2 = ax.plot(hours, bottom_temps, marker='s', linewidth=2, markersize=5, 
                label='Avg Bottom Temp', color='#1f77b4')

# Plot heating on right axis
line3 = ax2.plot(hours, heating_levels, marker='^', linewidth=2, markersize=5, 
                 label='Avg Heating Level', color='#ff7f0e', linestyle='--')

ax.set_title('Temperature & Heating per Hour', fontsize=12, fontweight='bold')
ax.set_xlabel('Hour of Day')
ax.set_ylabel('Temperature (°C)', color='#17becf')
ax2.set_ylabel('Heating Level (0-4)', color='#ff7f0e')
ax.set_xticks(range(0, 24, 2))
ax.tick_params(axis='y', labelcolor='#17becf')
ax2.tick_params(axis='y', labelcolor='#ff7f0e')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim([0, max(top_temps) * 1.1])
ax2.set_ylim([0, 4])

# Combine legends
lines = line1 + line2 + line3
labels = [l.get_label() for l in lines]
ax.legend(lines, labels, loc='upper left', fontsize=9)

plt.tight_layout()

# Save the figure
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f'opus46_histograms_v21_last1000_{timestamp}.png'
plt.savefig(filename, dpi=150, bbox_inches='tight')
print(f"Saved: {filename}")

# Print summary statistics
print("\n=== Summary Statistics ===")
print(f"Total days analyzed: {n_days:,}")
print(f"Total iterations: {len(df_last) * ITERATIONS_PER_ROW}")
print(f"\nShowers:")
print(f"  Person 1: {int(shower_p0.sum())}")
print(f"  Person 2: {int(shower_p1.sum())}")
print(f"  Person 3: {int(shower_p2.sum())}")
print(f"  Person 4: {int(shower_p3.sum())}")
print(f"  Total: {int((shower_p0 + shower_p1 + shower_p2 + shower_p3).sum())}")
print(f"\nAppliances:")
print(f"  Washer loads: {int(washer_loads.sum())}")
print(f"  Washer starts: {int(washer_starts.sum())}")
print(f"  Dishwasher loads: {int(dishwasher_loads.sum())}")
print(f"  Dishwasher starts: {int(dishwasher_starts.sum())}")
print(f"\nTemperature:")
print(f"  Avg top temp: {top_temps.mean():.1f}°C")
print(f"  Peak hour top temp: {top_temps.max():.1f}°C")
print(f"  Avg bottom temp: {bottom_temps.mean():.1f}°C")
print(f"\nHeating:")
print(f"  Avg level: {heating_levels.mean():.2f}")
print(f"  Peak hour level: {heating_levels.max():.2f}")

plt.show()
