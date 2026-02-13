"""
Training evolution visualization - Smart system metrics over 5000 iterations.
Stacked subplots sharing the X axis for easy correlation analysis.
"""

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob, os
from datetime import datetime

# --- Load data ---
files = sorted(glob.glob('training_metrics_5000iter_delay_*.csv'), key=os.path.getctime)
if not files:
    raise FileNotFoundError("No 5000-iteration CSV found")
csv_path = files[-1]
print(f"Loading: {csv_path}")
df = pd.read_csv(csv_path)
print(f"Rows: {len(df)}")

x = df['iteration']

# Smoothing helper (rolling average)
def smooth(series, window=5):
    return series.rolling(window=window, min_periods=1, center=True).mean()

# --- Create stacked figure with shared X axis ---
fig, axes = plt.subplots(6, 1, figsize=(18, 22), sharex=True)
fig.suptitle('Smart System Training Evolution (5000 Iterations) — Claude Opus 4.6',
             fontsize=16, fontweight='bold', y=0.995)

# ============================================================
# Panel 1: Reward per Episode
# ============================================================
ax = axes[0]
ax.plot(x, smooth(df['avg_reward_per_episode']), color='#2c3e50', lw=1.5, label='Reward/Episode')
ax.set_ylabel('Reward / Episode')
ax.set_title('Reward per Episode', fontsize=11, fontweight='bold')
ax.legend(loc='upper left', fontsize=8)
ax.grid(alpha=0.3)
ax.axhline(y=0, color='gray', ls='--', lw=0.5)

# ============================================================
# Panel 2: Daily Electrical Cost (non-vacation) 
# ============================================================
ax = axes[1]
ax.plot(x, smooth(df['avg_electrical_cost_per_day']), color='#e74c3c', lw=1.5, label='Daily Cost (non-vac)')
ax.set_ylabel('Cost ($/day)')
ax.set_title('Daily Electrical Cost (Non-Vacation)', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)

# ============================================================
# Panel 3: Tank Temperatures (top + bottom on same graph)
# ============================================================
ax = axes[2]
ax.plot(x, smooth(df['avg_top_temperature']), color='#e74c3c', lw=1.5, label='Top Temp')
ax.plot(x, smooth(df['avg_bottom_temperature']), color='#3498db', lw=1.5, label='Bottom Temp')
ax.set_ylabel('Temperature (°C)')
ax.set_title('Tank Temperatures', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)

# ============================================================
# Panel 4: Appliance Delays (washer + dishwasher on same graph)
# ============================================================
ax = axes[3]
ax.plot(x, smooth(df['avg_washer_delay_hours']), color='#e74c3c', lw=1.5, label='Washer Delay (hrs)')
ax.plot(x, smooth(df['avg_dishwasher_delay_hours']), color='#2ecc71', lw=1.5, label='Dishwasher Delay (hrs)')
ax.set_ylabel('Delay (hours)')
ax.set_title('Appliance Delays', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)

# ============================================================
# Panel 5: Cold Start Percentages (washer, dishwasher, shower)
# ============================================================
ax = axes[4]
ax.plot(x, smooth(df['washer_cold_start_percentage']), color='#e74c3c', lw=1.5, label='Washer Cold Start %')
ax.plot(x, smooth(df['dishwasher_cold_start_percentage']), color='#2ecc71', lw=1.5, label='Dishwasher Cold Start %')
ax.plot(x, smooth(df['cold_shower_percentage']), color='#3498db', lw=1.5, label='Shower Cold %')
ax.set_ylabel('Cold Start %')
ax.set_title('Cold Start Percentages', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)

# ============================================================
# Panel 6: Avg Cold Water Temperature Differences
# ============================================================
ax = axes[5]
ax.plot(x, smooth(df['avg_washer_cold_temp_difference']), color='#e74c3c', lw=1.5, label='Washer Cold Temp Diff')
ax.plot(x, smooth(df['avg_dishwasher_cold_temp_difference']), color='#2ecc71', lw=1.5, label='Dishwasher Cold Temp Diff')
ax.plot(x, smooth(df['avg_shower_cold_temp_difference']), color='#3498db', lw=1.5, label='Shower Cold Temp Diff')
ax.set_ylabel('Temp Diff (°C)')
ax.set_xlabel('Iteration')
ax.set_title('Average Cold Water Temperature Differences', fontsize=11, fontweight='bold')
ax.legend(loc='upper right', fontsize=8)
ax.grid(alpha=0.3)

plt.tight_layout()

ts = datetime.now().strftime("%Y%m%d_%H%M%S")
out = f'opus46_training_evolution_{ts}.png'
fig.savefig(out, dpi=150, bbox_inches='tight')
plt.close(fig)
print(f"Saved: {out}")
