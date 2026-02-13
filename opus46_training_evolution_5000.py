"""
Training evolution over 5000 iterations — 5 stacked graphs.
Designed for slide use: large bold titles, thick traces.
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime

csv_path = 'training_metrics_5000iter_delay_20260212_003337.csv'
df = pd.read_csv(csv_path)
iters = df['iteration'].values

fig, axes = plt.subplots(5, 1, figsize=(22, 14), sharex=True)
fig.suptitle('Training Evolution — 5000 Iterations (V2.1)', fontsize=30, fontweight='bold', y=0.995)

LW = 3.0
TITLE_SZ = 26
YLABEL_SZ = 22
TICK_SZ = 18
LEGEND_SZ = 18
XLABEL_SZ = 22

def smooth(y, window=15):
    return pd.Series(y).rolling(window, min_periods=1, center=True).mean().values

# --- Graph 1: Rewards ---
ax = axes[0]
ax.plot(iters, smooth(df['avg_reward_per_step']), color='#1565C0', linewidth=LW, label='Avg Reward / Step')
ax.set_title('Reward per Step', fontsize=TITLE_SZ, fontweight='bold', pad=10)
ax.set_ylabel('Reward', fontsize=YLABEL_SZ, fontweight='bold')
ax.legend(fontsize=LEGEND_SZ, loc='lower right')
ax.grid(alpha=0.3)
ax.tick_params(labelsize=TICK_SZ)

# --- Graph 2: Daily Electrical Cost ---
ax = axes[1]
ax.plot(iters, smooth(df['avg_electrical_cost_per_day']), color='#E53935', linewidth=LW, label='Smart')
if 'ns_avg_electrical_cost_per_day' in df.columns:
    ax.plot(iters, smooth(df['ns_avg_electrical_cost_per_day']), color='#FF8A65', linewidth=LW, linestyle='--', label='Non-Smart')
ax.set_title('Daily Electrical Cost ($)', fontsize=TITLE_SZ, fontweight='bold', pad=10)
ax.set_ylabel('$/day', fontsize=YLABEL_SZ, fontweight='bold')
ax.legend(fontsize=LEGEND_SZ, loc='upper right')
ax.grid(alpha=0.3)
ax.tick_params(labelsize=TICK_SZ)

# --- Graph 3: Top & Bottom Temperature ---
ax = axes[2]
ax.plot(iters, smooth(df['avg_top_temperature']), color='#E53935', linewidth=LW, label='Top Temp')
ax.plot(iters, smooth(df['avg_bottom_temperature']), color='#1E88E5', linewidth=LW, label='Bottom Temp')
ax.set_title('Tank Temperatures (°C)', fontsize=TITLE_SZ, fontweight='bold', pad=10)
ax.set_ylabel('°C', fontsize=YLABEL_SZ, fontweight='bold')
ax.legend(fontsize=LEGEND_SZ, loc='lower right')
ax.grid(alpha=0.3)
ax.tick_params(labelsize=TICK_SZ)

# --- Graph 4: Cold Start % ---
ax = axes[3]
ax.plot(iters, smooth(df['cold_shower_percentage']), color='#7B1FA2', linewidth=LW, label='Cold Showers %')
ax.plot(iters, smooth(df['washer_cold_start_percentage']), color='#00897B', linewidth=LW, label='Washer Cold Start %')
ax.plot(iters, smooth(df['dishwasher_cold_start_percentage']), color='#F57C00', linewidth=LW, label='Dishwasher Cold Start %')
ax.set_title('Cold Start Percentages', fontsize=TITLE_SZ, fontweight='bold', pad=10)
ax.set_ylabel('%', fontsize=YLABEL_SZ, fontweight='bold')
ax.legend(fontsize=LEGEND_SZ, loc='upper right')
ax.grid(alpha=0.3)
ax.tick_params(labelsize=TICK_SZ)

# --- Graph 5: Avg Cold Temp Difference ---
ax = axes[4]
ax.plot(iters, smooth(df['avg_shower_cold_temp_difference']), color='#7B1FA2', linewidth=LW, label='Shower Cold Δ°C')
ax.plot(iters, smooth(df['avg_washer_cold_temp_difference']), color='#00897B', linewidth=LW, label='Washer Cold Δ°C')
ax.plot(iters, smooth(df['avg_dishwasher_cold_temp_difference']), color='#F57C00', linewidth=LW, label='Dishwasher Cold Δ°C')
ax.set_title('Avg Cold Temperature Difference (°C)', fontsize=TITLE_SZ, fontweight='bold', pad=10)
ax.set_ylabel('°C', fontsize=YLABEL_SZ, fontweight='bold')
ax.set_xlabel('Iteration', fontsize=XLABEL_SZ, fontweight='bold')
ax.legend(fontsize=LEGEND_SZ, loc='upper right')
ax.grid(alpha=0.3)
ax.tick_params(labelsize=TICK_SZ)

plt.tight_layout(rect=[0, 0, 1, 0.98])
for a in axes:
    for label in a.get_yticklabels():
        label.set_fontweight('bold')
    for label in a.get_xticklabels():
        label.set_fontweight('bold')
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
output = f"opus46_evolution_5000iter_{timestamp}.png"
plt.savefig(output, dpi=150, bbox_inches='tight')
print(f"Saved: {output}")
plt.close()
