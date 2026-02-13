"""
Opus 4.6 - Hourly histogram visualization (3x3 grid).
Reads the last 1000 iterations from the most recent 5000-iteration training CSV.
"""

import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob, os
from datetime import datetime


def load_data():
    candidates = sorted(glob.glob('training_metrics_5000iter_delay_*.csv'), key=os.path.getctime)
    if not candidates:
        raise FileNotFoundError("No 5000-iteration training CSV found")
    path = candidates[-1]
    print(f"CSV file : {path}")
    df = pd.read_csv(path)
    print(f"Total rows: {len(df)}")
    df = df.tail(1000).reset_index(drop=True)
    print(f"Selected : {len(df)} rows")
    return df


def aggregate(df):
    hours = np.arange(24)
    prefixes = [
        'shower_person0', 'shower_person1', 'shower_person2', 'shower_person3',
        'washer_load_transition', 'washer_start',
        'dishwasher_load_transition', 'dishwasher_start',
        'top_temp', 'heating_action',
    ]
    data = {}
    for pfx in prefixes:
        data[pfx] = np.array([df[f'{pfx}_hour{h:02d}'].sum() for h in hours])
    return data


def plot(data, n_days, n_iter):
    h = np.arange(24)
    xticks = range(0, 24, 2)

    fig, ax = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle(
        f'Smart Home Water Heater — Hourly Histograms (Last {n_iter} rows, {n_days:,} days) — Claude Opus 4.6',
        fontsize=15, fontweight='bold', y=0.998)

    # (0,0) Showers by person
    w = 0.2
    for i, (key, lbl, clr) in enumerate([
        ('shower_person0', 'Person 0', '#1f77b4'),
        ('shower_person1', 'Person 1', '#ff7f0e'),
        ('shower_person2', 'Person 2', '#2ca02c'),
        ('shower_person3', 'Person 3', '#d62728'),
    ]):
        ax[0,0].bar(h + (i-1.5)*w, data[key], w, label=lbl, color=clr, alpha=0.85)
    ax[0,0].set(title='Shower Activity by Person', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[0,0].legend(fontsize=7); ax[0,0].grid(axis='y', alpha=0.3)

    # (0,1) Total showers
    total_sh = data['shower_person0'] + data['shower_person1'] + data['shower_person2'] + data['shower_person3']
    ax[0,1].bar(h, total_sh, color='#3498db', alpha=0.85)
    ax[0,1].set(title='Total Shower Activity', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[0,1].grid(axis='y', alpha=0.3)

    # (0,2) Washer load transitions
    ax[0,2].bar(h, data['washer_load_transition'], color='#e74c3c', alpha=0.85)
    ax[0,2].set(title='Washer Load Transitions', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[0,2].grid(axis='y', alpha=0.3)

    # (1,0) Washer smart starts
    ax[1,0].bar(h, data['washer_start'], color='#c0392b', alpha=0.85)
    ax[1,0].set(title='Washer Starts (Smart)', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[1,0].grid(axis='y', alpha=0.3)

    # (1,1) Dishwasher load transitions
    ax[1,1].bar(h, data['dishwasher_load_transition'], color='#2ecc71', alpha=0.85)
    ax[1,1].set(title='Dishwasher Load Transitions', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[1,1].grid(axis='y', alpha=0.3)

    # (1,2) Dishwasher smart starts
    ax[1,2].bar(h, data['dishwasher_start'], color='#27ae60', alpha=0.85)
    ax[1,2].set(title='Dishwasher Starts (Smart)', xlabel='Hour', ylabel='Count', xticks=xticks)
    ax[1,2].grid(axis='y', alpha=0.3)

    # (2,0) Avg top tank temperature per hour
    avg_temp = data['top_temp'] / n_days
    ax[2,0].plot(h, avg_temp, 'o-', lw=2, ms=5, color='#f39c12')
    ax[2,0].fill_between(h, avg_temp, alpha=0.25, color='#f39c12')
    ax[2,0].set(title='Avg Top Tank Temp per Hour', xlabel='Hour', ylabel='deg C', xticks=xticks)
    ax[2,0].set_ylim(0, max(avg_temp)*1.15)
    ax[2,0].grid(alpha=0.3)

    # (2,1) Avg heating level per hour (stored as level/4, so multiply back)
    avg_heat = data['heating_action'] / n_days * 4.0
    ax[2,1].plot(h, avg_heat, 's-', lw=2, ms=5, color='#9b59b6')
    ax[2,1].fill_between(h, avg_heat, alpha=0.25, color='#9b59b6')
    ax[2,1].set(title='Avg Heating Level per Hour', xlabel='Hour', ylabel='Level (0-4)', xticks=xticks)
    ax[2,1].set_ylim(0, 4)
    ax[2,1].grid(alpha=0.3)

    # (2,2) Summary
    ax[2,2].axis('off')
    wdr = (1 - data['washer_start'].sum()/data['washer_load_transition'].sum())*100 if data['washer_load_transition'].sum() else 0
    ddr = (1 - data['dishwasher_start'].sum()/data['dishwasher_load_transition'].sum())*100 if data['dishwasher_load_transition'].sum() else 0
    txt = (
        f"SUMMARY  ({n_iter} rows, {n_days:,} days)\n"
        f"-----------------------------\n"
        f"Showers      : {int(total_sh.sum()):>8,}   peak {np.argmax(total_sh)}h\n"
        f"Washer loads : {int(data['washer_load_transition'].sum()):>8,}\n"
        f"Washer starts: {int(data['washer_start'].sum()):>8,}   delay {wdr:.1f}%\n"
        f"DW loads     : {int(data['dishwasher_load_transition'].sum()):>8,}\n"
        f"DW starts    : {int(data['dishwasher_start'].sum()):>8,}   delay {ddr:.1f}%\n"
        f"-----------------------------\n"
        f"Avg top temp : {avg_temp.mean():.1f}C  ({avg_temp.min():.1f}-{avg_temp.max():.1f})\n"
        f"Avg heating  : {avg_heat.mean():.2f}    peak {np.argmax(avg_heat)}h\n"
    )
    ax[2,2].text(0.05, 0.92, txt, transform=ax[2,2].transAxes, fontsize=10,
                 va='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round', fc='wheat', alpha=0.6))

    plt.tight_layout()
    return fig


def main():
    df = load_data()
    n_rows = len(df)
    iters = df['iteration']
    report_interval = int(iters.iloc[1] - iters.iloc[0]) if len(iters) > 1 else 10
    days_per_row = report_interval * 70
    n_days = n_rows * days_per_row
    print(f"Report interval: {report_interval}, days/row: {days_per_row}, total days: {n_days:,}")
    data = aggregate(df)
    fig = plot(data, n_days, n_rows)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = f'opus46_histograms_{ts}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {out}")


if __name__ == '__main__':
    main()
