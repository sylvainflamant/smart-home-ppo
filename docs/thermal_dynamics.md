# Water Heater Thermal Dynamics Model

This document describes the thermal simulation of the stratified water heater tank.

## Tank Parameters

| Parameter | Value |
|-----------|-------|
| Tank Capacity | 200 liters (10 layers × 20 L) |
| Heating Efficiency | 95% |
| Surface Area | 3.85 m² |
| Heat Loss Coefficient | 0.75 W/(m²·°C) |
| Substeps per Hour | 10 (6 minutes each) |

## Order of Operations (per substep)

1. Heating — energy distribution from bottom-mounted element
2. Buoyancy + Convection — mixing of unstable stratification
3. Conduction — heat transfer between adjacent layers
4. Heat Loss — thermal leakage to ambient

---

## 1. Heating

Five power levels: 0W, 1000W, 2000W, 3000W, 4000W.

Heat is distributed using exponential decay from the bottom:

```
distribution[layer] = k × 1.3^(-(layer+1)),  k = 0.32346
```

| Layer | Position | Share |
|-------|----------|-------|
| 0 | Bottom | 24.88% |
| 1 | | 19.14% |
| 2 | | 14.72% |
| 3 | | 11.33% |
| 4 | | 8.71% |
| 5 | | 6.70% |
| 6 | | 5.15% |
| 7 | | 3.97% |
| 8 | | 3.05% |
| 9 | Top | 2.35% |

Temperature increase per layer per substep:
```
total_energy = power × 0.95 × 0.1h × 3600  (Joules)
temp_increase = (total_energy × distribution[layer]) / (20 kg × 4186 J/(kg·K))
```

---

## 2. Buoyancy and Convection

When a lower layer is hotter than the layer above (unstable stratification), two processes act:

### Buoyancy Mixing (rate = 2.0/hour)
```
mixing_fraction = 2.0 × dt × min(1.0, temp_diff / 2.5)
avg = (T[i] + T[i+1]) / 2
T[i]   = T[i]   × (1 - f) + avg × f
T[i+1] = T[i+1] × (1 - f) + avg × f
```

### Convection Currents (rate = 1.5/hour)
```
transfer_fraction = 1.5 × dt × min(1.0, temp_diff / 2.5)
temp_to_transfer = T[i] × transfer_fraction
T[i]   -= temp_to_transfer × 0.96
T[i+1] += temp_to_transfer × 0.96
```

The 0.96 factor accounts for energy losses during convective transfer.

---

## 3. Conduction (rate = 2.0/hour)

Bidirectional heat transfer between adjacent layers:
```
temp_change = 2.0 × dt × (T[i+1] - T[i])
T[i]   += temp_change
T[i+1] -= temp_change
```

---

## 4. Heat Loss

Each layer loses heat to the ambient environment:
```
heat_loss_watts = 0.75 × (3.85 / 10) × (T[layer] - ambient_temp)
temp_drop = (heat_loss_watts × dt × 3600) / (20 × 4186)
```

Typical standby loss: ~1–2°C per hour depending on ambient temperature.

---

## 5. Water Usage

When hot water is drawn, a cascade effect occurs:

For each complete layer (20L) drawn:
1. All layers shift up by one position
2. Bottom layer fills with cold inlet water

For partial draws (< 20L), each layer mixes proportionally with the layer below (bottom layer mixes with inlet water).

Example — drawing 30L from [60,58,56,54,52,50,48,46,44,42]°C with 10°C inlet:
1. First 20L (complete cascade): [10,60,58,56,54,52,50,48,46,44]°C
2. Next 10L (0.5 partial mixing): [10,35,59,57,55,53,51,49,47,45]°C

---

## 6. Safety Systems

### Intra-Substep Safety Check

Before each substep's heating phase, if any layer exceeds 75°C, heating is forced to 0. This prevents overshoot during the heating phase.

### Graduated Safety Rule

Applied once per step (before thermal simulation), based on the maximum of top, bottom, average, and individual layer temperatures:

| Max Temperature | Action |
|-----------------|--------|
| > 75°C | Force heating to 0 |
| 70–75°C | Reduce heating by 2 levels (min 0) |
| 65–70°C | Reduce heating by 1 level |
| < 65°C | No restriction |

Example:
| Temp | Agent Action | Applied Action | Reason |
|------|-------------|----------------|--------|
| 77°C | 4 | 0 | Critical cutoff |
| 72°C | 4 | 2 | Reduce by 2 |
| 72°C | 1 | 0 | Reduce by 2 (clamped) |
| 67°C | 3 | 2 | Reduce by 1 |
| 63°C | 4 | 4 | Below threshold |

---

## 7. Non-Smart Baseline

A simple threshold-based controller used for comparison. No optimization or scheduling.

| Mode | Threshold |
|------|-----------|
| Normal | 50°C |
| Vacation | 20°C |

For vacations < 5 days: 50% chance the user forgets to set vacation mode.

Heating level based on deficit (threshold - tank_temp):

| Deficit | Level |
|---------|-------|
| ≥ 28°C | 4 (4000W) |
| ≥ 15°C | 3 (3000W) |
| ≥ 7°C | 2 (2000W) |
| ≥ 0°C | 1 (1000W) |
| < 0°C | 0 (Off) |

---

## 8. Temperature Measurement Points

| Measurement | Calculation |
|-------------|-------------|
| Top Temperature | Average of layers 8–9 |
| Bottom Temperature | Average of layers 0–1 |
| Average Temperature | Mean of all 10 layers |
