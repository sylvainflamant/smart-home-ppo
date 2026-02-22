# Changelog

All notable changes to this project will be documented in this file.

## [2.0] - 2026-02-21

### Added
- **Day-Replay Algorithm with Cold Shower Prioritization:**
  - Replay days with cold events exactly N times (or 2N for cold showers)
  - Cold shower events receive 2× replay count due to higher comfort priority
  - Full snapshot save/restore at day boundaries for deterministic replays
  - Replay histogram tracking and metrics reporting

- **Worst Shortfall Trace Capture:**
  - 32-deep circular buffers capture past 24 hours of key metrics
  - Trigger: washer cold start with shortfall > 2°C exceeding previous worst
  - Captured metrics: top temp, heating, showers, appliance events, hour/vacation
  - 5-panel trace plot generated at end of training showing worst-case scenario

- **Non-Smart Tank State Snapshots:**
  - Non-smart tank now maintains snapshots during day-replay mode
  - Ensures fair comparison with smart tank during replays
  - Tank state restored at start of each replay pass

- **Shower Cooldown Extension:**
  - Increased second shower cooldown from 4 hours to 6 hours
  - First shower of day has no cooldown restriction

### Changed
- Improved training efficiency with targeted replay on high-priority cold events
- Enhanced evaluation with worst-case scenario visualization

### Technical
- `cold_shower_today` flag tracks shower-specific cold events
- `_effective_n_repeats` computed dynamically based on event type
- Circular buffers updated every first-pass step during evaluation
- Non-smart tank snapshot mechanism mirrors smart tank design

## [1.12] - 2026-02-10

### Changed
- **Temperature Thresholds (Progressive Tightening):**
  - Daytime optimal: 54°C → 52°C
  - Nighttime optimal: 44°C → 42°C
  - Overheating penalty threshold: 80°C → 60°C
  - Graduated safety rule: 95/90/85°C → 75/70/65°C
  - Intra-substep safety check: 95°C → 75°C

- **Efficiency Reward Logic:**
  - Penalty exponent: 2.0 → 1.5 (less aggressive)
  - Changed from subtraction to addition (`+=`) for combining penalty and goal reward

- **Immediate Appliance Start Reward:**
  - Changed from 3-tier logic to 2-tier quadratic functions
  - Old: `if temp_readiness >= 1.05: +8.0 * temp_readiness` (up to +7.6)
  - New: `if temp_readiness >= 1.0: +10.0 * temp_readiness**2` (up to +14.4 at 1.2)
  - Old: `else: -5.0`
  - New: `else: -10.0 * (1/temp_readiness)**2` (up to -40.0 at 0.5)

- **Peak-to-Offpeak Delay Reward:**
  - Increased from 4.0 to 10.0 to incentivize smart timing

- **Delay Quality Reward - Heating Condition:**
  - Added requirement that `heating_action > 0` for delay temperature reward
  - Prevents rewarding delays when heater isn't actually running

### Added
- Intra-substep safety check during thermal dynamics
- Heating action parameter to delay quality reward calculation
- Model versions V1.23 and V1.24 trained with updated logic

## [1.11] - 2026-02-08

### Changed
- Updated temperature penalty threshold from 74°C to 76°C
- Updated optimal temperature ranges:
  - Daytime: 47-57°C (was 45-55°C)
  - Nighttime: 43-53°C (was 41-51°C)
- Updated cold temperature threshold for appliances from 49°C to 52°C
- Extended appliance cooldown period from 2-6 AM to 2-8 AM

### Added
- New metrics for tracking worst cold temperature difference:
  - Worst shower cold temp diff (smart and non-smart)
  - Worst washer cold temp diff (smart and non-smart)
  - Worst dishwasher cold temp diff (smart and non-smart)

## [1.10] - 2026-02-08

### Changed
- Updated temperature penalty threshold from 70°C to 74°C

## [1.9] - 2026-02-08

### Added
- Appliance water mixing for washer and dishwasher
- Appliance mixing efficiency penalty
- 70°C temperature safety penalty

### Changed
- Updated temperature efficiency ranges:
  - Daytime: 45-55°C
  - Nighttime: 41-51°C (3-6 AM)

## [1.0] - 2026-02-01

### Added
- Initial release with PPO-based water heater control
- 10-layer stratified tank thermal model
- Smart appliance delay control
- Vacation mode with pre-heating
- Time-of-use electricity pricing
- Comprehensive training metrics and reporting
