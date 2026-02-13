"""
Build PowerPoint presentation about the Smart Water Heater RL project.
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# Color palette
DARK_BG = RGBColor(0x1B, 0x1B, 0x2F)
ACCENT_BLUE = RGBColor(0x42, 0xA5, 0xF5)
ACCENT_ORANGE = RGBColor(0xFF, 0xA7, 0x26)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xCC, 0xCC, 0xCC)
DARK_TEXT = RGBColor(0x22, 0x22, 0x22)
SECTION_BG = RGBColor(0xF5, 0xF5, 0xF5)
CARD_BG = RGBColor(0xFF, 0xFF, 0xFF)
HEADER_BLUE = RGBColor(0x0D, 0x47, 0xA1)
SUBTITLE_GRAY = RGBColor(0x66, 0x66, 0x66)

W = prs.slide_width
H = prs.slide_height


def add_dark_bg(slide):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = DARK_BG
    bg.line.fill.background()


def add_light_bg(slide):
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, H)
    bg.fill.solid()
    bg.fill.fore_color.rgb = SECTION_BG
    bg.line.fill.background()
    # Header bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, W, Inches(0.08))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENT_BLUE
    bar.line.fill.background()


def add_title_bar(slide, title_text, subtitle_text=None):
    """Add a colored title bar at the top of a light slide."""
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, Inches(0.08), W, Inches(0.95))
    bar.fill.solid()
    bar.fill.fore_color.rgb = HEADER_BLUE
    bar.line.fill.background()
    tf = bar.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title_text
    p.font.size = Pt(30)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.LEFT
    tf.margin_left = Inches(0.5)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    if subtitle_text:
        sp = tf.add_paragraph()
        sp.text = subtitle_text
        sp.font.size = Pt(16)
        sp.font.color.rgb = RGBColor(0xBB, 0xDE, 0xFB)
        sp.alignment = PP_ALIGN.LEFT


def add_bullet_box(slide, left, top, width, height, items, font_size=16, color=DARK_TEXT, bold_first=False):
    """Add a text box with bullet points."""
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.space_after = Pt(6)
        if bold_first and i == 0:
            p.font.bold = True
    return txBox


def add_card(slide, left, top, width, height, title, items, title_color=HEADER_BLUE):
    """Add a card with rounded rectangle, title, and bullet items."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    card.fill.solid()
    card.fill.fore_color.rgb = CARD_BG
    card.line.color.rgb = RGBColor(0xDD, 0xDD, 0xDD)
    card.line.width = Pt(1)
    card.shadow.inherit = False

    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.2)
    tf.margin_top = Inches(0.15)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = title_color
    p.space_after = Pt(8)

    for item in items:
        p = tf.add_paragraph()
        p.text = f"• {item}"
        p.font.size = Pt(14)
        p.font.color.rgb = DARK_TEXT
        p.space_after = Pt(4)
    return card


# ============================================================
# SLIDE 1: Title Slide
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_dark_bg(slide)

# Accent line
line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(1.5), Inches(2.6), Inches(2), Inches(0.06))
line.fill.solid()
line.fill.fore_color.rgb = ACCENT_BLUE
line.line.fill.background()

txBox = slide.shapes.add_textbox(Inches(1.5), Inches(2.8), Inches(10), Inches(1.5))
tf = txBox.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = "Smart Water Heater Control"
p.font.size = Pt(44)
p.font.bold = True
p.font.color.rgb = WHITE

p2 = tf.add_paragraph()
p2.text = "Using Proximal Policy Optimization (PPO)"
p2.font.size = Pt(28)
p2.font.color.rgb = ACCENT_BLUE
p2.space_before = Pt(8)

p3 = tf.add_paragraph()
p3.text = "Reinforcement Learning for Energy-Efficient Household Hot Water Management"
p3.font.size = Pt(18)
p3.font.color.rgb = LIGHT_GRAY
p3.space_before = Pt(16)

# Footer
txBox2 = slide.shapes.add_textbox(Inches(1.5), Inches(5.8), Inches(10), Inches(0.8))
tf2 = txBox2.text_frame
p = tf2.paragraphs[0]
p.text = "Built with Kiro IDE  •  Claude Sonnet 4.5 & Opus 4.6  •  February 2026"
p.font.size = Pt(14)
p.font.color.rgb = SUBTITLE_GRAY

# ============================================================
# SLIDE 2: Problem Statement
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "The Problem", "Why optimize water heater control?")

# Left column - The Challenge
add_card(slide, Inches(0.5), Inches(1.4), Inches(6), Inches(2.6),
    "Traditional (Non-Smart) System",
    [
        "Simple thermostat: heats when tank drops below fixed threshold (50°C)",
        "No awareness of electricity pricing (peak vs off-peak)",
        "No coordination with household activity patterns",
        "No appliance scheduling — washer and dishwasher start immediately",
        "Wastes energy heating during expensive peak hours (4–9 PM at $0.40/kWh)",
    ],
    title_color=RGBColor(0xC6, 0x28, 0x28))

# Right column - The Goal
add_card(slide, Inches(6.8), Inches(1.4), Inches(6), Inches(2.6),
    "Smart System Goal",
    [
        "Maintain shower comfort for 4 household members",
        "Deliver hot water at optimal temperature for washer (54°C) and dishwasher (49°C)",
        "Minimize electricity cost by shifting heating to off-peak hours ($0.24/kWh)",
        "Intelligently delay appliance starts to avoid peak pricing",
        "Handle vacation periods with pre-return heating",
    ],
    title_color=RGBColor(0x2E, 0x7D, 0x32))

# Bottom - Approach
add_card(slide, Inches(0.5), Inches(4.3), Inches(12.3), Inches(2.8),
    "Approach: Reinforcement Learning with PPO",
    [
        "Agent observes: tank temperatures (10-layer stratified model), time, pricing, household state, appliance status (40-element vector)",
        "Agent decides: heating level (0–4, up to 4000W) + washer delay (0–7h) + dishwasher delay (0–7h)",
        "Agent learns from: a weighted reward function with 7 components (energy, comfort, efficiency, appliances, scheduling, mixing, vacation)",
        "Training: 200-liter tank simulation with realistic thermal dynamics, stochastic household activities, San Jose CA climate",
        "Comparison: every evaluation runs a parallel non-smart baseline tank with identical conditions",
    ],
    title_color=HEADER_BLUE)


# ============================================================
# SLIDE 3: Stochastic Data Generation - Household
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Stochastic Training Data", "Realistic household activity generation")

add_card(slide, Inches(0.5), Inches(1.4), Inches(4), Inches(2.8),
    "🚿 Shower Model (4 Persons)",
    [
        "Each person has unique base temp (39–42°C)",
        "Morning vs evening preference ratios",
        "Seasonal temp adjustments (winter +2°C, summer -1.5°C)",
        "4-hour cooldown, max 2 showers/day",
        "Probability modifiers: weekend ×1.2, didn't shower yesterday ×1.25",
    ])

add_card(slide, Inches(4.7), Inches(1.4), Inches(4), Inches(2.8),
    "🧺 Washer & Dishwasher",
    [
        "Washer: weekday 5–10 PM (20%), weekend 9 AM–10 PM (25%)",
        "Dishwasher: any day 8–11 PM (30%), weekend 1–4 PM (25%)",
        "3-hour cooldown after cycle completion",
        "Previous-day adjustments (ran yesterday → lower prob)",
        "Agent controls delay: 0–7 hours after load",
    ])

add_card(slide, Inches(8.9), Inches(1.4), Inches(3.9), Inches(2.8),
    "🏖️ Vacation Patterns",
    [
        "Summer vacation: 21–28 days (100%)",
        "Christmas break: 50% probability",
        "Thanksgiving, Labor Day, Ski trips",
        "Long weekends: 25% each",
        "No showers/loads during vacation",
    ])

add_card(slide, Inches(0.5), Inches(4.5), Inches(6), Inches(2.6),
    "🌡️ Environmental Conditions (San Jose, CA)",
    [
        "Ambient temp: sinusoidal yearly cycle, 0.5°C to 28°C",
        "Inlet water: 10°C (winter) to 20°C (summer)",
        "Hourly variation: ±5°C daily swing",
        "Electricity: $0.24 off-peak, $0.40 peak (4–9 PM)",
    ])

add_card(slide, Inches(6.8), Inches(4.5), Inches(6), Inches(2.6),
    "📊 Observation Vector (40 elements)",
    [
        "Tank: avg, top, bottom temperatures (3)",
        "Environment: ambient, inlet, season (3)",
        "Time: hour, day of week, day of year, price, vacation (5)",
        "Household: 4 persons × 4 features (16)",
        "Appliances: loaded, hours loaded, running × 2 (6)",
        "History: yesterday's showers + loads (6), hours until return (1)",
    ])

# ============================================================
# SLIDE 4: Shower & Appliance Histograms
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Activity Histograms", "Distribution of household activities across 24 hours (last 1000 training iterations)")

img_path = "opus46_histograms_v22_last1000_20260212_175741.png"
if os.path.exists(img_path):
    slide.shapes.add_picture(img_path, Inches(0.8), Inches(1.3), Inches(11.7), Inches(5.9))


# ============================================================
# SLIDE 5: Thermal Dynamics Model
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Thermal Dynamics Model", "10-layer stratified water tank simulation")

add_card(slide, Inches(0.5), Inches(1.4), Inches(4), Inches(3.0),
    "Tank Parameters",
    [
        "200 liters, 10 layers × 20L each",
        "95% heating efficiency",
        "5 power levels: 0–4000W",
        "10 substeps per hour (6 min each)",
        "Heat loss: ~1–2°C/hour standby",
        "Bottom-mounted heating element",
        "Exponential heat distribution (bottom 25%, top 2%)",
    ])

add_card(slide, Inches(4.7), Inches(1.4), Inches(4), Inches(3.0),
    "Physics per Substep",
    [
        "1. Heating — energy from bottom element",
        "2. Buoyancy — unstable layers mix (rate 2.0/h)",
        "3. Convection — heat transfer currents (rate 1.5/h)",
        "4. Conduction — between adjacent layers (rate 2.0/h)",
        "5. Heat loss — to ambient environment",
        "Water draw: cascade shift + partial mixing",
    ])

add_card(slide, Inches(8.9), Inches(1.4), Inches(3.9), Inches(3.0),
    "Safety Systems",
    [
        "> 75°C: force heating to 0",
        "70–75°C: reduce by 2 levels",
        "65–70°C: reduce by 1 level",
        "Intra-substep check before each heating phase",
        "Prevents thermal runaway",
    ])

add_card(slide, Inches(0.5), Inches(4.7), Inches(12.3), Inches(2.4),
    "Non-Smart Baseline (Parallel Simulation)",
    [
        "Runs alongside the smart agent with identical conditions (same showers, same loads, same weather, same vacations)",
        "Simple threshold controller: heat when tank < 50°C (normal) or < 20°C (vacation). For short vacations < 5 days: 50% chance user forgets to set vacation mode",
        "Heating level based on deficit: ≥28°C → level 4, ≥15°C → level 3, ≥7°C → level 2, ≥0°C → level 1",
        "Provides a fair comparison baseline — same stochastic events, different control strategy",
    ])

# ============================================================
# SLIDE 6: Reward Function Overview
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Reward Function", "7 weighted components driving agent behavior")

# Formula box
formula_box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE,
    Inches(0.5), Inches(1.4), Inches(12.3), Inches(1.0))
formula_box.fill.solid()
formula_box.fill.fore_color.rgb = RGBColor(0xE3, 0xF2, 0xFD)
formula_box.line.color.rgb = ACCENT_BLUE
formula_box.line.width = Pt(2)
tf = formula_box.text_frame
tf.word_wrap = True
tf.margin_left = Inches(0.3)
tf.vertical_anchor = MSO_ANCHOR.MIDDLE
p = tf.paragraphs[0]
p.text = "Total = 20.0×Energy + 2.0×Comfort + 1.0×Efficiency + 0.5×Appliances + 0.5×Scheduling + 1.0×Mixing + 2.0×Vacation"
p.font.size = Pt(18)
p.font.bold = True
p.font.color.rgb = HEADER_BLUE
p.alignment = PP_ALIGN.CENTER

# Cards for each component
y = Inches(2.7)
card_h = Inches(2.1)
col_w = Inches(4.0)
gap = Inches(0.15)

add_card(slide, Inches(0.5), y, col_w, card_h,
    "⚡ Energy (20.0×)",
    [
        "Penalizes electricity consumption × current price",
        "Off-peak: $0.24/kWh, Peak: $0.40/kWh",
        "Drives agent to heat during cheap hours",
    ],
    title_color=RGBColor(0xE6, 0x51, 0x00))

add_card(slide, Inches(4.65), y, col_w, card_h,
    "🚿 Comfort (2.0×)",
    [
        "Rewards comfortable showers (+10 × multiplier)",
        "Quadratic penalty for cold showers",
        "Context-aware multiplier (0.1–0.4) based on demand",
    ],
    title_color=RGBColor(0x15, 0x65, 0xC0))

add_card(slide, Inches(8.8), y, col_w, card_h,
    "🌡️ Efficiency (1.0×)",
    [
        "Day target: 53°C, Night target: 43°C",
        "Reward = 20 - |temp - target|",
        "Overheating penalty: -(excess^1.5) × 2.0",
    ],
    title_color=RGBColor(0x2E, 0x7D, 0x32))

y2 = Inches(5.0)
add_card(slide, Inches(0.5), y2, Inches(3.05), card_h,
    "🧺 Appliances (0.5×)",
    [
        "Time-slot scoring for starts",
        "Delay quality + peak avoidance",
        "Staggering + cold start penalties",
    ],
    title_color=RGBColor(0x6A, 0x1B, 0x9A))

add_card(slide, Inches(3.7), y2, Inches(3.05), card_h,
    "📅 Scheduling (0.5×)",
    [
        "Off-peak heating bonus (up to +8)",
        "Peak avoidance bonus (+10)",
        "Morning prep + inactivity scaling",
    ],
    title_color=RGBColor(0x00, 0x69, 0x5C))

add_card(slide, Inches(6.9), y2, Inches(3.05), card_h,
    "🔄 Mixing (1.0×)",
    [
        "Target: 60°C mixing temperature",
        "Penalty scales with cold inlet water",
        "Ensures adequate hot water supply",
    ],
    title_color=RGBColor(0xBF, 0x36, 0x0C))

add_card(slide, Inches(10.1), y2, Inches(2.7), card_h,
    "🏖️ Vacation (2.0×)",
    [
        "3-tier: forced off / forced heat / reward",
        "Pre-return heating to reach 54°C",
        "> 12h: heating off, 6–12h: auto heat",
    ],
    title_color=RGBColor(0x01, 0x57, 0x9B))


# ============================================================
# SLIDE 7: Appliance Scheduling Deep Dive
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Appliance Scheduling Rewards", "Detailed sub-rewards for washer and dishwasher control")

add_card(slide, Inches(0.5), Inches(1.4), Inches(4), Inches(2.5),
    "Time Slot Scoring",
    [
        "Best washer: 10–11 PM (+6.0)",
        "Best dishwasher: 12–1 AM (+8.0)",
        "Peak hours 3–8 PM: -8.0 penalty",
        "Deep sleep 3–5 AM: -6.0 penalty",
        "Off-peak evening: +3.0 bonus",
    ])

add_card(slide, Inches(4.7), Inches(1.4), Inches(4), Inches(2.5),
    "Delay Quality Reward",
    [
        "Evaluated at delay decision time",
        "Immediate start: temp readiness (quadratic, ±40)",
        "Delayed start: time slot score for predicted hour",
        "+3.0 bonus if delay improves time slot",
        "Deadline: frozen delay ≥ 4h → heavy penalty",
    ])

add_card(slide, Inches(8.9), Inches(1.4), Inches(3.9), Inches(2.5),
    "Peak Avoidance",
    [
        "Load transition 9 AM–8 PM window",
        "Predicted start off-peak: +8.0",
        "Predicted start during peak: -8.0",
        "Peak hours: 4–9 PM ($0.40/kWh)",
    ])

add_card(slide, Inches(0.5), Inches(4.2), Inches(4), Inches(2.8),
    "Appliance Staggering",
    [
        "Both loaded: compare predicted start hours",
        "≥ 3h gap: +5.0, same hour: -5.0",
        "Washer-before-dishwasher: +4.0",
        "Simultaneous running: -8.0 penalty",
        "Preserves hot water for second appliance",
    ])

add_card(slide, Inches(4.7), Inches(4.2), Inches(4), Inches(2.8),
    "Temperature Preparation",
    [
        "Rewards maintaining temp before start",
        "Urgency: 1.0 (now) → 0.2 (> 4h)",
        "temp_readiness × urgency × 5.0",
        "Encourages pre-heating before appliance runs",
    ])

add_card(slide, Inches(8.9), Inches(4.2), Inches(3.9), Inches(2.8),
    "Cold Start Penalties",
    [
        "Washer cold (< 54°C): -(deficit²) × 0.2",
        "Dishwasher cold (< 49°C): -(deficit²) × 0.2",
        "Both loaded + cold: -(deficit²) × 0.15",
        "Quadratic scaling = severe for large deficits",
    ])

# ============================================================
# SLIDE 8: Training Metrics
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Training Metrics", "Comprehensive evaluation every 10 iterations (700 simulated days)")

add_card(slide, Inches(0.5), Inches(1.4), Inches(3.0), Inches(2.8),
    "💰 Cost Metrics",
    [
        "Avg electrical cost/day",
        "Off-peak vs peak cost %",
        "Daily cost savings vs baseline",
        "Projected annual savings",
        "Cost comparison: smart vs non-smart",
    ])

add_card(slide, Inches(3.7), Inches(1.4), Inches(3.0), Inches(2.8),
    "🌡️ Temperature",
    [
        "Avg top / bottom tank temp",
        "Avg tank temp (non-vacation)",
        "Min tank temp (vacation)",
        "Heating distribution (levels 0–4)",
        "Per-hour temperature histograms",
    ])

add_card(slide, Inches(6.9), Inches(1.4), Inches(3.0), Inches(2.8),
    "🚿 Shower Comfort",
    [
        "Cold shower percentage",
        "Avg cold temp difference",
        "Worst cold temp difference",
        "Total showers count",
        "Per-person shower histograms",
    ])

add_card(slide, Inches(10.1), Inches(1.4), Inches(2.7), Inches(2.8),
    "🧺 Appliances",
    [
        "Cold start % (washer/dishwasher)",
        "Avg water temp at start",
        "Missed cycle percentage",
        "Optimal timing %",
        "Peak period start %",
    ])

add_card(slide, Inches(0.5), Inches(4.5), Inches(4.0), Inches(2.6),
    "⏱️ Delay & Scheduling",
    [
        "Washer/dishwasher delay action %",
        "Average delay hours",
        "Simultaneous start % (both-loaded days)",
        "Dishwasher-before-washer %",
        "Per-hour start histograms",
    ])

add_card(slide, Inches(4.7), Inches(4.5), Inches(4.0), Inches(2.6),
    "🏖️ Vacation",
    [
        "Vacation occurrences count",
        "Tank temp at vacation start",
        "Tank temp 7h before return",
        "Tank temp at return",
        "Avg heating during pre-heat vs rest",
    ])

add_card(slide, Inches(8.9), Inches(4.5), Inches(3.9), Inches(2.6),
    "📊 Reward Components",
    [
        "Per-step weighted rewards for all 7 categories",
        "Avg reward per episode / per step",
        "Accumulated across report intervals",
        "Short reports (10 iter) + Long reports (50 iter)",
    ])


# ============================================================
# SLIDE 9: Testing Environment
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Testing & Evaluation Environment", "How the agent is evaluated during and after training")

add_card(slide, Inches(0.5), Inches(1.4), Inches(6), Inches(2.6),
    "Evaluation Protocol",
    [
        "Every 10 iterations: comprehensive evaluation over 10 episodes (70 simulated days)",
        "No environment reset between evaluations — continuous time progression",
        "Parallel non-smart baseline tank runs with identical stochastic events",
        "Metrics accumulated across report interval, then averaged (except worst = max)",
        "Short report every 10 iterations, long report every 50 iterations",
    ])

add_card(slide, Inches(6.8), Inches(1.4), Inches(6), Inches(2.6),
    "Training Configuration",
    [
        "Algorithm: PPO (Proximal Policy Optimization) via Stable-Baselines3",
        "168 steps per iteration (1 week = 7 days × 24 hours)",
        "Learning rate: 0.0003 with warm-up scheduler",
        "  → Iter 0–99: LR/10, 100–199: ramp to LR×2, 200–299: ramp down to LR, 300+: constant",
        "Action space: MultiDiscrete [5, 8, 8] — heating × washer delay × dishwasher delay",
    ])

add_card(slide, Inches(0.5), Inches(4.3), Inches(6), Inches(2.8),
    "Continuous Simulation",
    [
        "Time progresses continuously across episodes and evaluations",
        "Appliance states preserved across episode boundaries",
        "Vacation schedules persist for the entire simulated year",
        "Day of year, weather, and inlet temperature follow realistic yearly cycles",
        "A typical training runs over 25 to 100 years of synthetic data, for 2 to 10 hours on a 7-year-old laptop",
    ])

add_card(slide, Inches(6.8), Inches(4.3), Inches(6), Inches(2.8),
    "CSV Data Collection",
    [
        "340 columns per row: scalar metrics + 24-hour histograms",
        "Per-hour data: showers (4 persons), washer/dishwasher loads & starts",
        "Per-hour data: top tank temperature, heating action level",
        "All histogram data is raw counts — normalized at analysis time",
        "Enables post-training visualization and trend analysis",
    ])

# ============================================================
# SLIDE 10: Documentation
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Documentation", "Created and maintained by Kiro with Claude Sonnet 4.5 and Opus 4.6")

add_card(slide, Inches(0.5), Inches(1.4), Inches(4), Inches(5.5),
    "📄 rewards_and_penalties.md",
    [
        "Complete reward function specification",
        "All 7 weighted components with formulas",
        "Energy cost tables by heating level",
        "Comfort: quadratic penalty curves",
        "Efficiency: day/night temperature targets",
        "Appliance scheduling: 8 sub-rewards",
        "Time slot scoring tables",
        "Peak avoidance rules",
        "Vacation 3-tier system",
        "Kept in sync with code changes",
    ])

add_card(slide, Inches(4.7), Inches(1.4), Inches(4), Inches(5.5),
    "📄 stochastic_training_data.md",
    [
        "Household configuration (4 persons)",
        "Shower probability model by time of day",
        "Seasonal temperature adjustments",
        "Washer/dishwasher load generation rules",
        "Probability tables by day type and time",
        "Vacation generation (7 types with probabilities)",
        "Environmental conditions (San Jose, CA)",
        "Electricity pricing schedule",
        "40-element observation vector breakdown",
    ])

add_card(slide, Inches(8.9), Inches(1.4), Inches(3.9), Inches(5.5),
    "📄 thermal_dynamics.md",
    [
        "10-layer stratified tank model",
        "Heating distribution (exponential decay)",
        "Physics: buoyancy, convection, conduction",
        "Heat loss calculations",
        "Water draw cascade mechanics",
        "Safety systems (graduated)",
        "Non-smart baseline specification",
        "Temperature measurement points",
    ])


# ============================================================
# SLIDE 11: Training Evolution Results
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_light_bg(slide)
add_title_bar(slide, "Training Evolution", "Key metrics over 1000 iterations of training")

img_path = "opus46_evolution_5000iter_20260212_222025.png"
if os.path.exists(img_path):
    slide.shapes.add_picture(img_path, Inches(0.8), Inches(1.3), Inches(11.7), Inches(5.9))

# ============================================================
# SLIDE 12: Conclusion & Future Work
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_dark_bg(slide)

# Accent line
line = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.6), Inches(2), Inches(0.06))
line.fill.solid()
line.fill.fore_color.rgb = ACCENT_BLUE
line.line.fill.background()

txBox = slide.shapes.add_textbox(Inches(0.8), Inches(0.75), Inches(10), Inches(0.7))
tf = txBox.text_frame
p = tf.paragraphs[0]
p.text = "Conclusion & Future Work"
p.font.size = Pt(34)
p.font.bold = True
p.font.color.rgb = WHITE

card_w = Inches(3.0)
card_h = Inches(5.2)
card_y = Inches(1.7)
card_bg = RGBColor(0x24, 0x24, 0x3E)

def add_conclusion_card(slide, x, y, w, h, title, title_color, items):
    """Helper for conclusion slide cards."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, y, w, h)
    card.fill.solid()
    card.fill.fore_color.rgb = card_bg
    card.line.color.rgb = title_color
    card.line.width = Pt(1.5)
    tf = card.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.2)
    tf.margin_right = Inches(0.15)
    tf.margin_top = Inches(0.15)
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(17)
    p.font.bold = True
    p.font.color.rgb = title_color
    p.space_after = Pt(10)
    for text, is_sub in items:
        p = tf.add_paragraph()
        if is_sub:
            p.text = f"  ▸ {text}"
            p.font.size = Pt(10)
            p.font.italic = True
        else:
            p.text = f"• {text}"
            p.font.size = Pt(11)
        p.font.color.rgb = LIGHT_GRAY
        p.space_after = Pt(5)
    return card

# --- Card 1: Model Architecture ---
add_conclusion_card(slide, Inches(0.4), card_y, card_w, card_h,
    "⚙️  Current Model", ACCENT_BLUE, [
    ("Compact observation space (40 inputs) and action space (21 outputs across 3 heads): standard PPO with FC layers is sufficient.", False),
    ("5 hidden layers [512, 256, 128, 64, 32] for both policy and value networks.", False),
    ("~391,000 float32 parameters, 5–6 MB memory.", False),
    ("Trained in 2–10 hours on a 7-year-old laptop over 25–100 years of synthetic data.", False),
])

# --- Card 2: Transformer-Based Future ---
add_conclusion_card(slide, Inches(3.55), card_y, card_w, card_h,
    "🔮  Transformer PPO", ACCENT_ORANGE, [
    ("Predicting heating needs benefits from knowledge of past events, not just static statistics.", False),
    ("Did everyone shower by 9 AM?", True),
    ("Was a full wash done last night?", True),
    ("Current workaround: past info fed back as static inputs (\"didn't shower yesterday\", etc.).", False),
    ("A transformer-based PPO would learn temporal dependencies natively, at the cost of a larger model and longer training.", False),
])

# --- Card 3: Reward Engineering ---
add_conclusion_card(slide, Inches(6.7), card_y, card_w, card_h,
    "🎯  Reward Engineering", RGBColor(0x66, 0xBB, 0x6A), [
    ("The largest effort lies in reward design and balancing the weight of each component.", False),
    ("A promising untried approach: multi-phase curriculum training (as in AI robotics):", False),
    ("Phase 1: train skills individually in round-robin (energy, comfort, scheduling).", True),
    ("Phase 2: combine all rewards, fine-tune the multi-skill agent.", True),
    ("Could accelerate convergence and reduce sensitivity to initial weight tuning.", False),
])

# --- Card 4: User Feedback & One-Shot Learning ---
add_conclusion_card(slide, Inches(9.85), card_y, card_w, card_h,
    "🗣️  User Feedback", RGBColor(0xEF, 0x53, 0x50), [
    ("So far, all RL is based on sensor data. But in the real world, a user saying \"my shower was cold!\" must trigger an immediate behavioral change.", False),
    ("Standard PPO cannot react to a single event — gradual gradient updates would barely move the needle.", False),
    ("Proposed hybrid approach:", False),
    ("Immediate: rule-based override bumps heating setpoint for 24–48h.", True),
    ("Short-term: inject complaint as heavily-weighted negative reward, fine-tune for a few hundred steps.", True),
    ("Long-term: model naturally adapts through continued online learning.", True),
    ("Two timescales are needed: instant reaction (rules) + gradual policy update (RL).", False),
])


# ============================================================
# Save
# ============================================================
output_path = "Smart_Water_Heater_RL_Presentation.pptx"
prs.save(output_path)
print(f"Saved: {output_path}")
