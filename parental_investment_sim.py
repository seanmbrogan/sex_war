import math
import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Slider, Button

# --- Hardware ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Running on: {device}")

# --- Fixed Constants ---
BASE_POP = 40_000
MIN_POP = 50
MAX_POP = 120_000
GRID_H = 32
GRID_W = 32
N_CELLS = GRID_H * GRID_W
HIST_BINS = 25
TIMER_INTERVAL_MS = 65  # ~15.4 FPS -> 15 frames/gen ≈ 1 generation/second

BUDGET = 100.0
MAX_INVEST = 30.0
STEEPNESS = 8.0
BLUFF_COST = 4.0        # Small energy cost for males to put on a fake display
SKEPTIC_COST = 8.0      # Energy cost for females to spend time vetting males
CHOOSINESS_COST = 5.0   # Search/time cost for females to be picky
MOVE_COST = 1.5         # Small energy cost when dispersing across cells

# --- Simulation State ---
# Genome columns: [0: inv_f, 1: choosiness, 2: inv_m, 3: bluff, 4: skepticism]
# Spatial coords: [0: gx, 1: gy]
state = {
    "running": True,
    "extinct": False,
    "seasons": False,
    "gen": 0,
    "frame_accum": 0,
    "pop": None,
    "coords": None,
    "patch_quality": None,
    "n_pop": BASE_POP,
    "last_inv_m": np.zeros(10),
    "last_inv_f": np.zeros(10),
    "last_choose": np.zeros(10),
    "last_skept": np.zeros(10),
    "grid_inv_m": np.zeros((GRID_H, GRID_W)),
    "pct_f_repro": 0.0,
    "pct_m_repro": 0.0,
    "epp_rate": 0.0,
    "history": {
        "gen": [], "inv_f": [], "choosiness": [], "inv_m": [],
        "bluff": [], "skepticism": [], "survival": [], "epp": [], "pop_size": []
    },
}


def make_patch_quality():
    yy, xx = torch.meshgrid(
        torch.linspace(0, 2 * math.pi, GRID_H, device=device),
        torch.linspace(0, 2 * math.pi, GRID_W, device=device),
        indexing="ij",
    )
    q = 0.85 + 0.25 * torch.sin(xx) * torch.cos(yy) + 0.10 * torch.cos(2 * xx + yy)
    return q.clamp(0.45, 1.35)


def reset_population(scale=1.0):
    n0 = max(MIN_POP, int(round(BASE_POP * scale)))
    state["pop"] = torch.rand((n0, 5), device=device)
    gx = torch.randint(0, GRID_W, (n0,), device=device)
    gy = torch.randint(0, GRID_H, (n0,), device=device)
    state["coords"] = torch.stack([gx, gy], dim=1)
    state["patch_quality"] = make_patch_quality()
    state["gen"] = 0
    state["frame_accum"] = 0
    state["extinct"] = False
    state["n_pop"] = n0
    state["epp_rate"] = 0.0
    state["grid_inv_m"] = np.zeros((GRID_H, GRID_W))
    for k in state["history"]:
        state["history"][k].clear()


reset_population(1.0)

# --- Figure & Dashboard Layout ---
fig = plt.figure(figsize=(16.0, 9.8))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Sex_Simulator.exe — Spatial & Slow-Pace Edition")

gs = GridSpec(
    2, 4, figure=fig,
    height_ratios=[1.15, 1.0],
    width_ratios=[1.15, 1.15, 1.0, 1.0],
    left=0.045, right=0.985, top=0.93, bottom=0.31, wspace=0.28, hspace=0.36
)

ax_main    = fig.add_subplot(gs[0, :2])
ax_scatter = fig.add_subplot(gs[0, 2])
ax_grid    = fig.add_subplot(gs[0, 3])
ax_hist    = fig.add_subplot(gs[1, :2])
ax_pop_epp = fig.add_subplot(gs[1, 2])
ax_ineq    = fig.add_subplot(gs[1, 3])

# 1. Main Time Series
l_inv_f,  = ax_main.plot([], [], label="Female Investment", color="#1f77b4", linewidth=2)
l_choose, = ax_main.plot([], [], label="Female Choosiness", color="#ff7f0e", linewidth=1.8, linestyle="--")
l_inv_m,  = ax_main.plot([], [], label="Male Investment",   color="#2ca02c", linewidth=2)
l_bluff,  = ax_main.plot([], [], label="Male Bluffing",     color="#9467bd", linewidth=1.6, linestyle=":")
l_skept,  = ax_main.plot([], [], label="Female Skepticism", color="#8c564b", linewidth=1.6, linestyle="-.")
l_surv,   = ax_main.plot([], [], label="Avg Baby Survival", color="#d62728", linewidth=1.5, alpha=0.55)
l_epp,    = ax_main.plot([], [], label="Cuckoldry / EPP",   color="#e377c2", linewidth=1.6, linestyle="-", alpha=0.85)

ax_main.set_xlim(0, 100)
ax_main.set_ylim(0, 1.05)
ax_main.set_xlabel("Generation")
ax_main.set_ylabel("Score / Rate (0–1)")
leg = ax_main.legend(loc="upper right", ncol=2, fontsize=8.0, frameon=True)
ax_main.grid(alpha=0.25)

# 2. 2D Trait Scatter: Female Choosiness vs. Skepticism
sc_traits = ax_scatter.scatter([], [], s=6, alpha=0.35, c="#b55d60", edgecolors="none")
ax_scatter.set_xlim(0, 1)
ax_scatter.set_ylim(0, 1)
ax_scatter.set_title("Female Choosiness vs. Skepticism", fontsize=10)
ax_scatter.set_xlabel("Choosiness (Picky Threshold)")
ax_scatter.set_ylabel("Skepticism (Bluff Detection)")
ax_scatter.grid(alpha=0.25)

# 3. Spatial Grid Visualization (Mean Male Investment per Patch)
grid_img = ax_grid.imshow(
    state["grid_inv_m"], origin="lower", cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto"
)
cbar_grid = fig.colorbar(grid_img, ax=ax_grid, fraction=0.046, pad=0.03)
cbar_grid.ax.tick_params(labelsize=7.5)
ax_grid.set_title("Spatial Grid: Mean Male Inv.", fontsize=10)
ax_grid.set_xlabel("Grid X")
ax_grid.set_ylabel("Grid Y")

# 4. Persistent Live Histogram (No cla() per frame)
bin_edges = np.linspace(0.0, 1.0, HIST_BINS + 1)
bin_width = bin_edges[1] - bin_edges[0]
hist_bars_m = ax_hist.bar(bin_edges[:-1], np.zeros(HIST_BINS), width=bin_width, align="edge",
                          alpha=0.55, color="#2ca02c", label="Males")
hist_bars_f = ax_hist.bar(bin_edges[:-1], np.zeros(HIST_BINS), width=bin_width, align="edge",
                          alpha=0.45, color="#1f77b4", label="Females")
ax_hist.set_title("Live Population Spread (Watch for Dad vs. Cad Splits)", fontsize=10)
ax_hist.set_xlim(0, 1)
ax_hist.set_ylim(0, 1000)
ax_hist.set_xlabel("Investment Level (0 = None, 1 = Max)")
ax_hist.set_ylabel("Agents")
hist_leg = ax_hist.legend(loc="upper right", fontsize=8)
ax_hist.grid(alpha=0.25)

# 5. Population Size vs Carrying Capacity & EPP
l_pop_norm, = ax_pop_epp.plot([], [], label="Pop / K Ratio", color="#17becf", linewidth=1.8)
l_epp_sub,  = ax_pop_epp.plot([], [], label="EPP Rate",      color="#e377c2", linewidth=1.6, linestyle="--")
l_k_ceil = ax_pop_epp.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, label="K Ceiling (1.0)")
ax_pop_epp.set_xlim(0, 100)
ax_pop_epp.set_ylim(0, 1.5)
ax_pop_epp.set_title("Crowding (N/K) & EPP Rate", fontsize=10)
ax_pop_epp.set_xlabel("Generation")
ax_pop_epp.set_ylabel("Ratio / Rate")
pop_epp_leg = ax_pop_epp.legend(loc="upper right", fontsize=7.5, frameon=True)
ax_pop_epp.grid(alpha=0.25)

# 6. Reproductive Inequality Bar
bars_ineq = ax_ineq.bar(["Females", "Males"], [0, 0], color=["#1f77b4", "#2ca02c"], width=0.5)
ax_ineq.set_ylim(0, 105)
ax_ineq.set_title("% Who Actually Reproduce", fontsize=10)
ax_ineq.set_ylabel("% of Sex")
ax_ineq.grid(axis="y", alpha=0.25)
bar_texts = [
    ax_ineq.text(0, 2, "0%", ha="center", va="bottom", fontweight="bold", fontsize=8.5),
    ax_ineq.text(1, 2, "0%", ha="center", va="bottom", fontweight="bold", fontsize=8.5),
]

# --- Sliders (2 Symmetric Columns of 6) ---
ax_harsh  = plt.axes([0.125, 0.232, 0.33, 0.018])
ax_cost_f = plt.axes([0.125, 0.204, 0.33, 0.018])
ax_cost_m = plt.axes([0.125, 0.176, 0.33, 0.018])
ax_mut    = plt.axes([0.125, 0.148, 0.33, 0.018])
ax_cap    = plt.axes([0.125, 0.120, 0.33, 0.018])
ax_scale  = plt.axes([0.125, 0.092, 0.33, 0.018])

ax_enc    = plt.axes([0.625, 0.232, 0.33, 0.018])
ax_pcert  = plt.axes([0.625, 0.204, 0.33, 0.018])
ax_sratio = plt.axes([0.625, 0.176, 0.33, 0.018])
ax_meff   = plt.axes([0.625, 0.148, 0.33, 0.018])
ax_disp   = plt.axes([0.625, 0.120, 0.33, 0.018])
ax_fpg    = plt.axes([0.625, 0.092, 0.33, 0.018])

s_harsh  = Slider(ax_harsh,  "Harshness",         0.30,  1.80,   valinit=0.85,   valstep=0.01)
s_cost_f = Slider(ax_cost_f, "Female Base Cost",  1.0,   30.0,   valinit=15.0,   valstep=0.5)
s_cost_m = Slider(ax_cost_m, "Male Base Cost",    1.0,   30.0,   valinit=1.0,    valstep=0.5)
s_mut    = Slider(ax_mut,    "Mutation Rate",     0.002, 0.08,   valinit=0.02,   valstep=0.002)
s_cap    = Slider(ax_cap,    "Carrying Cap (K)", 5000,  80000,  valinit=40000,  valstep=1000)
s_scale  = Slider(ax_scale,  "Pop Scale",         0.10,  2.00,   valinit=1.00,   valstep=0.05)

s_enc    = Slider(ax_enc,    "Dating Pool",       1,     40,     valinit=10,     valstep=1)
s_pcert  = Slider(ax_pcert,  "Paternity Cert.",   0.0,   1.0,    valinit=1.0,    valstep=0.02)
s_sratio = Slider(ax_sratio, "Male % Ratio",      0.20,  0.80,   valinit=0.50,   valstep=0.02)
s_meff   = Slider(ax_meff,   "Male Care Eff.",    0.0,   1.20,   valinit=0.40,   valstep=0.05)
s_disp   = Slider(ax_disp,   "Grid Dispersal",    0,     5,      valinit=1,      valstep=1)
s_fpg    = Slider(ax_fpg,    "Frames / Gen",      5,     30,     valinit=15,     valstep=1)


def on_scale_change(val):
    """Immediately resample the active population up or down without resetting traits."""
    if state["extinct"] or state["pop"] is None:
        return
    target_n = max(MIN_POP, min(MAX_POP, int(round(s_cap.val * val))))
    cur_n = state["pop"].shape[0]
    if target_n == cur_n:
        return
    if target_n < cur_n:
        idx = torch.randperm(cur_n, device=device)[:target_n]
    else:
        idx = torch.randint(0, cur_n, (target_n,), device=device)
    state["pop"] = state["pop"][idx]
    state["coords"] = state["coords"][idx]
    state["n_pop"] = target_n


s_scale.on_changed(on_scale_change)

# --- Buttons ---
ax_toggle  = plt.axes([0.22, 0.018, 0.14, 0.042])
ax_restart = plt.axes([0.39, 0.018, 0.14, 0.042])
ax_season  = plt.axes([0.56, 0.018, 0.20, 0.042])

btn_toggle  = Button(ax_toggle,  "Pause")
btn_restart = Button(ax_restart, "Restart")
btn_season  = Button(ax_season,  "Seasons: OFF")


def on_toggle(event):
    if state["extinct"]:
        return
    state["running"] = not state["running"]
    btn_toggle.label.set_text("Pause" if state["running"] else "Start")


def on_restart(event):
    reset_population(s_scale.val)
    state["running"] = True
    btn_toggle.label.set_text("Pause")
    ax_main.set_xlim(0, 100)
    ax_pop_epp.set_xlim(0, 100)


def on_season(event):
    state["seasons"] = not state["seasons"]
    btn_season.label.set_text("Seasons: ON" if state["seasons"] else "Seasons: OFF")


btn_toggle.on_clicked(on_toggle)
btn_restart.on_clicked(on_restart)
btn_season.on_clicked(on_season)

# --- Comprehensive Plain-English Tooltips (Every Element) ---
WIDGET_TOOLTIPS = {
    ax_harsh:  "HARSHNESS: How hard it is to keep a baby alive.\nLow (< 1.0): 1 parent is enough. High (> 1.2): Needs BOTH parents.",
    ax_cost_f: "FEMALE BASE COST: Energy spent just to get pregnant & recover.\nHigher = fewer babies possible, so females invest more per baby.",
    ax_cost_m: "MALE BASE COST: Energy spent just to mate.\nLow = males can chase lots of mates. Crank up to flip the sexes!",
    ax_mut:    "MUTATION RATE: How much kids randomly differ from parents.\nHigher = faster, noisier evolution.",
    ax_cap: (
        "CARRYING CAPACITY (K): Ecological population ceiling.\n"
        "• When N > K, crowding raises effective harshness and slows survival.\n"
        "• When N < K, crowding pressure eases so the population can recover."
    ),
    ax_scale: (
        "POP SCALE (Performance Multiplier): Rescales active agent count\n"
        "without changing biological density (N/K) or evolutionary dynamics.\n"
        "• Lower (e.g., 0.25x–0.50x) = faster steps & smoother FPS.\n"
        "• Higher (e.g., 1.50x–2.00x) = finer genetic resolution."
    ),
    ax_enc:    "DATING POOL: How many nearby males a female inspects per season.\nLow = picky females stay single. High = females can demand the best.",
    ax_pcert: (
        "PATERNITY CERTAINTY: Chance the social dad is the biological father.\n"
        "• 1.0 = every social partner is the genetic father (0% EPP).\n"
        "• < 1.0 = extra-pair paternity (cuckoldry) can occur, which can\n"
        "  undermine male investment since dads may raise someone else's kids."
    ),
    ax_sratio: "MALE % RATIO: % of the population that is male.\nWhichever sex is rarer gets all the bargaining power.",
    ax_meff: (
        "MALE CARE EFFICIENCY: How useful a dad's help actually is.\n"
        "• 0.4 (Mammals): Moms have milk/gestation, so dad's help is less efficient.\n"
        "• 1.0 (Birds): Both parents can feed chicks equally well."
    ),
    ax_disp: (
        "GRID DISPERSAL: Max grid cells an agent steps horizontally & vertically\n"
        "each generation (costs a small amount of energy when moving).\n"
        "• 0 = stay in current patch (strong local neighborhoods).\n"
        "• Higher (e.g., 3–5) = faster mixing across patches."
    ),
    ax_fpg: (
        "FRAMES / GEN: How many UI frames pass before advancing 1 generation.\n"
        "• Default 15 (~1 gen/sec) gives slow, readable evolution & high FPS.\n"
        "• Higher (up to 30) = even slower pacing; lower (5) = faster pacing."
    ),
    ax_toggle: "PAUSE / START: Freeze or resume generational simulation.",
    ax_restart:"RESTART: Reset population, grid, and history back to Generation 0.",
    ax_season: "SEASONAL SHOCKS: Automatically swings Harshness up & down\nlike feast-and-famine eras to test if evolution can keep up.",
    ax_main: (
        "MAIN EVOLUTIONARY TIME SERIES\n"
        "• Tracks mean trait scores (0–1), baby survival, and cuckoldry (EPP)\n"
        "  across generations. Hover over any legend item for details."
    ),
    ax_scatter: (
        "2D TRAIT SCATTER (Choosiness vs. Skepticism)\n"
        "• Each dot is a sampled female in trait space:\n"
        "  X-axis = Choosiness (minimum investment demanded from a male).\n"
        "  Y-axis = Skepticism (chance of catching male bluffers)."
    ),
    ax_grid: (
        "SPATIAL GRID (Mean Male Investment)\n"
        "• 32x32 spatial patches with varying resource quality; courtship\n"
        "  happens locally first, and babies settle near their mother.\n"
        "• Brighter/warmer cells = higher average male investment locally."
    ),
    cbar_grid.ax: (
        "COLORBAR SCALE (Mean Male Investment)\n"
        "• Maps patch color to average male parental care (0.0 = none, 1.0 = max)."
    ),
    ax_pop_epp: (
        "CROWDING (N/K) & EXTRA-PAIR PATERNITY (EPP)\n"
        "• Pop / K Ratio (cyan): Ecological crowding relative to K.\n"
        "• EPP Rate (pink dashed): % of offspring sired by a male other\n"
        "  than the social mate."
    ),
    ax_hist: (
        "LIVE POPULATION SPREAD (Dad vs. Cad Detector)\n"
        "• Green bars = Males, Blue bars = Females.\n"
        "• Left (0.0) = zero investment ('Cads'); Right (1.0) = max ('Dads')."
    ),
    ax_ineq:   "REPRODUCTIVE INEQUALITY: % of each sex that actually has kids.\nUsually ~90% of females reproduce, while a small % of males win big.",
}

LEGEND_TOOLTIPS = {
    "Female Investment": "FEMALE INVESTMENT: Extra energy moms put into each baby.",
    "Female Choosiness": "FEMALE CHOOSINESS: Minimum investment a female demands from a male.",
    "Male Investment":   "MALE INVESTMENT: How much dads actually stick around to help.",
    "Male Bluffing":     "MALE BLUFFING: Faking high investment during courtship, then ditching.",
    "Female Skepticism": "FEMALE SKEPTICISM: Spending energy to vet males and catch bluffers.",
    "Avg Baby Survival": "AVG BABY SURVIVAL: % of babies that survive to adulthood.",
    "Cuckoldry / EPP":   "CUCKOLDRY / EPP RATE: Fraction of offspring whose biological father differs from the social father.",
    "Pop / K Ratio":     "POP / K RATIO: Ecological population relative to Carrying Capacity (K).",
    "EPP Rate":          "EPP RATE: Fraction of offspring sired outside the social pair.",
    "K Ceiling (1.0)":   "K CEILING (1.0): Line where ecological density equals Carrying Capacity (K).",
    "Males":             "MALES HISTOGRAM BARS: Distribution of male investment (0 = Cad, 1 = Devoted Dad).",
    "Females":           "FEMALES HISTOGRAM BARS: Distribution of female parental investment per offspring.",
}

ARTIST_TOOLTIPS = {
    bars_ineq[0]:  "FEMALE REPRODUCTIVE SHARE: Percentage of females who produced >= 1 offspring in the last step.",
    bars_ineq[1]:  "MALE REPRODUCTIVE SHARE: Percentage of males who biologically sired >= 1 offspring in the last step.",
    bar_texts[0]:  "FEMALE REPRODUCTIVE SHARE (%): Exact percentage of females reproducing.",
    bar_texts[1]:  "MALE REPRODUCTIVE SHARE (%): Exact percentage of males reproducing.",
    sc_traits:    "FEMALE TRAIT DOTS: Sampled females plotted by Choosiness (X) and Skepticism (Y).",
    grid_img:     "SPATIAL PATCH HEATMAP: Average male investment per 32x32 grid cell.",
    l_inv_f:      "FEMALE INVESTMENT LINE: Mean female investment over generations.",
    l_choose:     "FEMALE CHOOSINESS LINE: Mean female mating threshold over generations.",
    l_inv_m:      "MALE INVESTMENT LINE: Mean male parental investment over generations.",
    l_bluff:      "MALE BLUFFING LINE: Mean male courtship bluffing over generations.",
    l_skept:      "FEMALE SKEPTICISM LINE: Mean female bluff-detection effort over generations.",
    l_surv:       "AVG BABY SURVIVAL LINE: Average offspring survival probability among mated pairs.",
    l_epp:        "CUCKOLDRY / EPP LINE: Fraction of offspring sired by an extra-pair male.",
    l_pop_norm:   "POP / K RATIO LINE: Current population size divided by Carrying Capacity (K).",
    l_epp_sub:    "EPP RATE LINE: Fraction of offspring sired outside the social pair.",
    l_k_ceil:     "K CEILING REFERENCE LINE: marks N == K (ratio = 1.0).",
}

for b_m, b_f in zip(hist_bars_m, hist_bars_f):
    ARTIST_TOOLTIPS[b_m] = "MALE INVESTMENT BIN: Number of males in this investment bracket (0 = Cad, 1 = Dad)."
    ARTIST_TOOLTIPS[b_f] = "FEMALE INVESTMENT BIN: Number of females in this parental investment bracket."

tooltip = fig.text(
    0.5, 0.5, "", fontsize=8.8, color="#111111", zorder=100, visible=False,
    bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFDE7", edgecolor="#444444", alpha=0.96),
)


def on_hover(event):
    msg = None

    # 1. Check legend items first
    for legend_obj in (leg, pop_epp_leg, hist_leg):
        if legend_obj is not None:
            for text_obj, handle_obj in zip(legend_obj.get_texts(), legend_obj.legend_handles):
                if text_obj.contains(event)[0] or handle_obj.contains(event)[0]:
                    msg = LEGEND_TOOLTIPS.get(text_obj.get_text())
                    break
        if msg is not None:
            break

    # 2. Check specific artists (bars, text labels, lines, scatter, image)
    if msg is None:
        for artist, tip_text in ARTIST_TOOLTIPS.items():
            try:
                hit, _ = artist.contains(event)
                if hit:
                    msg = tip_text
                    break
            except Exception:
                pass

    # 3. Fallback to axes / slider / button region
    if msg is None:
        msg = WIDGET_TOOLTIPS.get(event.inaxes)

    if msg:
        fig_w, fig_h = fig.get_size_inches() * fig.dpi
        x, y = event.x / fig_w, event.y / fig_h
        ha = "right" if x > 0.55 else "left"
        va = "top" if y > 0.65 else "bottom"
        tooltip.set_text(msg)
        tooltip.set_position((
            x + (-0.015 if ha == "right" else 0.015),
            y + (-0.025 if va == "top" else 0.025),
        ))
        tooltip.set_ha(ha)
        tooltip.set_va(va)
        tooltip.set_visible(True)
        fig.canvas.draw_idle()
    elif tooltip.get_visible():
        tooltip.set_visible(False)
        fig.canvas.draw_idle()


fig.canvas.mpl_connect("motion_notify_event", on_hover)


def sample_local_candidates_vectorized(female_coords, male_coords, male_probs, encounters):
    """
    Fully vectorized local candidate sampling (zero Python loops over cells).
    Sorts males by cell ID, computes per-cell cumulative probabilities on device,
    and uses torch.searchsorted to draw local candidates in one batched pass.
    """
    n_f = female_coords.shape[0]
    n_m = male_coords.shape[0]

    f_cell = female_coords[:, 1] * GRID_W + female_coords[:, 0]
    m_cell = male_coords[:, 1] * GRID_W + male_coords[:, 0]

    sorted_m_order = torch.argsort(m_cell)
    sorted_m_cells = m_cell[sorted_m_order]
    sorted_m_probs = male_probs[sorted_m_order]

    cell_counts = torch.bincount(sorted_m_cells, minlength=N_CELLS)
    cell_ends = torch.cumsum(cell_counts, dim=0)
    cell_starts = cell_ends - cell_counts

    prefix_probs = torch.cumsum(sorted_m_probs, dim=0)
    prefix_padded = torch.cat([torch.zeros(1, device=device, dtype=prefix_probs.dtype), prefix_probs])

    cell_mass = prefix_padded[cell_ends] - prefix_padded[cell_starts]

    f_starts = cell_starts[f_cell].unsqueeze(1)
    f_ends = cell_ends[f_cell].unsqueeze(1)
    f_base_prob = prefix_padded[f_starts]
    f_mass = cell_mass[f_cell].unsqueeze(1)

    u = torch.rand((n_f, encounters), device=device) * f_mass + f_base_prob
    local_pos = torch.searchsorted(prefix_probs, u).clamp(min=0, max=n_m - 1)
    local_pos = torch.maximum(local_pos, f_starts)
    local_pos = torch.minimum(local_pos, torch.clamp(f_ends - 1, min=0))
    local_candidates = sorted_m_order[local_pos]

    has_local = (cell_counts[f_cell] > 0).unsqueeze(1)
    if not has_local.all():
        fallback = torch.multinomial(male_probs, num_samples=n_f * encounters, replacement=True).view(n_f, encounters)
        return torch.where(has_local, local_candidates, fallback)

    return local_candidates


# --- Single Generation Step ---
def step_generation():
    pop = state["pop"]
    coords = state["coords"]
    n_pop = pop.shape[0]
    scale = s_scale.val

    n_males = max(1, min(n_pop - 1, int(n_pop * s_sratio.val)))
    n_females = n_pop - n_males

    disp = int(s_disp.val)
    moved_mask = torch.zeros(n_pop, dtype=torch.bool, device=device)
    if disp > 0:
        dx = torch.randint(-disp, disp + 1, (n_pop,), device=device)
        dy = torch.randint(-disp, disp + 1, (n_pop,), device=device)
        moved_mask = (dx != 0) | (dy != 0)
        coords[:, 0] = (coords[:, 0] + dx).clamp(0, GRID_W - 1)
        coords[:, 1] = (coords[:, 1] + dy).clamp(0, GRID_H - 1)

    females = pop[:n_females]
    males = pop[n_females:]
    f_coords = coords[:n_females]
    m_coords = coords[n_females:]
    f_moved = moved_mask[:n_females]
    m_moved = moved_mask[n_females:]

    f_patch = state["patch_quality"][f_coords[:, 1], f_coords[:, 0]]
    m_patch = state["patch_quality"][m_coords[:, 1], m_coords[:, 0]]

    harshness = s_harsh.val
    if state["seasons"]:
        harshness = max(0.3, min(1.8, harshness + 0.35 * math.sin(state["gen"] * 0.08)))

    base_cost_f = s_cost_f.val
    base_cost_m = s_cost_m.val
    mut_std = s_mut.val
    encounters = int(s_enc.val)
    p_cert = s_pcert.val
    m_eff = s_meff.val
    k_cap = float(s_cap.val)
    effective_k = max(float(MIN_POP), k_cap * scale)

    inv_f      = females[:, 0]
    choosiness = females[:, 1]
    skepticism = females[:, 4]

    inv_m = males[:, 2]
    bluff = males[:, 3]

    # 1. Male mating effort
    m_move_cost = torch.where(m_moved, MOVE_COST, 0.0)
    male_effort = (BUDGET * m_patch) / torch.clamp(
        base_cost_m + inv_m * MAX_INVEST + bluff * BLUFF_COST + m_move_cost, min=1.0
    )
    male_probs = male_effort / male_effort.sum()

    # 2. Vectorized Local Courtship
    candidates = sample_local_candidates_vectorized(f_coords, m_coords, male_probs, encounters)
    cand_inv_m = inv_m[candidates]
    cand_bluff = bluff[candidates]

    advertised = (cand_inv_m + cand_bluff * (1.0 - cand_inv_m)).clamp(0.0, 1.0)
    caught = torch.rand_like(cand_bluff) < (skepticism.unsqueeze(1) * cand_bluff)
    perceived_inv = torch.where(caught, cand_inv_m, advertised)

    acceptable = perceived_inv >= choosiness.unsqueeze(1)
    has_mate = acceptable.any(dim=1)

    first_match = acceptable.int().argmax(dim=1)
    social_fathers = candidates[torch.arange(n_females, device=device), first_match]
    partner_inv_m = inv_m[social_fathers]

    # 3. Offspring quantity, patch quality, and density-dependent survival
    f_move_cost = torch.where(f_moved, MOVE_COST, 0.0)
    n_offspring = (BUDGET * f_patch) / torch.clamp(
        base_cost_f + inv_f * MAX_INVEST + skepticism * SKEPTIC_COST + choosiness * CHOOSINESS_COST + f_move_cost,
        min=1.0,
    )

    crowding_ratio = n_pop / effective_k
    crowding_penalty = max(0.0, crowding_ratio - 1.0) * 0.45
    effective_harshness = harshness + crowding_penalty

    p_survive = torch.sigmoid(STEEPNESS * (inv_f + m_eff * partner_inv_m - effective_harshness))
    pair_fitness = torch.where(has_mate, n_offspring * p_survive, torch.zeros_like(n_offspring))

    total_fit_t = pair_fitness.sum()
    total_fit = total_fit_t.item()
    if total_fit <= 1e-6:
        state["extinct"] = True
        state["running"] = False
        btn_toggle.label.set_text("Extinct")
        return

    next_n = int(round(max(MIN_POP, min(MAX_POP, effective_k * (0.85 + 0.30 * math.tanh(total_fit / max(effective_k * 0.8, 1.0) - 0.5))))))

    # 4. Reproduction & Paternity Certainty (EPP)
    fit_probs = pair_fitness / total_fit_t
    parent_pairs = torch.multinomial(fit_probs, num_samples=next_n, replacement=True)

    mothers = females[parent_pairs]
    mother_coords = f_coords[parent_pairs]
    soc_dad_idx = social_fathers[parent_pairs]

    if p_cert < 1.0:
        cuckold_mask = torch.rand(next_n, device=device) > p_cert
        random_dads = torch.multinomial(male_probs, num_samples=next_n, replacement=True)
        bio_dad_idx = torch.where(cuckold_mask, random_dads, soc_dad_idx)
        epp_t = cuckold_mask.float().mean()
    else:
        bio_dad_idx = soc_dad_idx
        epp_t = torch.tensor(0.0, device=device)

    fathers = males[bio_dad_idx]

    off_dx = torch.randint(-1, 2, (next_n,), device=device)
    off_dy = torch.randint(-1, 2, (next_n,), device=device)
    off_coords = torch.stack([
        (mother_coords[:, 0] + off_dx).clamp(0, GRID_W - 1),
        (mother_coords[:, 1] + off_dy).clamp(0, GRID_H - 1),
    ], dim=1)

    mask = torch.rand_like(mothers) < 0.5
    offspring = torch.where(mask, mothers, fathers)
    offspring = (offspring + torch.randn_like(offspring) * mut_std).clamp(0.0, 1.0)

    # 5. Batched scalar extraction
    surv_mean = p_survive[has_mate].mean() if has_mate.any() else torch.tensor(0.0, device=device)
    metrics = torch.stack([
        inv_f.mean(),
        choosiness.mean(),
        inv_m.mean(),
        bluff.mean(),
        skepticism.mean(),
        surv_mean,
        epp_t,
    ]).detach().cpu().tolist()

    h = state["history"]
    h["gen"].append(state["gen"])
    h["inv_f"].append(metrics[0])
    h["choosiness"].append(metrics[1])
    h["inv_m"].append(metrics[2])
    h["bluff"].append(metrics[3])
    h["skepticism"].append(metrics[4])
    h["survival"].append(metrics[5])
    h["epp"].append(metrics[6])
    h["pop_size"].append(crowding_ratio)

    state["gen"] += 1
    state["n_pop"] = next_n
    state["pop"] = offspring
    state["coords"] = off_coords
    state["epp_rate"] = metrics[6]

    grid_sum_m = torch.zeros((GRID_H, GRID_W), device=device)
    grid_cnt_m = torch.zeros((GRID_H, GRID_W), device=device)
    grid_sum_m.index_put_((m_coords[:, 1], m_coords[:, 0]), inv_m, accumulate=True)
    grid_cnt_m.index_put_((m_coords[:, 1], m_coords[:, 0]), torch.ones_like(inv_m), accumulate=True)
    grid_mean_m = torch.where(grid_cnt_m > 0, grid_sum_m / torch.clamp(grid_cnt_m, min=1.0), torch.zeros_like(grid_sum_m))

    state["grid_inv_m"] = grid_mean_m.detach().cpu().numpy()
    state["pct_f_repro"] = (torch.unique(parent_pairs).numel() / max(n_females, 1)) * 100.0
    state["pct_m_repro"] = (torch.unique(bio_dad_idx).numel() / max(n_males, 1)) * 100.0
    state["last_inv_m"] = inv_m.detach().cpu().numpy()
    state["last_inv_f"] = inv_f.detach().cpu().numpy()
    state["last_choose"] = choosiness.detach().cpu().numpy()
    state["last_skept"] = skepticism.detach().cpu().numpy()


# --- Animation Loop ---
def update(frame):
    advanced_gen = False
    if state["running"] and not state["extinct"]:
        state["frame_accum"] += 1
        frames_per_gen = max(1, int(s_fpg.val))
        if state["frame_accum"] >= frames_per_gen:
            state["frame_accum"] = 0
            step_generation()
            advanced_gen = True

    h = state["history"]
    if h["gen"] and (advanced_gen or frame == 0):
        l_inv_f.set_data(h["gen"], h["inv_f"])
        l_choose.set_data(h["gen"], h["choosiness"])
        l_inv_m.set_data(h["gen"], h["inv_m"])
        l_bluff.set_data(h["gen"], h["bluff"])
        l_skept.set_data(h["gen"], h["skepticism"])
        l_surv.set_data(h["gen"], h["survival"])
        l_epp.set_data(h["gen"], h["epp"])

        if state["gen"] > ax_main.get_xlim()[1]:
            ax_main.set_xlim(0, state["gen"] + 50)

        l_pop_norm.set_data(h["gen"], h["pop_size"])
        l_epp_sub.set_data(h["gen"], h["epp"])
        if state["gen"] > ax_pop_epp.get_xlim()[1]:
            ax_pop_epp.set_xlim(0, state["gen"] + 50)
        max_ratio = max(1.4, max(h["pop_size"]) * 1.15)
        ax_pop_epp.set_ylim(0, min(3.0, max_ratio))

        counts_m, _ = np.histogram(state["last_inv_m"], bins=bin_edges)
        counts_f, _ = np.histogram(state["last_inv_f"], bins=bin_edges)
        for bar, c in zip(hist_bars_m, counts_m):
            bar.set_height(c)
        for bar, c in zip(hist_bars_f, counts_f):
            bar.set_height(c)
        peak_h = max(10, int(max(counts_m.max(), counts_f.max()) * 1.12))
        ax_hist.set_ylim(0, peak_h)

        n_f_samp = min(2000, len(state["last_choose"]))
        if n_f_samp > 0:
            idx = np.linspace(0, len(state["last_choose"]) - 1, n_f_samp, dtype=int)
            pts = np.column_stack([state["last_choose"][idx], state["last_skept"][idx]])
            sc_traits.set_offsets(pts)

        grid_img.set_data(state["grid_inv_m"])

        bars_ineq[0].set_height(state["pct_f_repro"])
        bars_ineq[1].set_height(state["pct_m_repro"])
        bar_texts[0].set_text(f"{state['pct_f_repro']:.1f}%")
        bar_texts[0].set_y(min(95, state["pct_f_repro"] + 2))
        bar_texts[1].set_text(f"{state['pct_m_repro']:.1f}%")
        bar_texts[1].set_y(min(95, state["pct_m_repro"] + 2))

    status = "EXTINCT — Click Restart" if state["extinct"] else ("Running" if state["running"] else "Paused")
    ax_main.set_title(
        f"Parental Investment Evolution | Gen: {state['gen']} | Pop: {state['n_pop']:,} | EPP: {state['epp_rate']*100:.1f}% | {status}",
        fontsize=10.5
    )


ani = FuncAnimation(fig, update, interval=TIMER_INTERVAL_MS, blit=False, cache_frame_data=False)
plt.show()
