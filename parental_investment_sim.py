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
INITIAL_POP = 40_000
MIN_POP = 50
MAX_POP = 120_000
GRID_H = 32
GRID_W = 32
N_CELLS = GRID_H * GRID_W

BUDGET = 100.0
MAX_INVEST = 30.0
STEEPNESS = 8.0
STEPS_PER_FRAME = 2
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
    "pop": None,
    "coords": None,
    "patch_quality": None,
    "n_pop": INITIAL_POP,
    "n_males": INITIAL_POP // 2,
    "n_females": INITIAL_POP // 2,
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
    # Smooth 2D resource/quality landscape across the spatial grid
    yy, xx = torch.meshgrid(
        torch.linspace(0, 2 * math.pi, GRID_H, device=device),
        torch.linspace(0, 2 * math.pi, GRID_W, device=device),
        indexing="ij",
    )
    q = 0.85 + 0.25 * torch.sin(xx) * torch.cos(yy) + 0.10 * torch.cos(2 * xx + yy)
    return q.clamp(0.45, 1.35)


def reset_population():
    n0 = INITIAL_POP
    state["pop"] = torch.rand((n0, 5), device=device)
    gx = torch.randint(0, GRID_W, (n0,), device=device)
    gy = torch.randint(0, GRID_H, (n0,), device=device)
    state["coords"] = torch.stack([gx, gy], dim=1)
    state["patch_quality"] = make_patch_quality()
    state["gen"] = 0
    state["extinct"] = False
    state["n_pop"] = n0
    state["epp_rate"] = 0.0
    state["grid_inv_m"] = np.zeros((GRID_H, GRID_W))
    for k in state["history"]:
        state["history"][k].clear()


reset_population()

# --- Figure & Dashboard Layout ---
fig = plt.figure(figsize=(16.0, 9.6))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Sex_Simulator.exe — Spatial & EPP Edition")

# 2 rows x 4 columns:
# Row 0: [Main Time Series (cols 0..1)] | [2D Trait Scatter: Choosiness vs Skepticism (col 2)] | [Spatial Grid (col 3)]
# Row 1: [Dad vs Cad Histogram (cols 0..1)] | [2D Trait Scatter / Pop & EPP] -> let's use col 2 for Pop/EPP mini-view & col 3 for Repro Inequality
gs = GridSpec(
    2, 4, figure=fig,
    height_ratios=[1.15, 1.0],
    width_ratios=[1.15, 1.15, 1.0, 1.0],
    left=0.045, right=0.985, top=0.93, bottom=0.29, wspace=0.28, hspace=0.36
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

# 4. Live Histogram (Dad vs Cad)
ax_hist.set_title("Live Population Spread (Watch for Dad vs. Cad Splits)", fontsize=10)
ax_hist.set_xlim(0, 1)
ax_hist.set_xlabel("Investment Level (0 = None, 1 = Max)")
ax_hist.set_ylabel("Agents")

# 5. Population Size vs Carrying Capacity & EPP
l_pop_norm, = ax_pop_epp.plot([], [], label="Pop / K Ratio", color="#17becf", linewidth=1.8)
l_epp_sub,  = ax_pop_epp.plot([], [], label="EPP Rate",      color="#e377c2", linewidth=1.6, linestyle="--")
ax_pop_epp.axhline(1.0, color="#666666", linestyle=":", linewidth=1.0, label="K Ceiling (1.0)")
ax_pop_epp.set_xlim(0, 100)
ax_pop_epp.set_ylim(0, 1.5)
ax_pop_epp.set_title("Crowding (N/K) & EPP Rate", fontsize=10)
ax_pop_epp.set_xlabel("Generation")
ax_pop_epp.set_ylabel("Ratio / Rate")
ax_pop_epp.legend(loc="upper right", fontsize=7.5, frameon=True)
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

# --- Sliders (2 Symmetric Columns of 5) ---
# Left column
ax_harsh  = plt.axes([0.125, 0.210, 0.33, 0.020])
ax_cost_f = plt.axes([0.125, 0.178, 0.33, 0.020])
ax_cost_m = plt.axes([0.125, 0.146, 0.33, 0.020])
ax_mut    = plt.axes([0.125, 0.114, 0.33, 0.020])
ax_cap    = plt.axes([0.125, 0.082, 0.33, 0.020])

# Right column
ax_enc    = plt.axes([0.625, 0.210, 0.33, 0.020])
ax_pcert  = plt.axes([0.625, 0.178, 0.33, 0.020])
ax_sratio = plt.axes([0.625, 0.146, 0.33, 0.020])
ax_meff   = plt.axes([0.625, 0.114, 0.33, 0.020])
ax_disp   = plt.axes([0.625, 0.082, 0.33, 0.020])

s_harsh  = Slider(ax_harsh,  "Harshness",         0.30,  1.80,   valinit=0.85,   valstep=0.01)
s_cost_f = Slider(ax_cost_f, "Female Base Cost",  1.0,   30.0,   valinit=15.0,   valstep=0.5)
s_cost_m = Slider(ax_cost_m, "Male Base Cost",    1.0,   30.0,   valinit=1.0,    valstep=0.5)
s_mut    = Slider(ax_mut,    "Mutation Rate",     0.002, 0.08,   valinit=0.02,   valstep=0.002)
s_cap    = Slider(ax_cap,    "Carrying Cap (K)", 5000,  80000,  valinit=40000,  valstep=1000)

s_enc    = Slider(ax_enc,    "Dating Pool",       1,     40,     valinit=10,     valstep=1)
s_pcert  = Slider(ax_pcert,  "Paternity Cert.",   0.0,   1.0,    valinit=1.0,    valstep=0.02)
s_sratio = Slider(ax_sratio, "Male % Ratio",      0.20,  0.80,   valinit=0.50,   valstep=0.02)
s_meff   = Slider(ax_meff,   "Male Care Eff.",    0.0,   1.20,   valinit=0.40,   valstep=0.05)
s_disp   = Slider(ax_disp,   "Grid Dispersal",    0,     5,      valinit=1,      valstep=1)

# --- Buttons ---
ax_toggle  = plt.axes([0.22, 0.015, 0.14, 0.038])
ax_restart = plt.axes([0.39, 0.015, 0.14, 0.038])
ax_season  = plt.axes([0.56, 0.015, 0.20, 0.038])

btn_toggle  = Button(ax_toggle,  "Pause")
btn_restart = Button(ax_restart, "Restart")
btn_season  = Button(ax_season,  "Seasons: OFF")


def on_toggle(event):
    if state["extinct"]:
        return
    state["running"] = not state["running"]
    btn_toggle.label.set_text("Pause" if state["running"] else "Start")


def on_restart(event):
    reset_population()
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

# --- Plain-English Tooltips ---
WIDGET_TOOLTIPS = {
    ax_harsh:  "HARSHNESS: How hard it is to keep a baby alive.\nLow (< 1.0): 1 parent is enough. High (> 1.2): Needs BOTH parents.",
    ax_cost_f: "FEMALE BASE COST: Energy spent just to get pregnant & recover.\nHigher = fewer babies possible, so females invest more per baby.",
    ax_cost_m: "MALE BASE COST: Energy spent just to mate.\nLow = males can chase lots of mates. Crank up to flip the sexes!",
    ax_mut:    "MUTATION RATE: How much kids randomly differ from parents.\nHigher = faster, noisier evolution.",
    ax_cap:    "CARRYING CAPACITY (K): Soft population ceiling.\nWhen N > K, crowding reduces baby survival; when N < K, crowding eases.",
    ax_enc:    "DATING POOL: How many nearby males a female inspects per season.\nLow = picky females stay single. High = females can demand the best.",
    ax_pcert:  "PATERNITY CERTAINTY: Chance the social dad is the biological father.\nDrop below 1.0 to see extra-pair paternity (cuckoldry) rise!",
    ax_sratio: "MALE % RATIO: % of the population that is male.\nWhichever sex is rarer gets all the bargaining power.",
    ax_meff:   "MALE CARE EFFICIENCY: How useful a dad's help actually is.\n• 0.4 (Mammals): Moms have milk/gestation, so dad's help is less efficient.\n• 1.0 (Birds): Both parents can feed chicks equally well.",
    ax_disp:   "GRID DISPERSAL: Max cells an agent can step per generation.\n0 = stay put in local patch; higher = faster spatial mixing.",
    ax_toggle: "PAUSE / START: Freeze time to inspect charts or tweak sliders.",
    ax_restart:"RESTART: Wipe everyone and start fresh from initial population.",
    ax_season: "SEASONAL SHOCKS: Automatically swings Harshness up & down\nlike feast-and-famine eras to test if evolution can keep up.",
    ax_scatter: (
        "2D TRAIT SCATTER (Choosiness vs. Skepticism)\n"
        "• Each dot is a sampled female in trait space:\n"
        "  X-axis = Choosiness (minimum investment demanded).\n"
        "  Y-axis = Skepticism (chance of catching male bluffers).\n"
        "• Watch whether females evolve high standards, high skepticism,\n"
        "  or give up when search/vetting costs outweigh the payoff."
    ),
    ax_grid: (
        "SPATIAL GRID (Mean Male Investment)\n"
        "• 32x32 spatial patches where courtship happens locally.\n"
        "• Brighter/warmer cells = more devoted dads locally;\n"
        "  darker cells = more cads/low-investment males."
    ),
    ax_pop_epp: (
        "CROWDING (N/K) & EXTRA-PAIR PATERNITY (EPP)\n"
        "• Pop / K Ratio: Current population divided by Carrying Capacity.\n"
        "• EPP Rate: % of offspring sired by a male other than the\n"
        "  social mate (cuckoldry rate when Paternity Cert. < 1.0)."
    ),
    ax_hist: (
        "LIVE POPULATION SPREAD (Dad vs. Cad Detector)\n"
        "• Green bars = Males, Blue bars = Females.\n"
        "• Left (0.0) = zero investment ('Cads' / hit-and-run).\n"
        "• Right (1.0) = max investment ('Dads' / devoted parents).\n"
        "• Two separate bumps = Dad vs. Cad split coexisting!"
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
    "Cuckoldry / EPP":   "EXTRA-PAIR PATERNITY (EPP): Fraction of offspring whose biological\nfather is not the social mate.",
    "Pop / K Ratio":     "POPULATION / CARRYING CAPACITY: Current N divided by slider K.",
    "EPP Rate":          "EXTRA-PAIR PATERNITY RATE: Fraction of offspring sired outside\nthe social pair.",
    "K Ceiling (1.0)":   "CARRYING CAPACITY THRESHOLD: N equals K at 1.0.",
}

tooltip = fig.text(
    0.5, 0.5, "", fontsize=8.8, color="#111111", zorder=100, visible=False,
    bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFDE7", edgecolor="#444444", alpha=0.96),
)


def on_hover(event):
    msg = WIDGET_TOOLTIPS.get(event.inaxes)
    if msg is None:
        for legend_obj in (leg, ax_pop_epp.get_legend()):
            if legend_obj is not None:
                for text_obj, handle_obj in zip(legend_obj.get_texts(), legend_obj.legend_handles):
                    if text_obj.contains(event)[0] or handle_obj.contains(event)[0]:
                        msg = LEGEND_TOOLTIPS.get(text_obj.get_text())
                        break
            if msg is not None:
                break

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


def sample_local_candidates(female_coords, male_coords, male_probs, encounters):
    """
    Pick candidate males preferentially from the female's cell (with global fallback
    when a cell has no males) so spatial neighborhoods matter without crashing on empty cells.
    """
    n_f = female_coords.shape[0]
    n_m = male_coords.shape[0]
    f_cell = female_coords[:, 1] * GRID_W + female_coords[:, 0]
    m_cell = male_coords[:, 1] * GRID_W + male_coords[:, 0]

    # Global fallback pool
    fallback = torch.multinomial(male_probs, num_samples=n_f * encounters, replacement=True).view(n_f, encounters)

    # Group male indices by cell
    cell_to_males = [[] for _ in range(N_CELLS)]
    m_cell_cpu = m_cell.detach().cpu().tolist()
    for idx, c in enumerate(m_cell_cpu):
        cell_to_males[c].append(idx)

    # Only loop over unique occupied female cells for speed
    f_cell_cpu = f_cell.detach().cpu().tolist()
    unique_f_cells = set(f_cell_cpu)
    for c in unique_f_cells:
        m_list = cell_to_males[c]
        if len(m_list) > 0:
            rows = [i for i, fc in enumerate(f_cell_cpu) if fc == c]
            m_tensor = torch.tensor(m_list, device=device, dtype=torch.long)
            m_w = male_probs[m_tensor]
            m_w = m_w / m_w.sum()
            chosen = m_tensor[torch.multinomial(m_w, num_samples=len(rows) * encounters, replacement=True)]
            fallback[rows] = chosen.view(len(rows), encounters)

    return fallback


# --- Single Generation Step ---
def step_generation():
    pop = state["pop"]
    coords = state["coords"]
    n_pop = pop.shape[0]

    n_males = max(1, min(n_pop - 1, int(n_pop * s_sratio.val)))
    n_females = n_pop - n_males

    # Dispersal on spatial grid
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

    # Patch quality modifier at agent locations
    f_patch = state["patch_quality"][f_coords[:, 1], f_coords[:, 0]]
    m_patch = state["patch_quality"][m_coords[:, 1], m_coords[:, 0]]

    # Optional seasonal harshness wave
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

    inv_f      = females[:, 0]
    choosiness = females[:, 1]
    skepticism = females[:, 4]

    inv_m = males[:, 2]
    bluff = males[:, 3]

    # 1. Male mating effort (bluffing + investing + movement cost; higher patch quality boosts energy)
    m_move_cost = torch.where(m_moved, MOVE_COST, 0.0)
    male_effort = (BUDGET * m_patch) / torch.clamp(
        base_cost_m + inv_m * MAX_INVEST + bluff * BLUFF_COST + m_move_cost, min=1.0
    )
    male_probs = male_effort / male_effort.sum()

    # 2. Local Courtship with Bluffing & Skepticism
    candidates = sample_local_candidates(f_coords, m_coords, male_probs, encounters)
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

    # 3. Offspring quantity, patch quality, and density-dependent survival relative to K
    f_move_cost = torch.where(f_moved, MOVE_COST, 0.0)
    n_offspring = (BUDGET * f_patch) / torch.clamp(
        base_cost_f + inv_f * MAX_INVEST + skepticism * SKEPTIC_COST + choosiness * CHOOSINESS_COST + f_move_cost,
        min=1.0,
    )

    # Carrying capacity penalty: when n_pop > k_cap, effective harshness rises smoothly
    crowding_penalty = max(0.0, (n_pop / max(k_cap, 1.0)) - 1.0) * 0.45
    effective_harshness = harshness + crowding_penalty

    p_survive = torch.sigmoid(STEEPNESS * (inv_f + m_eff * partner_inv_m - effective_harshness))
    pair_fitness = torch.where(has_mate, n_offspring * p_survive, torch.zeros_like(n_offspring))

    # Compute spatial grid mean male investment for visualization
    grid_sum_m = torch.zeros((GRID_H, GRID_W), device=device)
    grid_cnt_m = torch.zeros((GRID_H, GRID_W), device=device)
    grid_sum_m.index_put_((m_coords[:, 1], m_coords[:, 0]), inv_m, accumulate=True)
    grid_cnt_m.index_put_((m_coords[:, 1], m_coords[:, 0]), torch.ones_like(inv_m), accumulate=True)
    grid_mean_m = torch.where(grid_cnt_m > 0, grid_sum_m / torch.clamp(grid_cnt_m, min=1.0), torch.zeros_like(grid_sum_m))

    # Target next-generation population size (bounded safely)
    total_fit = pair_fitness.sum().item()
    if total_fit <= 1e-6:
        state["extinct"] = True
        state["running"] = False
        btn_toggle.label.set_text("Extinct")
        return

    # Scale next pop smoothly toward K while reflecting fitness fluctuations
    next_n = int(round(max(MIN_POP, min(MAX_POP, k_cap * (0.85 + 0.30 * math.tanh(total_fit / max(k_cap * 0.8, 1.0) - 0.5))))))

    # 4. Reproduction & Paternity Certainty (EPP)
    fit_probs = pair_fitness / pair_fitness.sum()
    parent_pairs = torch.multinomial(fit_probs, num_samples=next_n, replacement=True)

    mothers = females[parent_pairs]
    mother_coords = f_coords[parent_pairs]
    soc_dad_idx = social_fathers[parent_pairs]

    if p_cert < 1.0:
        cuckold_mask = torch.rand(next_n, device=device) > p_cert
        random_dads = torch.multinomial(male_probs, num_samples=next_n, replacement=True)
        bio_dad_idx = torch.where(cuckold_mask, random_dads, soc_dad_idx)
        epp_rate = cuckold_mask.float().mean().item()
    else:
        bio_dad_idx = soc_dad_idx
        epp_rate = 0.0

    fathers = males[bio_dad_idx]

    # Offspring settle near mother's grid cell
    off_dx = torch.randint(-1, 2, (next_n,), device=device)
    off_dy = torch.randint(-1, 2, (next_n,), device=device)
    off_coords = torch.stack([
        (mother_coords[:, 0] + off_dx).clamp(0, GRID_W - 1),
        (mother_coords[:, 1] + off_dy).clamp(0, GRID_H - 1),
    ], dim=1)

    # Crossover + mutation
    mask = torch.rand_like(mothers) < 0.5
    offspring = torch.where(mask, mothers, fathers)
    offspring = (offspring + torch.randn_like(offspring) * mut_std).clamp(0.0, 1.0)

    # 5. Log stats
    h = state["history"]
    h["gen"].append(state["gen"])
    h["inv_f"].append(inv_f.mean().item())
    h["choosiness"].append(choosiness.mean().item())
    h["inv_m"].append(inv_m.mean().item())
    h["bluff"].append(bluff.mean().item())
    h["skepticism"].append(skepticism.mean().item())
    h["survival"].append(p_survive[has_mate].mean().item() if has_mate.any() else 0.0)
    h["epp"].append(epp_rate)
    h["pop_size"].append(n_pop / max(k_cap, 1.0))

    state["gen"] += 1
    state["n_pop"] = next_n
    state["pop"] = offspring
    state["coords"] = off_coords
    state["epp_rate"] = epp_rate
    state["grid_inv_m"] = grid_mean_m.detach().cpu().numpy()

    state["pct_f_repro"] = (torch.unique(parent_pairs).numel() / max(n_females, 1)) * 100.0
    state["pct_m_repro"] = (torch.unique(bio_dad_idx).numel() / max(n_males, 1)) * 100.0
    state["last_inv_m"] = inv_m.detach().cpu().numpy()
    state["last_inv_f"] = inv_f.detach().cpu().numpy()
    state["last_choose"] = choosiness.detach().cpu().numpy()
    state["last_skept"] = skepticism.detach().cpu().numpy()


# --- Animation Loop ---
def update(frame):
    if state["running"] and not state["extinct"]:
        for _ in range(STEPS_PER_FRAME):
            if not state["extinct"]:
                step_generation()

    h = state["history"]
    if h["gen"]:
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

        if frame % 2 == 0:
            # 2D Trait Scatter: subsample up to 2,500 females for snappy rendering
            n_f_samp = min(2500, len(state["last_choose"]))
            if n_f_samp > 0:
                idx = np.linspace(0, len(state["last_choose"]) - 1, n_f_samp, dtype=int)
                pts = np.column_stack([state["last_choose"][idx], state["last_skept"][idx]])
                sc_traits.set_offsets(pts)

            # Spatial Grid
            grid_img.set_data(state["grid_inv_m"])

            # Live Histogram (Dad vs Cad)
            ax_hist.cla()
            ax_hist.hist(state["last_inv_m"], bins=25, range=(0, 1), alpha=0.55, color="#2ca02c", label="Males")
            ax_hist.hist(state["last_inv_f"], bins=25, range=(0, 1), alpha=0.45, color="#1f77b4", label="Females")
            ax_hist.set_title("Live Population Spread (Watch for Dad vs. Cad Splits)", fontsize=10)
            ax_hist.set_xlim(0, 1)
            ax_hist.set_xlabel("Investment Level (0 = None, 1 = Max)")
            ax_hist.set_ylabel("Agents")
            ax_hist.legend(loc="upper right", fontsize=8)
            ax_hist.grid(alpha=0.25)

        # Inequality Bars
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


ani = FuncAnimation(fig, update, interval=40, blit=False, cache_frame_data=False)
plt.show()
