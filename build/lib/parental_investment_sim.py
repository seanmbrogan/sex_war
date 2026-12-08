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
N_TOTAL = 40_000        # Total population (split dynamically by Sex Ratio)
BUDGET = 100.0
MAX_INVEST = 30.0
STEEPNESS = 8.0
STEPS_PER_FRAME = 2
BLUFF_COST = 4.0        # Small energy cost for males to put on a fake display
SKEPTIC_COST = 8.0      # Energy cost for females to spend time vetting males
CHOOSINESS_COST = 5.0   # Search/time cost for females to be picky

# --- Simulation State ---
# Genome columns: [0: inv_f, 1: choosiness, 2: inv_m, 3: bluff, 4: skepticism]
state = {
    "running": True,
    "extinct": False,
    "seasons": False,
    "gen": 0,
    "pop": None,
    "n_males": N_TOTAL // 2,
    "n_females": N_TOTAL // 2,
    "last_inv_m": np.zeros(10),
    "last_inv_f": np.zeros(10),
    "pct_f_repro": 0.0,
    "pct_m_repro": 0.0,
    "history": {
        "gen": [], "inv_f": [], "choosiness": [], "inv_m": [],
        "bluff": [], "skepticism": [], "survival": []
    },
}

def reset_population():
    state["pop"] = torch.rand((N_TOTAL, 5), device=device)
    state["gen"] = 0
    state["extinct"] = False
    for k in state["history"]:
        state["history"][k].clear()

reset_population()

# --- Figure & Dashboard Layout ---
fig = plt.figure(figsize=(14.5, 9))
if fig.canvas.manager is not None:
    fig.canvas.manager.set_window_title("Sex_Simulator.exe")

gs = GridSpec(2, 3, figure=fig, height_ratios=[1.2, 1.0],
              left=0.05, right=0.98, top=0.93, bottom=0.28, wspace=0.26, hspace=0.35)

ax_main  = fig.add_subplot(gs[0, :2])  # Top-left & middle: Main time series
ax_phase = fig.add_subplot(gs[0, 2])   # Top-right: Phase portrait
ax_hist  = fig.add_subplot(gs[1, :2])  # Bottom-left & middle: Dad vs Cad histograms
ax_ineq  = fig.add_subplot(gs[1, 2])   # Bottom-right: Reproductive inequality

# 1. Main Time Series
l_inv_f,  = ax_main.plot([], [], label="Female Investment", color="#1f77b4", linewidth=2)
l_choose, = ax_main.plot([], [], label="Female Choosiness", color="#ff7f0e", linewidth=1.8, linestyle="--")
l_inv_m,  = ax_main.plot([], [], label="Male Investment",   color="#2ca02c", linewidth=2)
l_bluff,  = ax_main.plot([], [], label="Male Bluffing",     color="#9467bd", linewidth=1.6, linestyle=":")
l_skept,  = ax_main.plot([], [], label="Female Skepticism", color="#8c564b", linewidth=1.6, linestyle="-.")
l_surv,   = ax_main.plot([], [], label="Avg Baby Survival", color="#d62728", linewidth=1.5, alpha=0.55)

ax_main.set_xlim(0, 100)
ax_main.set_ylim(0, 1.05)
ax_main.set_xlabel("Generation")
ax_main.set_ylabel("Average Score (0–1)")
leg = ax_main.legend(loc="upper right", ncol=2, fontsize=8.5, frameon=True)
ax_main.grid(alpha=0.25)

# 2. Phase Portrait (Male Investment vs Female Choosiness)
l_phase, = ax_phase.plot([], [], color="#2ca02c", alpha=0.55, linewidth=1.5)
p_head,  = ax_phase.plot([], [], "o", color="#d62728", markersize=7)
ax_phase.set_xlim(0, 1)
ax_phase.set_ylim(0, 1)
ax_phase.set_title("Phase Portrait (Red Queen Cycles)", fontsize=10)
ax_phase.set_xlabel("Male Investment")
ax_phase.set_ylabel("Female Choosiness")
ax_phase.grid(alpha=0.25)

# 3. Live Histogram (Dad vs Cad)
ax_hist.set_title("Live Population Spread (Watch for Dad vs. Cad Splits)", fontsize=10)
ax_hist.set_xlim(0, 1)
ax_hist.set_xlabel("Investment Level (0 = None, 1 = Max)")
ax_hist.set_ylabel("Agents")

# 4. Reproductive Inequality Bar
bars_ineq = ax_ineq.bar(["Females", "Males"], [0, 0], color=["#1f77b4", "#2ca02c"], width=0.5)
ax_ineq.set_ylim(0, 105)
ax_ineq.set_title("% Who Actually Reproduce", fontsize=10)
ax_ineq.set_ylabel("% of Sex")
ax_ineq.grid(axis="y", alpha=0.25)
bar_texts = [
    ax_ineq.text(0, 2, "0%", ha="center", va="bottom", fontweight="bold"),
    ax_ineq.text(1, 2, "0%", ha="center", va="bottom", fontweight="bold"),
]

# --- Sliders (2 Symmetric Columns of 4) ---
# Left column
ax_harsh  = plt.axes([0.13, 0.19, 0.32, 0.025])
ax_cost_f = plt.axes([0.13, 0.15, 0.32, 0.025])
ax_cost_m = plt.axes([0.13, 0.11, 0.32, 0.025])
ax_mut    = plt.axes([0.13, 0.07, 0.32, 0.025])

# Right column
ax_enc    = plt.axes([0.62, 0.19, 0.32, 0.025])
ax_pcert  = plt.axes([0.62, 0.15, 0.32, 0.025])
ax_sratio = plt.axes([0.62, 0.11, 0.32, 0.025])
ax_meff   = plt.axes([0.62, 0.07, 0.32, 0.025])

s_harsh  = Slider(ax_harsh,  "Harshness",        0.30, 1.80, valinit=0.85, valstep=0.01)
s_cost_f = Slider(ax_cost_f, "Female Base Cost", 1.0,  30.0, valinit=15.0, valstep=0.5)
s_cost_m = Slider(ax_cost_m, "Male Base Cost",   1.0,  30.0, valinit=1.0,  valstep=0.5)
s_mut    = Slider(ax_mut,    "Mutation Rate",    0.002, 0.08, valinit=0.02, valstep=0.002)

s_enc    = Slider(ax_enc,    "Dating Pool",      1,    40,   valinit=10,   valstep=1)
s_pcert  = Slider(ax_pcert,  "Paternity Cert.",  0.0,  1.0,  valinit=1.0,  valstep=0.02)
s_sratio = Slider(ax_sratio, "Male % Ratio",     0.20, 0.80, valinit=0.50, valstep=0.02)
s_meff   = Slider(ax_meff,   "Male Care Eff.",   0.0,  1.20, valinit=0.40, valstep=0.05)

# --- Buttons ---
ax_toggle  = plt.axes([0.20, 0.012, 0.14, 0.04])
ax_restart = plt.axes([0.37, 0.012, 0.14, 0.04])
ax_season  = plt.axes([0.54, 0.012, 0.20, 0.04])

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
    ax_enc:    "DATING POOL: How many males a female meets per season.\nLow = picky females stay single. High = females can demand the best.",
    ax_pcert:  "PATERNITY CERTAINTY: Chance the helping dad is the real father.\nDrop this below 0.6 and watch male investment collapse!",
    ax_sratio: "MALE % RATIO: % of the population that is male.\nWhichever sex is rarer gets all the bargaining power.",
    ax_meff:   "MALE CARE EFFICIENCY: How useful a dad's help actually is.\n• 0.4 (Mammals): Moms have milk/gestation, so dad's help is less efficient.\n• 1.0 (Birds): Both parents can feed chicks equally well.",
    ax_toggle: "PAUSE / START: Freeze time to inspect charts or tweak sliders.",
    ax_restart:"RESTART: Wipe everyone and start fresh from Generation 0.",
    ax_season: "SEASONAL SHOCKS: Automatically swings Harshness up & down\nlike feast-and-famine eras to test if evolution can keep up.",
    ax_phase: (
        "PHASE PORTRAIT (Red Queen Cycles)\n"
        "• Tracks the last 150 generations of Male Investment (left-right)\n"
        "  against Female Choosiness (up-down). The red dot is RIGHT NOW.\n"
        "• Tight dot/clump = stable balance (evolution settled down).\n"
        "• Loops or spirals = a 'Red Queen' arms race! Both sexes are\n"
        "  constantly adapting to outsmart each other just to stay even:\n"
        "  picky females -> honest dads -> bluffing cads -> skeptical females."
    ),
    ax_hist: (
        "LIVE POPULATION SPREAD (Dad vs. Cad Detector)\n"
        "• The top chart only shows averages, which can hide what's really\n"
        "  happening. This chart shows EVERY individual in the current generation.\n"
        "• Green bars = Males, Blue bars = Females.\n"
        "• Far left (0.0) = zero investment ('Cads' / hit-and-run).\n"
        "• Far right (1.0) = max investment ('Dads' / devoted parents).\n"
        "• One tall spike = everyone converged on the exact same strategy.\n"
        "• Two separate bumps = the population split into two competing\n"
        "  lifestyles at the same time (e.g., devoted Dads vs. sneaky Cads)!"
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
}

tooltip = fig.text(
    0.5, 0.5, "", fontsize=9, color="#111111", zorder=100, visible=False,
    bbox=dict(boxstyle="round,pad=0.55", facecolor="#FFFDE7", edgecolor="#444444", alpha=0.96),
)

def on_hover(event):
    msg = WIDGET_TOOLTIPS.get(event.inaxes)
    if msg is None:
        for text_obj, handle_obj in zip(leg.get_texts(), leg.legend_handles):
            if text_obj.contains(event)[0] or handle_obj.contains(event)[0]:
                msg = LEGEND_TOOLTIPS.get(text_obj.get_text())
                break

    if msg:
        fig_w, fig_h = fig.get_size_inches() * fig.dpi
        x, y = event.x / fig_w, event.y / fig_h
        ha = "right" if x > 0.55 else "left"
        va = "top" if y > 0.65 else "bottom"
        tooltip.set_text(msg)
        tooltip.set_position((x + (-0.015 if ha == "right" else 0.015),
                              y + (-0.025 if va == "top" else 0.025)))
        tooltip.set_ha(ha)
        tooltip.set_va(va)
        tooltip.set_visible(True)
        fig.canvas.draw_idle()
    elif tooltip.get_visible():
        tooltip.set_visible(False)
        fig.canvas.draw_idle()

fig.canvas.mpl_connect("motion_notify_event", on_hover)

# --- Single Generation Step ---
def step_generation():
    pop = state["pop"]
    n_males = int(N_TOTAL * s_sratio.val)
    n_females = N_TOTAL - n_males
    females = pop[:n_females]
    males = pop[n_females:]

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

    inv_f      = females[:, 0]
    choosiness = females[:, 1]
    skepticism = females[:, 4]

    inv_m = males[:, 2]
    bluff = males[:, 3]

    # 1. Male mating effort (bluffing + investing both cost energy)
    male_effort = BUDGET / (base_cost_m + inv_m * MAX_INVEST + bluff * BLUFF_COST)
    male_probs = male_effort / male_effort.sum()

    # 2. Courtship with Bluffing & Skepticism
    candidates = torch.multinomial(
        male_probs, num_samples=n_females * encounters, replacement=True
    ).view(n_females, encounters)

    cand_inv_m = inv_m[candidates]
    cand_bluff = bluff[candidates]

    # Advertised investment = true investment + bluff boost
    advertised = (cand_inv_m + cand_bluff * (1.0 - cand_inv_m)).clamp(0.0, 1.0)

    # Skeptical females catch bluffers with probability = skepticism * bluff
    caught = torch.rand_like(cand_bluff) < (skepticism.unsqueeze(1) * cand_bluff)
    perceived_inv = torch.where(caught, cand_inv_m, advertised)

    acceptable = perceived_inv >= choosiness.unsqueeze(1)
    has_mate = acceptable.any(dim=1)

    first_match = acceptable.int().argmax(dim=1)
    social_fathers = candidates[torch.arange(n_females, device=device), first_match]
    partner_inv_m = inv_m[social_fathers]

    # 3. Offspring quantity vs survival (skepticism + choosiness cost female energy)
    n_offspring = BUDGET / (
        base_cost_f + inv_f * MAX_INVEST + skepticism * SKEPTIC_COST + choosiness * CHOOSINESS_COST
    )
    p_survive = torch.sigmoid(STEEPNESS * (inv_f + m_eff * partner_inv_m - harshness))
    pair_fitness = torch.where(has_mate, n_offspring * p_survive, torch.zeros_like(n_offspring))

    # 4. Log stats
    h = state["history"]
    h["gen"].append(state["gen"])
    h["inv_f"].append(inv_f.mean().item())
    h["choosiness"].append(choosiness.mean().item())
    h["inv_m"].append(inv_m.mean().item())
    h["bluff"].append(bluff.mean().item())
    h["skepticism"].append(skepticism.mean().item())
    h["survival"].append(p_survive[has_mate].mean().item() if has_mate.any() else 0.0)
    state["gen"] += 1

    if pair_fitness.sum() == 0:
        state["extinct"] = True
        state["running"] = False
        btn_toggle.label.set_text("Extinct")
        return

    # 5. Reproduction & Paternity Certainty
    fit_probs = pair_fitness / pair_fitness.sum()
    parent_pairs = torch.multinomial(fit_probs, num_samples=N_TOTAL, replacement=True)

    mothers = females[parent_pairs]
    soc_dad_idx = social_fathers[parent_pairs]

    # With prob (1 - p_cert), a random male (weighted by effort) is the biological father
    if p_cert < 1.0:
        cuckold_mask = torch.rand(N_TOTAL, device=device) > p_cert
        random_dads = torch.multinomial(male_probs, num_samples=N_TOTAL, replacement=True)
        bio_dad_idx = torch.where(cuckold_mask, random_dads, soc_dad_idx)
    else:
        bio_dad_idx = soc_dad_idx

    fathers = males[bio_dad_idx]

    # Track reproductive inequality (% of unique females & males who had >= 1 surviving kid)
    state["pct_f_repro"] = (torch.unique(parent_pairs).numel() / n_females) * 100.0
    state["pct_m_repro"] = (torch.unique(bio_dad_idx).numel() / n_males) * 100.0
    state["last_inv_m"] = inv_m.detach().cpu().numpy()
    state["last_inv_f"] = inv_f.detach().cpu().numpy()

    # Crossover + mutation
    mask = torch.rand_like(mothers) < 0.5
    offspring = torch.where(mask, mothers, fathers)
    offspring = (offspring + torch.randn_like(offspring) * mut_std).clamp(0.0, 1.0)
    state["pop"] = offspring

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

        if state["gen"] > ax_main.get_xlim()[1]:
            ax_main.set_xlim(0, state["gen"] + 50)

        # Phase portrait (last 150 gens)
        tail = 150
        l_phase.set_data(h["inv_m"][-tail:], h["choosiness"][-tail:])
        p_head.set_data([h["inv_m"][-1]], [h["choosiness"][-1]])

        # Live Histogram (update every 2 frames for smoothness)
        if frame % 2 == 0:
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
    ax_main.set_title(f"Parental Investment Evolution | Gen: {state['gen']} | {status}")

ani = FuncAnimation(fig, update, interval=40, blit=False, cache_frame_data=False)
plt.show()
