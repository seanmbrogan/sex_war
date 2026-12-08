# Parental Investment Evolution Simulator

Have you ever wondered why, across much of the animal kingdom, females invest heavily in raising young while males often compete for mates—or why in certain species, those roles completely flip?

This interactive, GPU-accelerated evolution simulator explores the biology of **parental investment** and **sexual selection**. Instead of hard-coding rules about how males and females "should" behave, the simulation starts with thousands of virtual organisms whose behaviors are governed by simple, inheritable genes:

* **Parental Investment (`Female Investment` & `Male Investment`):** How much energy a parent spends feeding, protecting, and raising each offspring instead of saving energy to mate again.
* **Female Choosiness (`Female Choosiness`):** How picky a female is about a male's promised parental help before agreeing to mate.
* **Deception & Detection (`Male Bluffing` & `Female Skepticism`):** Whether males fake high commitment during courtship to win mates and abandon them later—and whether females spend energy vetting males to catch bluffers.
* **Space, Crowding & Cuckoldry:** Organisms live on a 2D patch grid (`32×32`), compete under a carrying capacity (`K`), and experience varying degrees of paternity certainty.

Over hundreds of generations, natural selection automatically shapes these traits—producing cooperative parenting, evolutionary arms races, and split populations ("devoted dads" vs. "hit-and-run cads").

---

## 5 Real-World Evolutionary Experiments to Try

Use the sliders at the bottom of the simulator to recreate classic evolutionary scenarios observed in nature:

### 1. Classic Mammalian Asymmetry (Nursing Mothers & Competitive Males)
* **How to set the sliders:** Set **Male Care Eff.** to `0.30–0.40`, **Female Base Cost** to `15–20`, **Male Base Cost** to `1.0`, and **Harshness** to `0.85`.
* **What happens:** Because females pay a high baseline physiological cost (gestation and lactation) and males cannot nurse offspring, female investment shoots toward `1.0` while male investment collapses near `0.0`. Most females reproduce, while a smaller share of males father most of the offspring.
* **Real-world biology:** Explained by [Trivers's Parental Investment Theory](https://en.wikipedia.org/wiki/Parental_investment) and [Bateman's Principle](https://en.wikipedia.org/wiki/Bateman%27s_principle), seen across mammals such as [elephant seals](https://en.wikipedia.org/wiki/Elephant_seal) and [red deer](https://en.wikipedia.org/wiki/Red_deer).

### 2. Avian Biparental Care (When Both Parents Are Needed)
* **How to set the sliders:** Raise **Male Care Eff.** to `1.00`, crank **Harshness** up to `1.35–1.55`, and keep **Paternity Cert.** at `1.00`.
* **What happens:** One parent can no longer keep offspring alive alone, and fathers are just as effective at feeding chicks as mothers. Male investment climbs sharply alongside female investment, and the population converges on cooperative biparental care.
* **Real-world biology:** Common in roughly 90% of bird species—such as [albatrosses](https://en.wikipedia.org/wiki/Albatross) and [penguins](https://en.wikipedia.org/wiki/Penguin)—where [biparental care](https://en.wikipedia.org/wiki/Parental_care#In_birds) is essential to incubate eggs and feed hungry chicks.

### 3. Extra-Pair Paternity & The Collapse of Fatherhood
* **How to set the sliders:** Start from the Avian Biparental Care setup above (**Male Care Eff.** `1.00`, **Harshness** `1.30`), wait for male investment to rise, then drop **Paternity Cert.** down to `0.40–0.55`.
* **What happens:** Watch the **Cuckoldry / EPP** line jump. Because males are now frequently raising offspring sired by rival males, natural selection penalizes devoted fathers—causing male investment to plummet and forcing females to compensate.
* **Real-world biology:** Documented in songbirds like the [reed bunting](https://en.wikipedia.org/wiki/Common_reed_bunting) and [superb fairywren](https://en.wikipedia.org/wiki/Superb_fairywren), where high rates of [extra-pair paternity](https://en.wikipedia.org/wiki/Extra-pair_paternity) reduce the evolutionary payoff of paternal care.

### 4. Sex-Role Reversal ("Choosy Dads & Competitive Moms")
* **How to set the sliders:** Flip the baseline costs by setting **Male Base Cost** to `18–25` and **Female Base Cost** to `1.5`, with **Male Care Eff.** at `1.00` and **Male % Ratio** around `0.35–0.45`.
* **What happens:** Males become the limiting reproductive resource. Male investment surges while female investment drops, flipping traditional mating dynamics on their head.
* **Real-world biology:** Seen in [sex-role reversed](https://en.wikipedia.org/wiki/Sexual_selection#Sex-role_reversal) species such as [seahorses and pipefish](https://en.wikipedia.org/wiki/Syngnathidae) (where males become pregnant) and [wattled jacanas](https://en.wikipedia.org/wiki/Wattled_jacana) (where females defend territories and males incubate eggs).

### 5. "Dads vs. Cads" & Deception Arms Races
* **How to set the sliders:** Set **Harshness** to `1.15`, **Male Care Eff.** to `0.85`, **Dating Pool** to `15–20`, and **Grid Dispersal** to `1`. Toggle **Seasons: ON** to introduce environmental swings.
* **What happens:** Watch the **Live Population Spread** histogram split into two bumps—honest, high-investing "Dads" on the right and low-investing, high-bluffing "Cads" on the left—while **Female Choosiness** and **Skepticism** chase male traits in [Red Queen](https://en.wikipedia.org/wiki/Red_Queen_hypothesis) cycles.
* **Real-world biology:** Mirrors [alternative mating strategies](https://en.wikipedia.org/wiki/Alternative_mating_strategy) in nature, such as [bluegill sunfish](https://en.wikipedia.org/wiki/Bluegill#Reproduction) (nesting parental males vs. deceptive "sneaker" and "satellite" males) and [ruff sandpipers](https://en.wikipedia.org/wiki/Ruff#Breeding).

---

# Installation

Install the dependencies and CUDA-enabled PyTorch builds from `requirements.txt`:

```cmd
pip install -r requirements.txt
```

## Verify GPU Support

Run the test script to check your setup:

```cmd
.\CUDA-test.bat
```

On **step 3/3**, confirm you see:

```text
PyTorch CUDA Available: True
```

If step 3/3 shows `False` or the script fails, check that your NVIDIA GPU driver is installed and supports CUDA 12.8.