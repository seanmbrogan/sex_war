# Parental Investment Evolution Simulator

Have you ever wondered why, in many animal species, mothers do most of the work raising babies while fathers compete for mates, or why, in a few species, fathers do all the childcare instead?

This simulator lets you watch how those parenting habits evolve over hundreds of generations. Instead of programming animals to act a certain way, the program creates thousands of virtual creatures with simple, inherited traits:

* **Parental Investment (`Female Investment` and `Male Investment`):** How much energy a mother or father spends feeding and protecting their babies instead of saving energy to have more babies later.

* **Female Choosiness (`Female Choosiness`):** How picky a female is when choosing a partner based on how much help he promises to give.

* **Faking and Fact-Checking (`Male Bluffing` and `Female Skepticism`):** Whether males pretend they will be great fathers just to win a mate and then leave, and whether females spend time checking if a male is telling the truth.

* **Neighborhoods, Crowding, and Cheating:** Creatures live on a grid of patches, compete for limited space, and sometimes have babies with partners outside their main pair.

As generations pass, the creatures that raise the most surviving babies pass their traits on. You can move the sliders at the bottom of the screen to change the environment and watch the population adapt in real time.

## 5 Real-World Nature Experiments to Try

Try these slider settings to recreate real animal behaviors found in nature:

### 1. Mothers Do the Work (Like Seals and Deer)

* **Slider settings:** Set **Male Care Eff.** to `0.35`, **Female Base Cost** to `18.0`, **Male Base Cost** to `1.0`, and **Harshness** to `0.85`.

* **What you will see:** Because pregnancy and nursing take a lot of energy and males cannot produce milk, mothers evolve to put maximum effort into their babies while fathers put in almost none.

* **In nature:** This matches [parental investment theory](https://en.wikipedia.org/wiki/Parental_investment) and [Bateman's principle](https://en.wikipedia.org/wiki/Bateman%27s_principle), which explain why female [elephant seals](https://en.wikipedia.org/wiki/Elephant_seal) and [red deer](https://en.wikipedia.org/wiki/Red_deer) raise their young alone while males fight for mates.

### 2. Both Parents Work Together (Like Penguins and Albatrosses)

* **Slider settings:** Set **Male Care Eff.** to `1.00`, raise **Harshness** to `1.45`, and keep **Paternity Cert.** at `1.00`.

* **What you will see:** The world is now so tough that a single parent cannot keep babies alive alone, and fathers are just as good at feeding babies as mothers. Both males and females evolve to be devoted parents.

* **In nature:** Most birds, such as [albatrosses](https://en.wikipedia.org/wiki/Albatross) and [penguins](https://en.wikipedia.org/wiki/Penguin), rely on [two-parent care](https://en.wikipedia.org/wiki/Parental_care#In_birds) because both parents must take turns keeping eggs warm and bringing back food.

### 3. When Cheating Breaks Fatherhood (Like Reed Buntings)

* **Slider settings:** Start with the penguin settings above (**Male Care Eff.** at `1.00` and **Harshness** at `1.45`), wait until male investment rises, and then lower **Paternity Cert.** to `0.45`.

* **What you will see:** The pink cheating line jumps up. Because fathers end up raising babies that are not biologically theirs, evolution stops rewarding helpful fathers, and male care drops sharply.

* **In nature:** Biologists see this in songbirds like the [common reed bunting](https://en.wikipedia.org/wiki/Common_reed_bunting) and [superb fairywren](https://en.wikipedia.org/wiki/Superb_fairywren), where high rates of [mating outside the pair](https://en.wikipedia.org/wiki/Extra-pair_paternity) cause males to feed chicks less often.

### 4. Role Reversal: Fathers Raise the Babies (Like Seahorses)

* **Slider settings:** Set **Male Base Cost** to `20.0`, **Female Base Cost** to `1.5`, **Male Care Eff.** to `1.00`, and **Male % Ratio** to `0.40`.

* **What you will see:** Now males pay the heavy energy cost of reproduction. Fathers evolve to become the devoted caregivers while mothers compete for mates.

* **In nature:** This [role reversal](https://en.wikipedia.org/wiki/Sexual_selection#Sex-role_reversal) happens in [seahorses and pipefish](https://en.wikipedia.org/wiki/Syngnathidae), where the father carries the eggs in a pouch until they hatch, and in [wattled jacanas](https://en.wikipedia.org/wiki/Wattled_jacana), where fathers sit on the nest while mothers defend territory.

### 5. Devoted Fathers Versus Sneaky Fakers (Like Bluegill Sunfish)

* **Slider settings:** Set **Harshness** to `1.15`, **Male Care Eff.** to `0.85`, **Dating Pool** to `18`, and **Grid Dispersal** to `1`. Click the **Seasons** button so it turns on.

* **What you will see:** Watch the middle bar chart split into two separate groups of males: honest, caring fathers on the right, and sneaky, low-effort fakers on the left, locked in an ongoing chase described by the [Red Queen hypothesis](https://en.wikipedia.org/wiki/Red_Queen_hypothesis).

* **In nature:** This mirrors [alternative mating strategies](https://en.wikipedia.org/wiki/Alternative_mating_strategy) in [bluegill sunfish](https://en.wikipedia.org/wiki/Bluegill#Reproduction) and [ruff sandpipers](https://en.wikipedia.org/wiki/Ruff#Breeding), where large, caring males build nests while smaller "sneaker" males dart in to fertilize eggs without helping raise them.

# Installation

Install the required software packages from `requirements.txt`:

```cmd
pip install -r requirements.txt
```

## Verify Graphics Card Support

Run the test script to check your setup:

```cmd
.\CUDA-test.bat
```

On **step 3/3**, confirm you see:

```text
PyTorch CUDA Available: True
```

If step 3/3 shows `False` or the script fails, check that your NVIDIA graphics card driver is installed and supports CUDA 12.8.
