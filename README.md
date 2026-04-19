# AStC — Artificial Spatiotemporal Cortex
### Bio-inspired Neuromorphic Grounded Cognitive Architecture

> *True reasoning emerges from experience under constraints — not from gradient descent on static datasets.*

AStC is an R&D project whose objective is a full cognitive architecture built from biologically-motivated components. It learns to perceive, spatially map, reason about, and interact with its environment through Hebbian plasticity, adaptive resonance, and neuromodulation - with no backpropagation, no pretraining, and no fixed vocabulary.

The initial target environment is a simple sandbox: the system sees code rendered as a visual scene, tracks identifiers as spatiotemporal objects, and potentially learns their meaning through interaction rather than supervision.

---

## Current State

The **perceptual subsystem is complete and running**:

- Raw pixel input is processed through a biologically-grounded visual hierarchy (V1 → V2 → V4/V5 → IT → Parietal)
- The system unsupervisedly detects and recruits symbols via Adaptive Resonance Theory - no fixed vocabulary, symbol count grows with exposure
- Symbols are spatially tracked as distinct tokens in a Parietal cortex module - two occurrences of the same identifier are recognised as one **symbol**, later planned **symbol/token** separation through PRC
- A Mental Imaging reconstructs an internal "mind's eye" image from symbol prototypes
- A simple Motor System outputs symbols into a sandbox coding workspace
- The agent types a symbol → associates the visual pattern with the action that produced it

---

## Architecture

```
Retina (raw pixels)
    │
    ▼
V1 → V2          BioConv2d: Hebbian trace learning + Oja normalisation
    │
    ▼
AcetylcholineGate    Temporal novelty × contrast gating - directs foveal attention
    │
    ├────────────────────────────────────--------──────┐
    ▼                                                  ▼
V4 (shape gist)                           V5 (motion / saccade detection)
BioLinear: Hebbian + Oja                  Frame-differencing motion energy
    │
    ▼
IT Cortex — DynamicARTIT
    Adaptive Resonance Theory recruitment
    No fixed vocabulary - prototypes spawned on demand
    Spatial gating via Parietal feedback
    │
    ▼
Parietal Cortex — ParietalCortex          ◄──────────────────┐
    Spatiotopic token tracking                               │
    Type / token separation enforced                         │
    Relational graph between spatial objects                 │
    Bidirectional negotiation with IT ──────────────────────►┘
    │
    ▼
Mental Imaging - Mind's Eye
    Persistent internal canvas
    Top-down reconstruction from IT prototypes
    │
    ▼
Motor Cortex
    Symbol output → sandbox coding workspace
    Action → visual association (sensorimotor loop)
```

**Planned modules (research trajectory):**

| Module | Biological Analogue | Function |
|---|---|---|
| Hypothalamus | Neuromodulatory system | Dopamine / Cortisol / Serotonin - global learning rate modulation |
| Hippocampus | Episodic memory | Salience-gated episode storage and recall |
| PRC | Perirhinal cortex | Semantic binding - symbol familiarity signal back to IT |
| Temporal Cortex | Superior temporal sulcus | Temporal episode integration |
| DMN | Default Mode Network | Internal simulation and counterfactual generation |
| Thalamus | MD thalamus | Information routing and internal gating |
| dlPFC | Dorsolateral prefrontal cortex | Reasoning over relational symbol graph |
| TCL | Thalamocortical loop | Simulation-reasoning-rerouting chain |

---

## Key Design Decisions

**No backpropagation.** Every layer learns via local rules:
- Hebbian trace with Oja normalisation (weight decay preventing runaway growth)
- Eligibility traces for temporal credit assignment
- GABA lateral inhibition via divisive normalisation

**No fixed vocabulary.** IT cortex recruits symbol prototypes dynamically using Adaptive Resonance Theory. A new symbol is spawned only when:
1. V5 detects a saccade event (motion energy threshold crossed)
2. Feature similarity to all known prototypes falls below the vigilance threshold
3. The foveal crop has sufficient energy (not empty background)

**No dataset.** The system learns from interaction with a live environment. The coding sandbox is deterministic and stable — a controlled workspace where sensorimotor associations can form and be verified.

**Type / token separation (planned).** Two occurrences of identifier `x` share one IT prototype (type) but are tracked as independent Parietal tokens with distinct spatial histories. This is structurally enforced by the Parietal → IT feedback loop, not learned.

**Hormonal modulation (planned).** A Hypothalamus module will modulate global learning rates across all layers based on simulated neuromodulators:
- Dopamine: reward signal - consolidates successful sensorimotor associations
- Cortisol: stress / high error - raises IT vigilance, increases recruitment rate
- Serotonin: stability / working memory - boosts ACh gate sensitivity and prolongs neural activity

---

## Running the Simulation

```bash
git clone https://github.com/entreaux/artificial-spatiotemporal-cortex
cd artificial-spatiotemporal-cortex
pip install torch numpy matplotlib pillow
python stcortex.py
```

A real-time visualisation window opens showing:

| Panel | What it shows |
|---|---|
| Retina | Raw input - rendered code scene |
| ACh Gate | Novelty / contrast salience map - where attention is directed |
| Fovea | Current foveal crop being processed by the ventral stream |
| V4 Gist | Shape feature activations |
| V5 | Motion energy - saccade detection signal |
| Dynamic IT Population | Active symbol prototypes (recruited dynamically) |
| Visuospatial Sketchpad | Internal mental canvas - top-down reconstruction of known symbols |
| Parietal (LIP) | Spatiotopic priority map |
| Parietal (AIP) | Relational graph — spatial tokens and their type bindings |

---

## What Makes This Different

Current large language models process code as flat token sequences. They have no notion of:
- A symbol as a **persistent spatial object**
- The difference between what an identifier **is** (type) and where it **appears** (token)
- **Internal simulation** of execution
- **Motivated learning** from interaction

AStC approaches coding and language cognition the way the brain approaches any skilled visuospatial task: perception → spatial working memory → internal simulation → motivated action → experience-driven plasticity, operating as a unified recurrent system.

This is not a transformer with a new attention pattern but a different computational hypothesis about what cognition requires.

---

## Research Goals

1. **Symbol stability** - recruited prototype count converges and stabilises as the scene becomes familiar
2. **Type/token validation** - two instances of the same identifier → one IT prototype, two Parietal trackers
3. **Parietal ↔ IT negotiation** - measure false-merge rate as a function of spatial separation
4. **Thalamus + dlPFC** - implement sustained reasoning over the Parietal relational graph
5. **DMN replay** - internal simulation of code execution paths without external input
6. **Full sensorimotor loop** - system sees a function, simulates it, predicts output, learns from REPL feedback

---

## Project Goals

- Grounded cognitive system with persistent internal state and emergent reasoning
- Fully open source - MIT licence
- Open neuromorphic libraries for Python and Swift MLX

---

## Status

| Component | Status |
|---|---|
| V1 / V2 | ✅ Complete |
| Acetylcholine | ✅ Complete |
| Fovea | ✅ Complete |
| V4 | ✅ Complete |
| V5 Motion | ✅ Complete |
| Inferotemporal Cortex | ✅ Complete |
| Parietal Cortex | ✅ Complete |
| Mental Imaging | ✅ Complete |
| Motor System (basic) | ✅ Complete |
| Parietal ↔ IT feedback | 🔧 In progress |
| Type / token separation | 🔧 In progress |
| Hypothalamus | 📋 Planned |
| Hippocampus | 📋 Planned |
| Default Mode Network | 📋 Planned |
| Thalamus | 📋 Planned |
| dlPFC | 📋 Planned |
| Basal Ganglia | 📋 Planned |
| Thalamocortical loop | 📋 Planned |
| Structural plasticity | 📋 Planned |
| Metal Shaders | 📋 Planned |

---

*Lev Kolmohorov. 2026*
