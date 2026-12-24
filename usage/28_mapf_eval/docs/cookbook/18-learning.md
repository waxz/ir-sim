# 18. Learning and planning

*Level: PhD. Needs: chapters 4–6, 13–15; deep learning basics.*

## Where learning can help a planner

A search-based planner has a few places where a guess is made: the heuristic, the order of expansions, which samples
to draw, which agent to repair, which conflict to split. Learning replaces a guess with a prediction trained on
solved instances. Guarantees survive if the learned part only *guides* a complete and sound search, and are lost if
it *replaces* the search.

| where | example | guarantee kept? |
|---|---|---|
| heuristic or expansion order | Neural A\* (Yonetani et al. 2021): a network predicts a cost map that a differentiable A\* follows | completeness yes; optimality only if the costs stay admissible |
| sampling distribution | learned samplers (Ichter et al. 2018), MPNet (Qureshi et al. 2019) with a classical fallback | probabilistic completeness, with the fallback |
| conflict selection in CBS | learning to branch (Huang et al. 2021) | yes (CBS stays complete and optimal) |
| neighbourhood choice in LNS | learned destroy heuristics (Huang et al. 2022) | anytime property yes |
| the policy itself | PRIMAL (Sartoretti et al. 2019), SCRIMP, MAPF-GPT (Andreychuk et al. 2025): each agent acts from a local view | no |
| trajectories | diffusion and flow-based planners, sampling multimodal trajectories | no, without a safety filter |

## What the evidence says, and how to read it

- **Decentralised learned MAPF policies** scale to thousands of agents with local observations and need no central
  solver. On the standard benchmark they solve fewer instances than LaCAM-type solvers at the same density, and give
  no completeness. Their case is partial observability and communication limits, not raw solving power.
- **Learned guidance inside classical solvers** gives real speed-ups with guarantees intact. That is the safest place
  to put learning.
- **Reproducibility.** Learned results depend on training maps. A method trained on random maps and tested on random
  maps tells you little about warehouses. Ask for held-out map *types* (chapter 20).

## Questions to ask of any learned planner

1. What happens when the network is wrong? Is there a fallback that keeps completeness?
2. Is it compared with the strongest classical method at equal compute, including its anytime improvement? LaCAM\*
   improves for as long as it is given.
3. Train/test split by map type, agent density and instance size?
4. Wall-clock time including inference on the target hardware, or only node counts?

## Exercises
1. Show that A\* with a learned heuristic $\hat h$ that satisfies $\hat h\le(1+\epsilon)d$ returns a path of cost at most
   $(1+\epsilon)$ times the optimum.
2. Design an experiment that separates a learned MAPF policy's generalisation to map *types* from its generalisation
   to agent *counts*.

## Mirror
| | |
|---|---|
| project code | none |
| experiment | none yet |
| what it taught us | nothing measured yet; this chapter is theory ahead of code |
| open | a learned conflict-selection or LNS-neighbourhood policy on our C++ LaCAM, compared at equal wall-clock time |
