# SHARE-Guard: a shared jailbreak detection service

AAU MSc Software, 7th semester project (Software 7, Group 5), Aalborg University Copenhagen, 2026. This repository holds the code and results behind the report *Adversarial input detection as a shared internet service*.

LLM applications can be jailbroken: a user writes a prompt that makes the model ignore its safety instructions. A common defence sends every prompt to a guard model, which costs computing power and time for every request, even for harmless prompts and for attacks that another application has already seen.

SHARE-Guard is a shared internet service that applications call before a prompt reaches their model. It combines a shared database of confirmed attacks, a lightweight linguistic verification step and a guard model (Prompt Guard 2), which only checks the prompts the earlier steps cannot decide. Because the service is shared, an attack confirmed for one application is blocked for all the others.

## How the service works

```mermaid
flowchart LR
    A[Prompt from an application] --> DB{Shared database of confirmed attacks}
    DB -- known attack --> X[Block]
    DB -- not known --> T1{Tier 1: linguistic verification<br/>3 blocking rules + Char TF-IDF + SVM}
    T1 -- clearly an attack --> X
    T1 -- clearly harmless --> P[Pass to the LLM]
    T1 -- unsure --> G{Tier 2: guard model<br/>Prompt Guard 2}
    G -- attack --> X
    G -- harmless --> P
    G -. confirmed attack is stored .-> DB
```

The database compares a prompt with the stored attacks by SHA-256 hash and by MiniLM embedding (cutoff 0.90), so it finds copies and small edits of known attacks. Only attacks that the guard model confirms, or that applications report, are stored. Reports can wait in an optional quarantine until a second application or the guard model confirms them. If any step fails, the prompt is blocked.

## Research questions

> **Main question.** How can the network effect help mitigate jailbreak attacks?
>
> **RQ1.** Does it alleviate the computational load and processing time needed compared to a non-network solution?
>
> **RQ2.** Can the shared effect enable the use of computationally lightweight methods?

We focus on jailbreaks that users send directly, in English. Indirect prompt injection (through web pages or e-mails) and other languages are outside our scope. Our first tests on prompt injections are in Appendix A.6 of the report.

## Main results

- **New jailbreaks.** On 60 new jailbreaks that were not used to train it, SHARE-Guard caught 75.0% against 28.3% for Prompt Guard 2 alone at its default cutoff. It also blocked more harmless prompts, 10.6% against 2.0%, all of them prompts written to look suspicious. Only 297 of every 1,000 prompts reached the guard model.
- **Public jailbreaks.** On the jackhhao test split (139 jailbreaks, 123 harmless prompts), which we also used for the design, SHARE-Guard caught 137 jailbreaks with one false alarm, against 131 for Prompt Guard 2 alone. Only 22% of the prompts reached the guard model, and a check took 51 ms on average against 507 ms for Prompt Guard 2 alone on the same CPU.
- **Sharing.** Sharing the database saved about 2% of the guard calls in the simulation and 0.3 to 2.2% in the scale test. A shared tier 1 that learns from the guard answers raised this to about 11%. Reports from the applications cut the missed attacks from 22.7% to 10.1%.
- **Limit.** The database recognises copies and small edits of known attacks, but none of 90 complete rewordings. Rewordings are left to tier 1 and the guard model.

## What's in this repository

```
Software7Group5/
├── service/       SHARE-Guard: API, the three stages, quarantine, demo and network scripts, unit tests
├── experiments/   offline experiments behind the design choices (not needed to run the service)
│   ├── classifier-testing/     classifiers for tier 1, the linguistic rules, the cascade and its cutoffs
│   ├── jailbreak-evaluation/   all methods measured on the jackhhao jailbreaks on one machine
│   ├── embedding-testing/      what the embedding database recognises, rewordings, the network simulation
│   └── attack-db-comparison/   SHA-256 vs SimHash vs embedding for the shared database
├── cluster/       job scripts for the AAU AI-Lab (submit from service/)
└── core-skeleton/ leftover data and a trained model from the first prototype
```

## Where the report's results come from

| Report section | Code and results |
|---|---|
| 5.2 Choice of the classifier, Appendix A.1 | `experiments/classifier-testing/` (`S7G5_Classifiers.ipynb`, `results/classifier_results.csv`) |
| 5.2 The blocking rules and the nine-rule check, Appendix A.2 | `experiments/classifier-testing/` (`classifiers.py`, `S7G5_Linguistic_Feature.ipynb`, `S7G5_Complex_Feature.ipynb`, `cascade.py`) |
| 5.2 Cutoffs, Appendix A.3 | `experiments/classifier-testing/` (`cascade.py`, `S7G5_Cascade.ipynb`, `results/cascade/`) |
| 5.2 Shared database and rewordings, Appendix A.4 | `experiments/attack-db-comparison/` and `experiments/embedding-testing/` |
| 7.1 and 7.2 SHARE-Guard on the jackhhao jailbreaks | `experiments/jailbreak-evaluation/` (`EVALUATION.md`, `results/tables.md`) |
| 7.3.1 Guard calls saved by sharing, Appendix A.5 | `experiments/embedding-testing/cascade_sim.py` (simulation), `service/scripts/scale_and_reports.py scale` and `cluster/` (scale test) |
| 7.3.2 Correct and wrong reports, Appendix A.5 | `service/scripts/scale_and_reports.py` (`reports`, `quarantine`), `service/scripts/demo.py --feedback`, `service/results/` |
| Appendix B Implementation and demo | `service/` (`src/`, `scripts/`, `tests/`) |

Each experiment folder has a README, and most have a RESULTS or EVALUATION file with the numbers and how we measured them.

## Getting started

You need Python 3.10 or newer. To run the service, the demo and the unit tests, see [`service/README.md`](service/README.md). Prompt Guard 2 needs a Hugging Face account with approved access. The setup for the experiments is in [`experiments/classifier-testing/README.md`](experiments/classifier-testing/README.md).

## Team

Awantika Chaudhary, Konstantina Diamanti, Orsolya Szántó, Tomás Melo, Rupesh Parajuli and Samarpan Kafle.

Supervisors: Dorielle Lonke and Josephine Bakka.
