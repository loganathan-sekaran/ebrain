# E-Brain Project Documentation

Welcome to the E-Brain project - an ambitious initiative to create a developmental AI system that grows and learns like a human brain.

## Overview

E-Brain is a developmental artificial intelligence system designed to:
- Start with minimal capabilities (like a newborn)
- Learn progressively through structured developmental phases
- Grow its architecture dynamically when needed
- Master multiple modalities (vision, language, audio, etc.)
- Self-correct through feedback and teaching
- Achieve expert-level performance in trained domains
- Clone into specialized experts for different domains
- Transfer knowledge between models like teacher and student

## Vision

Create a model that mimics human brain development, starting from basic sensory processing and progressing through language acquisition, abstract reasoning, and finally achieving expertise in any domain it's taught. Once foundational training is complete, E-Brain can be cloned to create domain specialists, and knowledge can be transferred between models through a teacher-student paradigm, enabling a collaborative ecosystem of AI models.

## Documentation Structure

> **[PLAN.md](PLAN.md) is the single source of truth** for horizons, gates, months, budget and team. If another doc disagrees, PLAN.md wins.

- **[PLAN.md](PLAN.md)** - ⭐ **Canonical plan**
- **[DECISIONS.md](DECISIONS.md)** - Context, alternatives and revisit conditions for each decision on record
- **[14-horizon-1-spec.md](14-horizon-1-spec.md)** - Horizon 1 experiment and growth-mechanism spec
- **[15-horizon-2-spec.md](15-horizon-2-spec.md)** - Horizon 2 spec draft: interface, level sequence, curriculum, world model
- **[16-horizon-3-spec.md](16-horizon-3-spec.md)** - Horizon 3 spec draft: base-model pilot, System 2 frontier, evaluation hygiene
- **[00-getting-started.md](00-getting-started.md)** - 🚀 **Quick start checklist and first-week guide for developers**
- **[01-feasibility-analysis.md](01-feasibility-analysis.md)** - Comprehensive feasibility study and research foundation
- **[02-architecture.md](02-architecture.md)** - Design foundations and component cards
- **[03-developmental-phases.md](03-developmental-phases.md)** - Learning stages mimicking human development
- **[04-implementation-roadmap.md](04-implementation-roadmap.md)** - Detailed implementation plan and milestones
- **[05-development-strategy.md](05-development-strategy.md)** - ⭐ **Implementation vs training strategy, data requirements, and team structure**
- **[05-technical-stack.md](05-technical-stack.md)** - Technology choices and tools
- **[06-challenges-and-solutions.md](06-challenges-and-solutions.md)** - Known challenges and mitigation strategies
- **[07-model-cloning-and-knowledge-transfer.md](07-model-cloning-and-knowledge-transfer.md)** - Model specialization and inter-model knowledge transfer
- **[08-tech-stack-decision-framework.md](08-tech-stack-decision-framework.md)** - Comprehensive rationale for technology choices
- **[10-computational-advantages-and-tool-use.md](10-computational-advantages-and-tool-use.md)** - ⚡ **Superhuman computation + system tool integration**
- **[11-philosophy-best-of-both-worlds.md](11-philosophy-best-of-both-worlds.md)** - ☯️ **Philosophy: Best of both biological and computational worlds**
- **[12-project-plan-review-and-recommendations.md](12-project-plan-review-and-recommendations.md)** - 📋 **Project plan review (Sept 2026) & tracking matrix**
- **[13-design-review-2026-11.md](13-design-review-2026-11.md)** - Full design review (Nov 2026), action items TRK-11 to TRK-29
- **[appendix-a-bio-inspired-neuron-research-branch.md](appendix-a-bio-inspired-neuron-research-branch.md)** - Spiking/STDP research branch (off the critical path)
- **[appendix-b-architecture-v1-unscheduled.md](appendix-b-architecture-v1-unscheduled.md)** - The v1 component designs, unscheduled and with known defects
- **[results/h1-split-mnist-smoke.md](results/h1-split-mnist-smoke.md)** - Horizon 1 harness smoke test on Split-MNIST
- **[results/h1-reproduction-check.md](results/h1-reproduction-check.md)** - Baselines against published numbers
- **[results/h1-split-cifar100-baselines.md](results/h1-split-cifar100-baselines.md)** - First Split-CIFAR-100 baselines, untuned
- **[archive/](archive/README.md)** - Superseded documents, kept for history

## Project Status

See [PLAN.md](PLAN.md). Current stage: Horizon 1, Month 1. The harness and its first three baselines run; see [how to run an experiment](00-getting-started.md#running-an-experiment).

## Quick Start

1. **New to the project?** Start with [00-getting-started.md](00-getting-started.md) for your first week checklist
2. Read [PLAN.md](PLAN.md), then the [Horizon 1 spec](14-horizon-1-spec.md)
3. Study the [architecture design](02-architecture.md) for technical details
4. Read the [development strategy](05-development-strategy.md) to understand implementation vs training approach
5. Follow the [implementation roadmap](04-implementation-roadmap.md) for development phases

## Contributing

This is an experimental research project. Documentation will be updated as we progress through implementation.

## License

[Apache License 2.0](../LICENSE)

---
*Last Updated: November 25, 2026*
