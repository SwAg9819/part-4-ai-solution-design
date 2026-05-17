# Part 4 — AI Solution Design for a Business Problem

A design-only project: identify a real-world business problem in **retail**, design an AI-based solution end-to-end, and reflect on responsible AI considerations.

This repository contains:

- `solution_report.md` — the full eight-section solution write-up (domain, problem definition, AI task type, data plan, model recommendation, evaluation plan, responsible AI considerations, one-page summary).
- `diagrams/solution_architecture.png` — a system architecture diagram for the proposed solution.

## Quick summary

**Domain:** Retail (mid-market Indian apparel / lifestyle e-commerce)

**Problem:** Catalog teams manually tag and categorise tens of thousands of new product images every month — assigning category, sub-category, colour, pattern, occasion, and material tags. The process is slow, inconsistent across taggers, and creates downstream search and recommendation problems.

**Proposed AI solution:** A CNN-based **image classification + embedding** pipeline that auto-tags new product images on upload, and powers visual search ("find me products that look like this") on the storefront.

**AI task type:** Image classification (primary) + similarity search via image embeddings (secondary).

**Model:** Transfer-learning CNN (EfficientNet-B0 or MobileNetV3 backbone, pre-trained on ImageNet, fine-tuned on the retailer's tagged catalog).

**Expected business impact:** ~70% reduction in catalog tagging time, +5-10% search-driven conversion lift, faster new-SKU time-to-listing.

See `solution_report.md` for the full write-up.

## Reference data used

The Part 4 reference files from the project's shared Drive folder were used to ground the design:

- `ai_usecase_reference_catalog.csv` — used to validate that "Retail / Product image search / CNN embeddings" is a recognised use-case pattern.
- `business_kpi_sample.csv` — used as the basis for the business-metric framing (manual processing hours, resolution time, error rate, CSAT, monthly cases).

Reference files are not committed here per project instructions. They are available in: <https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing>

## Repository contents

```
part-4-ai-solution-design/
├── README.md
├── solution_report.md
└── diagrams/
    └── solution_architecture.png
```
