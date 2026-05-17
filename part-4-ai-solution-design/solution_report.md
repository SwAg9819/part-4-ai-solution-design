# AI Solution Design — Visual Catalog Tagging & Search for a Mid-Market Indian Retailer

**Domain:** Retail
**Author:** Submitted as Part 4 of the applied neural networks / CNN / NLP / AI solution design project

---

## Task 1 — Business Domain

**Retail.** Specifically, mid-market Indian e-commerce: apparel, footwear, accessories, and lifestyle goods sold both on the retailer's own website / app and on marketplaces (Flipkart, Amazon, Myntra, Ajio). This is the segment where catalogue volumes are large enough that manual operations are expensive, but the business is not so large that it already runs a deep-learning team in-house.

---

## Task 2 — Business Problem

### What problem is being solved?

The catalogue operations team receives a daily stream of new product images from sellers, designers, and warehouses — between **a few hundred and a few thousand SKUs per day** for a typical mid-market retailer. Every product image must be tagged with a structured set of attributes before it goes live on the storefront:

- **Category** — apparel, footwear, accessories, home, etc.
- **Sub-category** — t-shirts, dresses, sneakers, handbags, etc.
- **Colour** — primary and secondary colours.
- **Pattern** — solid, striped, floral, printed, embroidered.
- **Occasion / use** — casual, ethnic, formal, party, sports.
- **Material** — cotton, denim, leather, polyester (best-effort, from visuals).

These attributes drive the storefront's filters, search results, category pages, and the recommendation engine. If they are wrong, sloppy, or inconsistent, the customer cannot find the product, the recommendation engine pairs it with the wrong neighbours, and SEO suffers.

Today this is done **manually by a catalogue operations team** — usually a mix of in-house leads and a third-party BPO. A tagger looks at the image, fills out a form, and moves on.

### Who are the users / stakeholders?

| Stakeholder | What they care about |
|---|---|
| **Catalogue operations** | Throughput per tagger, accuracy, training new hires. |
| **Merchandising team** | Coverage of attributes (especially "occasion" and "style") so they can build curated collections. |
| **Search & discovery engineering** | Consistent tags across the corpus so filters and search work. |
| **Sellers / brands** | Fast time-to-listing (every day a SKU sits ungated is lost revenue). |
| **Customers** | Finding what they're looking for — visual search, "more like this", accurate filters. |
| **Marketplaces (Flipkart / Myntra / Ajio)** | Listing teams cross-listing on marketplaces need parity tags. |

### Current manual process

1. Seller / warehouse uploads images + a minimal set of metadata (title, MRP, SKU code).
2. Tagger opens the SKU in an internal tool, looks at the photos, and fills out 6-15 dropdowns / checkboxes.
3. A QA reviewer spot-checks a sample (~10%) for accuracy.
4. SKU goes live.
5. Search and discovery tooling indexes the tagged record overnight.

### Limitations of the current process

- **Slow.** A skilled tagger handles ~80-150 SKUs per hour depending on complexity. With 2000+ new SKUs/day this needs ~15 tagger-hours per day, every day.
- **Inconsistent.** Different taggers disagree on "occasion" or "style" categories — there is no ground-truth for these in the same way as colour.
- **Backlog-prone.** A festival-season surge can put SKUs in a queue for 2-3 days before they go live.
- **Expensive.** BPO tagging at ₹3–₹8 per SKU adds up to ₹6,000–₹16,000 per day for a 2000-SKU/day retailer (₹2-6L/month).
- **Attribute coverage gaps.** Taggers fill out the mandatory fields and skip optional ones, so "occasion", "style", and "fabric pattern" coverage is poor.
- **Visual search is unavailable** without dense image embeddings — the company cannot offer "show me products that look like this" on the storefront, which is now a competitive baseline (Google Lens has trained customers to expect it).

---

## Task 3 — AI Task Type

**Primary: Image classification (multi-label, multi-attribute).**
Each product image has multiple labels at once — a green floral cotton kurta is `category=apparel`, `sub_category=kurta`, `primary_colour=green`, `pattern=floral`, `material=cotton`, `occasion=ethnic`. This is a classic multi-task classification problem with one image input and multiple categorical heads.

**Secondary: Image similarity search (embedding-based retrieval).**
Once the model is trained, the penultimate dense layer gives a ~512-dim embedding per product image. Storing embeddings in a vector index (FAISS, pgvector, OpenSearch k-NN) lets us answer "find products that look like this one" in milliseconds — for visual search on the storefront, for "more like this" widgets, and for de-duplicating near-identical SKUs sent by different sellers.

**Why this task type fits.**
- The input is unstructured pixel data — exactly what CNNs are designed to handle.
- The required outputs are categorical labels, which is what a classification head produces.
- Different attributes (colour vs occasion vs material) have very different difficulty levels — multi-head learning shares the visual representation while letting each head specialise.
- The same trained backbone solves both the tagging problem and the search problem; you do not need separate models.

Alternative framings that were considered and rejected:
- **Object detection** — overkill. Product photos already isolate the product against a clean background; bounding boxes add no value.
- **OCR / text classification of product titles** — useful as a *complement* but cannot solve the colour/pattern/style attributes, which the title rarely mentions.
- **Pure similarity learning (e.g. triplet loss only)** — better embeddings but loses the explicit tags merchandising needs.

---

## Task 4 — Data Requirement Plan

### Type of data

**Unstructured image data**, plus structured tabular metadata per SKU.

| Item | Format | Source |
|---|---|---|
| Product images | JPEG / PNG, typically 800×800 or larger, white-background catalog photos | Sellers' uploads, retailer's photography studio |
| Existing tags | Structured CSV / database export: category, sub-category, colour, pattern, occasion, material | Retailer's catalog DB (the labels are already there from manual tagging) |
| SKU metadata | Title, brand, MRP, dimensions | Catalog DB |
| Click-through / purchase signals (later iteration) | Logs | Web/app analytics |

### Input features

- **Primary input:** product image (resized to 224×224 or 384×384, normalised to ImageNet mean/std).
- **Optional auxiliary text input:** product title — fused into the model as a side feature (later iteration). Not required for v1.

### Target variables / labels

A set of categorical heads, each with its own vocabulary:

- `category` (~10 classes)
- `sub_category` (~80 classes, hierarchical under category)
- `primary_colour` (~15 classes — red, blue, green, black, white, beige, …)
- `pattern` (~10 classes — solid, striped, floral, printed, checkered, …)
- `occasion` (~8 classes — casual, formal, ethnic, party, sports, …)
- `material` (~12 classes, where visually inferable)

### Data collection method

- **Bootstrap from existing catalog.** Most mid-market retailers already have 200K–2M historically tagged SKUs in their catalog DB. That is the training set — no new labelling pass needed for v1.
- **Active-learning loop for hard cases.** A small QA team labels the cases the model is least confident about, prioritised by SKU traffic. This is much cheaper than full re-tagging.
- **Seasonal refresh.** Fashion drifts. Re-train every 3–6 months with the latest tagged data so the model picks up new patterns (new prints, new occasion sub-categories, new material types).

### Data quality risks

| Risk | Mitigation |
|---|---|
| **Tag noise.** Historical tags were created by many different taggers with shifting guidelines. | Per-attribute majority-vote across duplicate SKUs; explicit "low-confidence" exclusion before training. |
| **Class imbalance.** Some categories (saris) have 100× the data of others (formal-shoes). | Class-balanced sampling, per-class loss weighting, focal loss for the long tail. |
| **Visual variability.** Studio shots vs lifestyle / model shots produce different backgrounds. | Augmentation (random crop, colour jitter, background swap), plus a "shot-type" auxiliary head so the model can specialise. |
| **Brand watermarks / packaging text.** Risks the model learning the wrong shortcut (predicting "Adidas" → "sportswear" from logo not garment). | Watermark detection step before training; data audit for shortcut features. |
| **Distribution shift over time.** New trends arrive (e.g. "co-ord set" became a sub-category in 2023). | Quarterly retraining, monitored drift metrics, ability to add new label classes without retraining from scratch (open-set / extensible head). |
| **Demographic representation.** If lifestyle shots over-represent one body type or skin tone, downstream recommendations inherit the bias. | Audit the training distribution; for the "model wearing" cases, ensure representation across skin tones and body types. |

---

## Task 5 — Model Recommendation

**Recommended architecture: transfer-learning CNN with a shared backbone and multiple classification heads.**

```
                       ┌─────────────────────────────────────────────┐
                       │                                             │
[224×224 RGB image] ──▶│   Pre-trained CNN backbone                  │
                       │   (EfficientNet-B0 or MobileNetV3-Large)    │
                       │   ImageNet weights, fine-tuned              │
                       │                                             │
                       └────────────────────┬────────────────────────┘
                                            │
                                            │ 1280-dim feature vector
                                            ▼
                       ┌─────────────────────────────────────────────┐
                       │   Global Average Pool + Dense(512) + ReLU   │  ← reused as
                       │   ← stored as the 512-dim search embedding  │    embedding
                       └────────────────────┬────────────────────────┘
                                            │
              ┌────────────┬────────────┬───┴────────┬────────────┬────────────┐
              ▼            ▼            ▼            ▼            ▼            ▼
        ┌─────────┐  ┌──────────┐  ┌──────────┐  ┌─────────┐  ┌──────────┐  ┌──────────┐
        │category │  │sub_cat   │  │colour    │  │pattern  │  │occasion  │  │material  │
        │softmax  │  │softmax   │  │softmax   │  │softmax  │  │softmax   │  │softmax   │
        │  (10)   │  │  (80)    │  │  (15)    │  │  (10)   │  │  (8)     │  │  (12)    │
        └─────────┘  └──────────┘  └──────────┘  └─────────┘  └──────────┘  └──────────┘
```

### Why this architecture?

- **Transfer learning is the right starting point.** EfficientNet-B0 and MobileNetV3 are pre-trained on ImageNet (1.2M images, 1000 classes) and already encode rich visual features — edges, textures, fabric-like patterns. Fine-tuning on a catalogue of a few hundred thousand product images converges in days, not weeks, and reaches accuracies that a CNN trained from scratch would need millions more images to match.
- **Multi-head design.** A shared backbone learns a single rich representation; each head specialises in one attribute. This is much cheaper than training six separate CNNs and forces consistency between attributes (the same garment cannot be "saree" but "sneakers").
- **The 512-dim bottleneck doubles as the visual search embedding.** No second model needed — index that vector in FAISS / pgvector / OpenSearch k-NN and visual search is one near-neighbour query away.
- **EfficientNet-B0 / MobileNetV3 specifically** — small enough to serve on CPU at 50-100ms per image, big enough to be accurate. For a retailer with thousands of new SKUs per day, this latency/accuracy point matters more than chasing a few extra accuracy points with a larger backbone.

### Alternatives considered

- **Vision Transformer (ViT)** — competitive accuracy, but heavier to serve and needs more data to fine-tune well. Worth revisiting in v2 once the data flywheel is going.
- **CLIP-style image–text dual encoders** — would let the team add new tag vocabulary without retraining, by encoding the tag string. Compelling for a v2 to handle long-tail attributes and seasonal trends.
- **Multi-modal fusion (image + title)** — improves accuracy 3-5%, especially for material and brand attributes that are sometimes in the title. Best added in v2 once the v1 image-only model is in production.

---

## Task 6 — Evaluation Plan

Evaluation has to be split between **technical metrics** (does the model do its job?) and **business metrics** (does deploying it move the numbers operations cares about?). Both matter and they don't always move together.

### Technical metrics — per attribute head

Reported on a held-out test set drawn from a different time window than training (to catch trend drift):

| Metric | Why it matters |
|---|---|
| **Top-1 accuracy** | Headline number for category and sub-category. |
| **Top-3 accuracy** | What matters for human-in-the-loop tagging — if the tagger sees the right answer in the top 3 suggestions, they only click instead of typing. |
| **Macro F1** | Catches long-tail performance; an 80-class sub-category head can hide poor performance on rare classes inside a high accuracy. |
| **Per-class precision / recall** | The merchandising team cares specifically about precision on "ethnic" / "formal" / "party" since those drive curated collections. |
| **Embedding retrieval mAP@10** | For the visual search head. Held-out triplets: query → ground-truth nearest neighbours. |

### Business metrics

These are what operations and merchandising will actually track once the system is in production:

| KPI | Baseline (manual) | Target with AI | Why |
|---|---|---|---|
| **Manual processing hours per day** | ~15 tagger-hours | < 5 (only review, not authoring) | Time saved is the primary cost story. |
| **Average tagging resolution time per SKU** | ~25–35 hours (queue + tag) | < 4 hours (auto-tag → optional QA) | Faster time-to-listing = faster revenue. |
| **Tagger error rate (caught at QA)** | ~7-10% | < 3% | Consistency benefit of a single model vs many humans. |
| **Search-driven conversion rate** | Current | +5-10% | Better tags + visual search both lift this. |
| **% of SKUs with full attribute coverage** | ~60% (optional fields skipped) | > 95% | Model fills every head, every time. |
| **Customer-reported "wrong category" rate** | Current | -50% | Better category accuracy reduces customer frustration. |

The provided `business_kpi_sample.csv` is exactly this shape — monthly processing hours, resolution time, error rate, CSAT, monthly cases. The AI deployment will be tracked against the same columns so before/after deltas are visible.

### Possible failure cases

1. **Confident wrong predictions** on out-of-distribution images (e.g. a new product type the model has never seen — "smart rings" when the model was trained pre-2023). The model will confidently classify it as the nearest known class. **Mitigation:** confidence threshold + open-set detection; below the threshold, route to human review.
2. **Shortcut learning.** Model predicts "sportswear" because the photo background is grey, not because the garment is a sports garment. **Mitigation:** background augmentation; Grad-CAM audits on a sample of predictions to confirm the model is looking at the garment, not the background.
3. **Visual search returns near-duplicates instead of "similar" products.** Same SKU shot from a different angle becomes its own top-1 result. **Mitigation:** de-duplicate by SKU before serving search results; tune the embedding loss to reward "same category, different SKU" over "same SKU".
4. **Distribution shift on festive collections.** September-October sari rush; the model may not have enough training examples of the latest prints. **Mitigation:** quarterly retraining; flag low-confidence festive SKUs for priority manual review.

### Human review / validation process

- **Pre-launch:** Run the model on the last 30 days of catalog and compare its predictions to the human tags. Operations leads spot-check the disagreements; some "model errors" will turn out to be "tagger errors".
- **Launch phase (first 8 weeks):** All predictions are *suggestions*, not final. The tagger sees the top-3 suggestions per attribute and clicks through. The system measures click-through rate per attribute, per class.
- **Steady state:** High-confidence predictions go through automatically; low-confidence predictions are routed to a human reviewer. The confidence threshold is tuned to keep the post-AI error rate below the pre-AI manual error rate.
- **Continuous evaluation:** Weekly sample of 200 random tagged SKUs is double-checked by a senior tagger. Drift triggers retraining.

---

## Task 7 — Responsible AI Considerations

### Bias in data

- **Demographic bias in lifestyle / model shots.** If 80% of the training images for "casual wear" feature one body type or skin tone, the model may underperform on visually different products. Concretely: the same kurta on different models may produce different "occasion" predictions if the model has learned to use the model's appearance as a shortcut. **Mitigation:** audit the training distribution by visible attributes; oversample under-represented groups; the model should be looking at the garment, not the person — verify with Grad-CAM.
- **Regional / cultural bias.** "Ethnic wear" is heavily skewed toward North Indian silhouettes in many catalog datasets. Sarees from Bengal, Tamil Nadu, and Kerala have visually distinct patterns that an under-trained model may misclassify or under-tag. **Mitigation:** stratify the training set by region of origin; track per-region accuracy; build relationships with regional sellers to bootstrap training data.
- **Brand bias.** Bigger brands have more (and higher-quality) catalog images, so the model learns their visual conventions disproportionately. Smaller sellers' SKUs may get systematically lower-confidence predictions. **Mitigation:** track confidence distribution by brand size; do not let confidence-based routing become a tax on small sellers.

### Incorrect predictions

A wrong "category" tag means the customer never sees the product — it is invisible search-wise. A wrong "occasion" tag means the recommendation engine pairs it with the wrong neighbours. Both have a direct revenue cost to the seller and a discovery cost to the customer.

**Mitigation:** confidence thresholds; human-in-the-loop for low-confidence predictions; explicit precision targets per attribute (not just overall accuracy); ability for sellers to dispute and correct tags via the seller portal, with corrections flowing back into training data.

### Privacy concerns

- The system processes **product images**, not customer images. Privacy risk is low compared to most other retail ML applications.
- Lifestyle / model shots include human faces. The model **should not** be trained to recognise people. Architecturally, this is achieved by training only on the classification heads — there is no face-identification head. Faces in training images are incidental; we should not store them as embeddings or use them as features.
- Visual search on the *customer-uploaded* image side (a customer uploads a photo of an item they want to find) opens a new privacy surface — the uploaded photo may contain the customer or their home. **Mitigation:** uploaded customer images are never persisted beyond the search request; embeddings are computed in memory and discarded. Documented in the privacy policy.

### Over-reliance on AI

The biggest operations risk is the catalogue team gradually trusting the model too much — clicking "accept" without looking, especially during busy festive periods.

**Mitigation:**
- Keep a regular QA sample (200 SKUs/week) reviewed by a senior tagger regardless of model confidence.
- Surface per-attribute confidence to the tagger explicitly — not just a single score.
- Quarterly "model audit" report shared with merchandising and operations leadership.

### Impact on users

- **Catalogue taggers (BPO and in-house).** The role shifts from authoring tags to reviewing AI suggestions. Job count may shrink. This is a real socioeconomic concern and is explicitly acknowledged here. Mitigation at the retailer's discretion: retrain affected staff into QA/exception-handling roles where the AI cannot reach, scale gradually rather than via a sudden cutover, and be transparent about the change.
- **Sellers.** Faster time-to-listing is a clear win. Tag corrections via the seller portal are a real responsibility — sellers should be able to flag wrong tags and see them fixed quickly.
- **Customers.** Better filters, better search, visual search. Net positive.
- **Merchandising team.** Tag coverage goes from 60% to 95%, which unlocks curated collections that previously could not be assembled because too many SKUs were missing the relevant tags.

### Need for human oversight

This solution does not run unattended. The system architecture explicitly includes:
- Confidence-thresholded routing — low-confidence predictions go to humans.
- QA sampling — regardless of confidence.
- Seller-side feedback loop — corrections flow back into training data.
- Quarterly retraining with a human-reviewed validation set.
- Audit logging — every prediction is logged with its inputs, top-k outputs, confidence, and final tag (whether the human accepted, edited, or rejected).

---

## Task 8 — Final Solution Summary (One Page)

### Problem
A mid-market Indian retailer's catalogue team manually tags ~2000 new SKU images per day across six attributes (category, sub-category, colour, pattern, occasion, material). The process is slow (15+ tagger-hours/day), inconsistent (7-10% error rate caught at QA), and creates downstream search and recommendation problems. The retailer also cannot offer visual search ("find similar") on the storefront — a competitive baseline.

### Proposed AI Solution
A transfer-learning CNN with a shared backbone and per-attribute classification heads. Backbone: EfficientNet-B0 or MobileNetV3-Large pre-trained on ImageNet, fine-tuned on the retailer's tagged catalog. The penultimate 512-dim embedding doubles as a visual-search vector indexed in FAISS / pgvector. The system runs as a service called by the catalogue upload pipeline (suggestions surfaced to the tagger) and by the storefront's visual-search and "more like this" widgets.

### Required Data
Image data already exists — a few hundred thousand to a few million historically tagged SKUs in the retailer's catalog DB. No fresh labelling pass needed for v1; ongoing active learning fills gaps. Auxiliary text (product title) deferred to v2.

### Model Recommendation
EfficientNet-B0 / MobileNetV3-Large + multi-head classification + embedding bottleneck. Six softmax heads (category 10, sub-category 80, colour 15, pattern 10, occasion 8, material 12). Class-balanced sampling for the long tail. Trained with cross-entropy per head plus a small contrastive loss on the embedding for retrieval quality.

### Expected Business Impact

| KPI | Baseline | Target |
|---|---:|---:|
| Daily tagger-hours | ~15 | < 5 |
| Avg SKU tagging resolution time | ~30 hours | < 4 hours |
| Tag error rate (QA-caught) | 7-10% | < 3% |
| Attribute coverage | ~60% | > 95% |
| Search-driven conversion | baseline | +5-10% |

At a 2000 SKU/day retailer paying ₹3–8 per SKU for manual tagging, this is ₹15–40 lakh per year of direct labour savings, plus the (larger) indirect lift from better catalogue quality and visual search.

### Risks and Mitigation Plan

| Risk | Mitigation |
|---|---|
| Bias in training data (demographic, regional, brand) | Stratified audit; oversample under-represented groups; track per-segment accuracy. |
| Confident wrong predictions on out-of-distribution products | Confidence threshold + open-set routing to humans. |
| Shortcut learning (background, watermark, model appearance) | Grad-CAM audits; aggressive background augmentation; watermark stripping. |
| Distribution shift (new trends, seasonal collections) | Quarterly retraining; weekly QA sampling. |
| Over-reliance — taggers rubber-stamping AI output | Mandatory QA sampling regardless of confidence; surface per-attribute confidence explicitly. |
| Job impact on tagging staff | Acknowledged; gradual rollout; retrain into QA/exception-handling. |
| Privacy on customer-uploaded visual-search photos | Ephemeral processing — embeddings only, no persistence. |

---

*Diagram: `diagrams/solution_architecture.png`.*
