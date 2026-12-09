# Property Price Predictor: technical and responsible-AI report

*Prepared for IntelliGen as part of the interview assessment.*

## 1. Problem and approach

Estate agents, lenders and property investors value homes every day. A manual valuation takes a surveyor's time and
gives one number with no stated uncertainty. Our tool uses **four AI techniques** on one data set, each answering a
business question:

| # | Technique | Business question |
|---|---|---|
| 1 | Regression | What is this home worth, and how sure are we? |
| 2 | Classification | Is it a Budget, Mid-market or Premium home? |
| 3 | Clustering | Which market segment does it belong to? |
| 4 | Explainable AI | Why did the model give that value? |

**Advanced element (not covered in detail in module teaching):** *conformal prediction*, used inside the regression
model to give a price range with a statistical coverage guarantee (section 3.2).

## 2. Data

Real UK sold-price data (HM Land Registry Price Paid) has price, address and date but no floor area or bedrooms, and
linking it to other sources creates personal-data obligations. We therefore built a **synthetic generator**
(`core/data.py`) for 3,000 sales across eight fictional neighbourhoods, with 13 features: area, property type,
bedrooms, bathrooms, floor area, age, EPC rating, distance to the centre and to a station, school rating, crime index,
garden and parking.

The pricing process includes realistic interactions, so models that capture non-linear effects have something to
find:
- families value good schools more than flat buyers do;
- flats near the centre carry a premium;
- crime has a threshold effect;
- gardens are worth more in the suburbs;
- older period houses carry a premium.

Each sale also has an **unrecorded condition score** and random noise, as real sales do. No model can see these, so
they set a floor on achievable error. Because we know the true process, we can check what the models learn. The
trade-off is that results on synthetic data overstate real-world accuracy (see Limitations).

**Split:** 60% training, 20% calibration (for conformal prediction), 20% test, stratified by property type.
Preprocessing lives inside scikit-learn `Pipeline`s fitted on training data only, which prevents data leakage. The
test set is used once, for the figures below.

## 3. Methods and results

### 3.1 Technique 1: Regression

All models predict log(price), so errors are proportional and predictions stay positive.

| Model | MAE | MAPE | R² | Train time |
|---|---|---|---|---|
| Ridge regression (baseline) | £27,761 | 9.23% | 0.935 | 0.1 s |
| Random forest | £31,365 | 9.99% | 0.914 | 2.7 s |
| **Gradient boosting** | £28,469 | **9.18%** | 0.929 | 1.9 s |

Gradient boosting has the lowest percentage error, but only just. The linear baseline is within 0.05 percentage
points, because most of the pricing process is multiplicative, which a log-linear model fits well. This is why a
baseline should always be included: it shows how much complexity really buys. The random forest does worst because
averaging trees cannot extrapolate to the cheapest and most expensive homes.

**Gradient boosting is used in production.** It captures the non-linear effects, needs no feature scaling, is fast,
and SHAP can explain it exactly (section 3.5).

### 3.2 Advanced element: conformal prediction

A single number such as "£310,000" hides uncertainty. **Split conformal prediction** (Vovk et al., 2005;
Angelopoulos & Bates, 2021) turns any regression model into one that gives a range with a guarantee:
P(true price in range) ≥ 1 − α. The guarantee assumes only that new homes are exchangeable with the calibration
homes; it does not assume normally distributed errors.

**Method:**
1. Fit the model on the training set.
2. Compute absolute log-residuals on the calibration set.
3. Take the ⌈(n+1)(1−α)⌉/n quantile *q*.
4. The range for a new home is predicted price × e^±q, a ±% range that suits house prices.

**Mondrian** conformal prediction calibrates each property type separately, giving a separate guarantee per type.

| 90% target | Detached | Flat | Semi | Terraced | All |
|---|---|---|---|---|---|
| One width for all (±18.1%) | 93.7% | 84.7% | 89.2% | 87.2% | 88.5% |
| Mondrian (width per type) | 95.5% | 89.5% | 88.7% | 83.8% | 88.7% |

- **Overall coverage is close to the 90% target.**
- **One width for everyone under-covers flats**, the hardest homes to value. Mondrian widens their range (±21.1%) and
  lifts their coverage to 89.5%.
- **The guarantee holds on average, not in every sample.** With 111–186 test homes per group, coverage varies by a few
  points between runs: terraced coverage moved the other way, to 83.8%. We report this rather than hide it.

### 3.3 Technique 2: Classification

Homes are labelled Budget, Mid-market or Premium using tertiles of training prices (chance accuracy ≈ 33%).

| Model | Accuracy | Macro F1 |
|---|---|---|
| **Logistic regression** | **87.5%** | **0.877** |
| Random forest | 86.0% | 0.863 |

Confusion matrix for logistic regression (rows = actual, columns = predicted):

| | Budget | Mid-market | Premium |
|---|---|---|---|
| **Budget** | 188 | 14 | 0 |
| **Mid-market** | 23 | 184 | 15 |
| **Premium** | 0 | 23 | 153 |

Errors occur only between neighbouring bands. No Budget home was called Premium or the reverse, so the classifier's
mistakes are the least harmful kind.

### 3.4 Technique 3: Clustering

K-means groups homes by size, age, location and amenities. Price is left out, so the segments describe *kinds of
home*. Features are standardised first, because K-means uses distances.

The silhouette score is low for every k (0.17 at k=2, down to 0.12 at k=8), because housing is a continuum rather than
distinct clumps. k=2 scores highest but only separates flats from houses. We chose **k=4** because those segments are
distinct enough for marketing to act on:

| Segment | Homes | Average price | Average floor area | Share flats |
|---|---|---|---|---|
| Large suburban homes | 659 | £479k | 160 m² | 0% |
| Mid-size central homes | 927 | £377k | 118 m² | 3% |
| Mid-size outer homes | 739 | £292k | 123 m² | 2% |
| Compact suburban homes | 675 | £180k | 74 m² | 85% |

PCA projects the data to two dimensions to visualise the segments. The app lets users change k and see the
trade-off.

### 3.5 Technique 4: Explainable AI (SHAP)

SHAP (Lundberg & Lee, 2017) splits each prediction into additive feature contributions using Shapley values from
cooperative game theory. We use the exact `TreeExplainer` for gradient boosting.

- **Local explanations:** each valuation shows how every feature moves the price away from the average. For a
  4-bedroom detached house in Hillcrest: floor area +41%, area +30%, property type +21%, distance to centre +5%.
  One-hot columns are summed back to their original feature, and log-scale contributions are shown as percentage
  effects so non-experts can read them.
- **Global importance** (mean |SHAP|): floor area (0.23), area (0.17) and property type (0.09) lead, followed by crime
  and school rating. This matches how the data was generated, which is evidence the model learned real structure
  rather than noise.
- **Verified:** a unit test checks that the SHAP contributions add up exactly to the model's prediction.

## 4. Responsible AI

### 4.1 Fairness audit (`core/fairness.py`)

The model never sees the deprivation flag. However, area, crime and school ratings correlate with it (they act as
proxies), so removing the column cannot by itself guarantee fairness. We therefore measure outcomes.

| Grouping | Disparity ratio (worst ÷ best MAPE) | Result |
|---|---|---|
| Deprivation | 1.19 (10.1% vs 8.6%) | Within threshold (1.25), but close |
| Area | 1.41 (Northfield 10.4% vs Riverside 7.3%) | **Flagged** |
| Property type | 1.28 (flats 10.5% vs detached 8.2%) | **Flagged** |

Valuations in more deprived areas are **less accurate**, though not systematically biased (average bias +1.0% vs
+0.2%). Lower-priced homes carry more unexplained variation relative to their price, so owners there get less
reliable valuations: a quality-of-service harm. In a lending setting, less reliable valuations in poorer areas could
mean worse mortgage outcomes for those homeowners.

**Mitigations:**
- show ranges, not single values (Mondrian ranges are wider where the model is less sure);
- collect more data in under-served areas and for flats;
- monitor these metrics after deployment;
- keep a qualified surveyor in the loop for lending decisions.

### 4.2 Ethical issues

- **Bias and feedback loops.** Valuations influence asking prices, which become future training data. A model that
  under-values an area can push its prices down over time ("digital redlining").
- **Transparency and contestability.** Every valuation shows SHAP reasons and a range, so a homeowner can challenge
  it ("my extension isn't counted").
- **Automation bias.** People tend to over-trust confident numbers. A range and a clear disclaimer reduce this.
- **Accountability.** A model card on the *Responsible AI* page states intended use, out-of-scope uses and known
  limits (Mitchell et al., 2019).

### 4.3 Legal issues (UK/EU)

- **UK GDPR and the Data Protection Act 2018.** An address linked to a sale price is personal data. Real deployment
  needs a lawful basis, data minimisation, retention limits and a Data Protection Impact Assessment. Article 22 limits
  solely automated decisions with legal or similarly significant effects, such as a mortgage refusal, so a human must
  stay in the loop. Synthetic data avoids these issues during development.
- **Equality Act 2010.** Indirect discrimination through proxies such as area can be unlawful where it
  disadvantages a protected group. The fairness audit is the start of the evidence needed.
- **FCA Consumer Duty.** Valuations used in selling financial products must not mislead customers.
- **Professional standards.** Formal UK valuations follow the RICS "Red Book". This tool supports, but does not
  replace, a regulated valuer.
- **EU AI Act (2024).** Creditworthiness assessment of individuals is high-risk. A valuation tool feeding lending
  decisions in the EU would need risk management, logging, documentation and human oversight. The UK is following a
  sector-regulator approach rather than a single AI law.
- **Intellectual property.** Scraping property portals usually breaches their terms and can infringe database rights.
  Licensed data is needed.

### 4.4 Environmental issues

Training every model took about **7 seconds** on a laptop CPU: roughly **0.09 Wh, or 0.01 g CO₂e** (assuming 45 W and
0.15 kg CO₂e/kWh for the UK grid). Choosing small, efficient models for tabular data is itself an environmental
decision. By contrast, training a large language model uses hundreds to thousands of MWh, each generative AI query
uses far more energy than a classical prediction, and data centres consume water for cooling. Good practice for
IntelliGen:

- start with the simplest model that meets the need (our linear baseline is within 0.05 points of the best);
- cache trained models rather than retraining (the app does this);
- choose cloud regions with low-carbon electricity;
- measure emissions with tools such as CodeCarbon.

## 5. Business benefits

- **Speed and scale.** Instant indicative valuations for lead generation, portfolio revaluation and pricing advice.
- **Trust.** A range with stated coverage, plus reasons, is easier for customers and regulators to accept than a bare
  number.
- **Targeted marketing.** Segments and price bands let agents tailor campaigns and route enquiries.
- **Risk management.** Built-in fairness and coverage checks support regulatory compliance.
- **Low running cost.** It runs on a laptop CPU, with no GPU or paid API.

## 6. Tools and development environment

### 6.1 With and without an IDE

The project was developed in **VS Code**. Every feature also runs from a plain terminal (`python cli.py train`,
`python cli.py value …`, `python cli.py segments`, `python -m unittest discover tests`), and the web app starts with
`streamlit run app.py`.

| | IDE (VS Code, PyCharm) | Plain terminal and editor |
|---|---|---|
| Advantages | Debugger and breakpoints, autocomplete, linting, refactoring, Git integration, notebooks, AI assistants built in | Works on any server or container over SSH; scriptable and reproducible; nothing hidden; low resource use |
| Disadvantages | Heavy; configuration can hide what is really running ("works in my IDE"); learning curve | No visual debugging; typos are easier to make; slower navigation of large code bases |

Production ML jobs normally run headless (scheduled retraining, CI pipelines, cloud containers), so the CLI matters as
much as the IDE.

### 6.2 Code generation tools

AI coding assistants (GitHub Copilot, Claude Code, ChatGPT) were used to help build this project. **Group members
should state their own use here, in line with Sheffield Hallam's academic integrity policy.**

**Benefits for IntelliGen:**
- faster scaffolding and boilerplate;
- quick recall of library APIs;
- drafts of tests and documentation;
- help explaining unfamiliar code.

**Limitations and drawbacks:**
- **Plausible but wrong code.** Testing caught real errors during this project, such as an encoder setting rejected
  by scikit-learn and a slow, memory-hungry search step that crashed the first version.
- **Out-of-date APIs.** Library interfaces change faster than a model's training data.
- **Security risks.** Generated code can contain vulnerabilities, or name packages that do not exist and could be
  registered by attackers ("slopsquatting").
- **Licensing and IP.** Suggestions may reproduce licensed code.
- **Data leakage.** Pasting client code or data into external tools may breach confidentiality.
- **Skills atrophy.** Over-reliance weakens developers' own skills.

**Mitigations:** human review, automated tests, pinned dependencies, enterprise tools with data-retention controls,
and a clear policy on what may be shared.

### 6.3 Cloud deployment (future work)

The app can be deployed to Streamlit Community Cloud, Azure App Service or AWS App Runner. For production, training
could move to a managed ML service (Azure ML, Vertex AI, SageMaker) with experiment tracking, a model registry and
monitoring for data drift.

## 7. Limitations and next steps

- **Synthetic data.** Accuracy on real data will be lower. The next step is to train on licensed real data, such as
  Land Registry prices joined to EPC register floor areas.
- **No property condition or interior quality.** This is the largest source of unexplained error. Photos or listing
  text could add it later.
- **No time dimension.** House prices trend and move in cycles. Add sale dates and validate on later periods.
- **Exchangeability.** The conformal guarantee breaks if the market shifts. Recalibrate regularly and monitor coverage.

## References

- Angelopoulos, A. & Bates, S. (2021). *A gentle introduction to conformal prediction and distribution-free
  uncertainty quantification.* arXiv:2107.07511.
- Lundberg, S. & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *NeurIPS*.
- MacQueen, J. (1967). Some methods for classification and analysis of multivariate observations. *Proc. 5th Berkeley
  Symposium*.
- Mitchell, M. et al. (2019). Model cards for model reporting. *FAT\**.
- Pedregosa, F. et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12.
- Rousseeuw, P. (1987). Silhouettes: a graphical aid to the interpretation and validation of cluster analysis.
  *Journal of Computational and Applied Mathematics*, 20.
- Vovk, V., Gammerman, A. & Shafer, G. (2005). *Algorithmic Learning in a Random World.* Springer.
- ICO (2023). *Guidance on AI and data protection.* Information Commissioner's Office.
- European Union (2024). Regulation (EU) 2024/1689 (Artificial Intelligence Act).
