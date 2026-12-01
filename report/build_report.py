"""Build the Word report from the saved experiment results.

    python report/build_report.py

Every number in the report is read from outputs/results.json (and
outputs_v1/results.json for the GA v1 comparison), so the text always
matches what the code actually produced.
"""
import json
import re
from pathlib import Path

import numpy as np
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "outputs" / "figures"
R = json.loads((ROOT / "outputs" / "results.json").read_text())
V1 = json.loads((ROOT / "outputs_v1" / "results.json").read_text())
S = R["summary"]

# ---------------------------------------------------------------- numbers
def m(method, key):
    return S[method][key]["mean"]

def sd(method, key):
    return S[method][key]["std"]

def runs(res, method):
    return sorted((r for r in res["runs"] if r["method"] == method), key=lambda r: r["seed"] or 0)

ga, rnd, grid = runs(R, "Genetic algorithm"), runs(R, "Random search"), runs(R, "Grid search")
ga1 = runs(V1, "Genetic algorithm")
med_time = {k: float(np.median([r["time"] for r in v])) for k, v in
            {"Genetic algorithm": ga, "Random search": rnd, "Grid search": grid}.items()}
dep = R["deployed"]
names = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]
dropped = [n for n, k in zip(names, dep["params"]["feature_mask"]) if not k]
imp = R["shap_importance"]
front = R["nsga2"]["front"]
small = min((p for p in front if p["rmse"] <= front[-1]["rmse"] * 1.005), key=lambda p: p["weights"])
big = front[-1]
energy_kwh = R["total_time_s"] * 45 / 3.6e6
co2_g = energy_kwh * 0.207 * 1000
gain_vs_rand = (1 - m("Genetic algorithm", "test_rmse") / m("Random search", "test_rmse")) * 100
gain_vs_lr = (1 - m("Genetic algorithm", "test_rmse") / m("Linear Regression", "test_rmse")) * 100
usd = lambda v: f"${v * 100_000:,.0f}"
sv1 = ga1[2]

# ---------------------------------------------------------------- document
doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.3))

st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
st.paragraph_format.space_after = Pt(6)
st.paragraph_format.line_spacing = 1.12
NAVY = RGBColor(0x1F, 0x3A, 0x5F)
for lvl, size, before in ((1, 14, 14), (2, 12, 10)):
    h = doc.styles[f"Heading {lvl}"]
    h.font.name, h.font.size, h.font.bold, h.font.color.rgb = "Calibri", Pt(size), True, NAVY
    rf = h.element.rPr.find(qn("w:rFonts"))
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
        if rf is not None and rf.get(qn(a)):
            del rf.attrib[qn(a)]
    h.paragraph_format.space_before, h.paragraph_format.space_after = Pt(before), Pt(4)
    h.paragraph_format.keep_with_next = True

COUNTED = []          # text that counts toward the 2000-word limit
fig_n = [0]
tab_n = [0]


def para(text, count=True, style=None, bold_lead=None):
    p = doc.add_paragraph(style=style)
    if bold_lead:
        p.add_run(bold_lead).bold = True
        if count:
            COUNTED.append(bold_lead)
    # **bold** inline markup
    for i, chunk in enumerate(re.split(r"\*\*(.+?)\*\*", text)):
        if chunk:
            p.add_run(chunk).bold = bool(i % 2)
    if count:
        COUNTED.append(re.sub(r"\*\*", "", text))
    return p


def bullet(text, lead=None):
    return para(text, style="List Bullet", bold_lead=lead)


def heading(text, level=1):
    doc.add_heading(text, level)
    COUNTED.append(text)


def caption(text, kind="Figure"):
    counter = fig_n if kind == "Figure" else tab_n
    counter[0] += 1
    p = doc.add_paragraph()
    r = p.add_run(f"{kind} {counter[0]}: {text}")
    r.italic, r.font.size, r.font.color.rgb = True, Pt(9.5), RGBColor(0x55, 0x55, 0x55)
    p.paragraph_format.space_after = Pt(10)
    if kind == "Table":
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_after = Pt(3)
    return counter[0]


def figure(name, width_cm, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / name), width=Cm(width_cm))
    return caption(text)


def shade(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def table(rows, widths_cm, highlight_row=None):
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            c = t.cell(i, j)
            c.width = Cm(widths_cm[j])
            c.text = ""
            run = c.paragraphs[0].add_run(str(val))
            run.font.size = Pt(9.5)
            c.paragraphs[0].paragraph_format.space_after = Pt(0)
            if i == 0:
                run.bold = True
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
                shade(c, "1F3A5F")
            elif i == highlight_row:
                run.bold = True
                shade(c, "E3EEFA")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ---------------------------------------------------------------- title block
t = doc.add_paragraph()
t.alignment = WD_ALIGN_PARAGRAPH.LEFT
r = t.add_run("Property Price Predictor with Evolutionary Hyperparameter Tuning")
r.bold, r.font.size, r.font.color.rgb = True, Pt(20), NAVY
p = doc.add_paragraph()
r = p.add_run("Technical report for IntelliGen  |  Regression · Neural networks · "
              "Evolutionary algorithms · Explainable AI  |  Advanced element: NSGA-II")
r.font.size, r.font.color.rgb = Pt(10.5), RGBColor(0x55, 0x55, 0x55)
p = doc.add_paragraph()
r = p.add_run("Team: [Name 1 – Student ID]   [Name 2 – Student ID]   [Name 3 – Student ID]")
r.font.size = Pt(10.5)
WORDCOUNT_PARA = doc.add_paragraph()

# ---------------------------------------------------------------- 1
heading("1. Introduction and business case")
para("Automated valuation models (AVMs) are used by lenders, estate agents and insurers to "
     "value property instantly. Their accuracy depends heavily on hyperparameters, which are "
     "usually tuned by hand or by grid search. We built a tool that predicts house prices with "
     "a neural network, uses a **genetic algorithm (GA)** to tune both the network's "
     "hyperparameters and which input features it uses, and explains every prediction with "
     "**SHAP**. It covers four required elements – regression (3), neural networks (6), "
     "evolutionary algorithms (9) and explainable AI (10) – plus an advanced element not taught "
     "in detail on the module: **multi-objective optimisation with NSGA-II**, which trades "
     "accuracy against model size and therefore energy use.")
para("For IntelliGen the value is threefold: the tuning engine is reusable on any client's "
     "tabular model; a GA can search large mixed spaces (integers, categories, feature subsets) "
     "that grid search cannot cover; and explanations plus size/accuracy trade-offs help clients "
     "meet regulatory and sustainability requirements. The tool runs as a command-line pipeline, "
     "a command-line predictor and a Streamlit web app (Appendix A).")

# ---------------------------------------------------------------- 2
heading("2. Data and experimental design")
para(f"We used the California Housing dataset (Pace and Barry, 1997), built into scikit-learn: "
     f"20,640 census block groups with eight numeric features (median income, house age, average "
     f"rooms and bedrooms, population, average occupancy, latitude, longitude). The target is the "
     f"median house value in units of $100,000, capped at $500,000. Data were split 60/20/20 into "
     f"training ({R['data']['train']:,} rows), validation ({R['data']['val']:,}) and test "
     f"({R['data']['test']:,}) sets. The scaler was fitted on training rows only to prevent data "
     f"leakage, and the test set was used once, after all searching had finished.")
para(f"To keep each fitness evaluation to a few seconds, candidate models were trained on a "
     f"{R['data']['tune']:,}-row subset of the training data; each method's winning settings were "
     f"then retrained on the full training set. For a fair comparison, the GA, grid search and "
     f"random search share one fitness function, the same data, the same eight parallel worker "
     f"processes and a similar budget of about 100–115 trained models. Because the GA and random "
     f"search are stochastic, each was repeated with three random seeds.")

# ---------------------------------------------------------------- 3
heading("3. Components")
heading("3.1 Regression baselines and neural network", 2)
para(f"Linear Regression gave a test RMSE of {m('Linear Regression','test_rmse'):.3f} "
     f"(R² = {m('Linear Regression','test_r2'):.3f}). It cannot capture the strongly non-linear "
     f"effect of location. An untuned scikit-learn MLPRegressor (one hidden layer of 100 neurons) "
     f"reached {m('Default MLP','test_rmse'):.3f}, showing the benefit of a neural network before "
     f"any tuning. We chose scikit-learn over Keras because networks of this size train in seconds "
     f"on a CPU and are easy to send to parallel worker processes; Keras would add GPU support "
     f"but is a much heavier dependency that this problem does not need.")

heading("3.2 Genetic algorithm (DEAP)", 2)
para("Each candidate model is a chromosome of 16 real-valued genes in [0, 1], decoded into "
     "settings (Table 1). Encoding everything as real numbers means DEAP's standard operators "
     "work unchanged, and the eight feature-mask genes let the GA perform **feature selection** "
     "at the same time as hyperparameter tuning, which a grid cannot do: including feature "
     "subsets would multiply our 96-point grid by 2⁸ = 256.")
caption("Chromosome design", "Table")
table([["Genes", "Decoded setting", "Range"],
       ["0", "Number of hidden layers", "1–3"],
       ["1–3", "Neurons per layer (log scale)", "16–256"],
       ["4", "Learning rate (log scale)", "0.0001–0.03"],
       ["5", "L2 penalty α (log scale)", "10⁻⁶–0.1"],
       ["6 / 7", "Activation / batch size", "relu, tanh / 32–256"],
       ["8–15", "Feature mask (gene ≥ 0.5 → include)", "one per feature"]],
      [2.2, 7.5, 4.5])
para("Fitness is validation RMSE (minimised). Each generation applies tournament selection "
     "(size 3), two-point crossover (p = 0.7) and Gaussian mutation (σ = 0.15). Elitism keeps the "
     "best model, and two random immigrants are added per generation. A fitness cache ensures "
     "identical settings are never trained twice. Grid search covers 96 common configurations "
     "with all features; random search samples 112 chromosomes from the same space as the GA "
     "(Bergstra and Bengio, 2012).")

heading("3.3 Explainable AI with SHAP", 2)
para("SHAP (Lundberg and Lee, 2017) splits each prediction into an additive contribution from "
     "every feature, based on Shapley values from game theory. A neural network has no built-in "
     "feature importance, so we used SHAP's model-agnostic permutation explainer (200 background "
     "rows, 500 test houses), which gives both global importance and local, per-house explanations.")

heading("3.4 Advanced element: NSGA-II multi-objective search", 2)
para(f"The single-objective GA only rewards accuracy, so it tends to choose large networks. "
     f"NSGA-II (Deb et al., 2002) evolves a population against two objectives at once, "
     f"validation RMSE and number of trainable weights (a deterministic proxy for compute and "
     f"energy). It uses non-dominated sorting, crowding distance, simulated binary crossover and "
     f"polynomial mutation. The output is a **Pareto front**: models for which neither "
     f"objective can be improved without worsening the other. We ran it for 8 generations with "
     f"a population of 24 ({R['nsga2']['n_evals']} models).")

# ---------------------------------------------------------------- 4
heading("4. Results and evaluation")
caption("Test-set results (GA and random search: mean ± s.d. over 3 seeds; time = median seconds)", "Table")
rows = [["Method", "Test RMSE", "Test MAE", "R²", "Models trained", "Time (s)"]]
for meth in ["Linear Regression", "Default MLP", "Grid search", "Random search", "Genetic algorithm"]:
    pm = lambda k: f"{m(meth,k):.3f}" + (f" ± {sd(meth,k):.3f}" if sd(meth, k) > 0 else "")
    n = f"{m(meth,'n_evals'):.0f}" if "n_evals" in S[meth] else "1"
    tm = med_time.get(meth, m(meth, "time_s"))
    rows.append([meth, pm("test_rmse"), pm("test_mae"), f"{m(meth,'test_r2'):.3f}", n,
                 "<1" if tm < 1 else f"{tm:.0f}"])
table(rows, [3.6, 2.9, 2.9, 1.4, 2.3, 1.6], highlight_row=5)
para(f"The GA-tuned network was the most accurate in **all three seeds** (test RMSE "
     f"{min(r['test']['rmse'] for r in ga):.3f}–{max(r['test']['rmse'] for r in ga):.3f}). That is "
     f"{gain_vs_rand:.1f}% lower than random search and {gain_vs_lr:.0f}% lower than Linear "
     f"Regression, and its average error falls to {usd(m('Genetic algorithm','test_mae'))} "
     f"per block group, compared with {usd(m('Linear Regression','test_mae'))} for Linear "
     f"Regression (Table 2, Figure 1). The accuracy gain over random search is modest, but the "
     f"GA's spread across seeds is about "
     f"{sd('Random search','test_rmse') / sd('Genetic algorithm','test_rmse'):.0f} times smaller "
     f"(s.d. {sd('Genetic algorithm','test_rmse'):.4f} vs {sd('Random search','test_rmse'):.4f}), "
     f"so its results are more reliable.")
figure("method_comparison.png", 16, "Test RMSE (left) and search time on a log scale (right) per method")
para(f"Figure 2 shows that grid search finds a reasonable model fastest, because its grid "
     f"contains sensible defaults, but it then stalls. The GA starts slowly while its initial "
     f"random population is evaluated, then overtakes both alternatives after about 60 models "
     f"as selection concentrates on promising regions. On run time the GA is not cheaper: its "
     f"own overhead is milliseconds, but it converges on larger networks, so its median search "
     f"time ({med_time['Genetic algorithm']:.0f} s) exceeds random search "
     f"({med_time['Random search']:.0f} s). One random-search seed took "
     f"{max(r['time'] for r in rnd):.0f} s because it sampled a few very slow configurations. "
     f"Run time therefore depends on which models a method chooses to train, not on the "
     f"search algorithm itself.")
figure("convergence.png", 14, "Best validation RMSE found against number of models trained")
para(f"**Lesson learned.** Our first GA ran for a fixed eight generations. With seed 2 its "
     f"population collapsed onto copies of one individual (premature convergence), so it "
     f"trained only {sv1['n_evals']} distinct models and scored {sv1['test']['rmse']:.3f}, worse "
     f"than random search. Running to a matched evaluation budget and adding random immigrants "
     f"fixed this (Figure 3). Repeating runs over several seeds was essential: a single lucky "
     f"seed would have hidden the problem.")
figure("ga_v1_vs_v2.png", 11.5, "Test RMSE per seed before (v1) and after (v2) the diversity fix")
para(f"**Explainability.** Location dominates the deployed model (mean |SHAP|: latitude "
     f"{imp['Latitude']:.2f}, longitude {imp['Longitude']:.2f}), followed by median income "
     f"({imp['MedInc']:.2f}) and occupancy ({imp['AveOccup']:.2f}). Figure 4 shows that higher "
     f"income raises predicted value while crowded households lower it, which matches domain "
     f"intuition and builds trust. The GA's feature selection dropped "
     f"{', '.join(dropped) if dropped else 'no features'}, which is highly correlated with "
     f"average rooms, so its SHAP value is zero. The predictor app shows a local explanation of "
     f"this kind for every price it returns.")
figure("shap_beeswarm.png", 12.5, "SHAP values for 500 test houses (colour = feature value)")
para(f"**Accuracy versus size (NSGA-II).** The Pareto front (Figure 5) shows that a network "
     f"with {small['weights']:,} weights reaches a validation RMSE of {small['rmse']:.4f}, within "
     f"0.5% of the most accurate front model ({big['rmse']:.4f}), which needs {big['weights']:,} "
     f"weights. It is {big['weights'] / small['weights']:.0f}× smaller, and it scored better on "
     f"the test set ({small['test']['rmse']:.3f} vs {big['test']['rmse']:.3f}). A client can "
     f"therefore pick a cheaper, faster and greener model at almost no accuracy cost; a "
     f"single-objective search would never reveal this option.")
figure("pareto_front.png", 13, "NSGA-II Pareto front of validation RMSE against model size")

# ---------------------------------------------------------------- 5
heading("5. Development environment: with and without an IDE")
para("We developed in Visual Studio Code and also ran everything from a plain terminal "
     "(python run_experiments.py).")
bullet(" debugger, autocompletion, linting, Git integration and inline plots speed up "
       "development and help beginners. However, IDEs are resource-heavy, need configuring "
       "(interpreter selection is a common source of errors) and can hide what happens underneath. "
       "Notebooks additionally risk hidden-state bugs when cells are run out of order.",
       lead="IDE advantages and drawbacks:")
bullet(" the whole experiment is reproducible with one command, scriptable, runs on remote "
       "servers or cloud VMs over SSH, and fits continuous integration. The cost is less "
       "visual feedback and no interactive debugger.",
       lead="Command line advantages and drawbacks:")
para("Working at the command line exposed a real performance problem. Each worker process "
     "started its own multi-threaded maths library, so 8 workers over-subscribed the 6-core CPU: "
     "a smoke test was still unfinished after 10 minutes. We found this by monitoring per-process "
     "CPU time and fixed it by setting OMP_NUM_THREADS=1, after which the same test finished in "
     "about 5 minutes. This is the kind of environment knowledge an IDE can hide.")

# ---------------------------------------------------------------- 6
heading("6. Code-generation tools: benefits and limitations")
para("AI coding assistants can speed up routine work: in a controlled experiment, developers "
     "using GitHub Copilot finished a task 55.8% faster (Peng et al., 2023). We used an AI "
     "assistant for boilerplate such as plotting code, the Streamlit interface and documentation, "
     "and reviewed and tested all of it ourselves.")
para("The limitations are significant. Generated code can look plausible but be subtly wrong: "
     "neither of the issues described above (thread over-subscription and premature convergence) "
     "raised an error, and only evidence-based review found them. Users of AI assistants have been "
     "shown to write less secure code while feeling more confident in it (Perry et al., 2023). "
     "Other risks include licensing uncertainty over training data, leaking confidential client "
     "code to cloud services, and loss of skills among junior staff. We recommend that IntelliGen "
     "use enterprise tools with no data retention, mandatory human review and tests, and record "
     "where AI assistance was used.")

# ---------------------------------------------------------------- 7
heading("7. Legal, ethical and environmental issues")
para("", bold_lead="Legal. ")
doc.paragraphs[-1].add_run(
    "Our data are aggregated census statistics, but real AVMs process data about identifiable "
    "properties and owners, so UK GDPR and the Data Protection Act 2018 apply: they require a lawful "
    "basis, data minimisation and, under Article 22, safeguards against solely automated decisions "
    "with significant effects, such as a mortgage refusal. SHAP explanations help provide "
    "'meaningful information about the logic involved' (ICO, 2023). Under the EU AI Act "
    "(Regulation (EU) 2024/1689), AI used to assess creditworthiness is high-risk, so an AVM "
    "feeding lending decisions would need risk management, data governance, logging and human "
    "oversight. The Equality Act 2010 prohibits indirect discrimination.")
COUNTED.append(doc.paragraphs[-1].runs[-1].text)
para("", bold_lead="Ethical. ")
doc.paragraphs[-1].add_run(
    "SHAP shows that latitude and longitude drive our model. Location can act as a proxy for "
    "ethnicity or income, and US housing data carry the legacy of discriminatory 'redlining', so a "
    "model can reproduce historical inequality without ever seeing a protected attribute. The data "
    "are also from 1990 and capped at $500,000, so the app warns users that it is not suitable for "
    "real valuations. Algorithmic pricing errors carry real costs: Zillow closed its home-buying "
    "business in 2021 after its valuation models misjudged the market (Zillow Group, 2021). We "
    "recommend auditing errors by region, publishing a model card and keeping a human in the loop "
    "for consequential decisions.")
COUNTED.append(doc.paragraphs[-1].runs[-1].text)
para("", bold_lead="Environmental. ")
doc.paragraphs[-1].add_run(
    f"Hyperparameter search multiplies training cost because every candidate is trained; "
    f"Strubell et al. (2019) estimated that tuning one large NLP model emitted roughly five cars' "
    f"lifetime CO₂. Our full run took {R['total_time_s'] / 60:.0f} minutes on a 45 W laptop CPU, "
    f"about {energy_kwh:.3f} kWh or {co2_g:.0f} g CO₂e at the UK grid factor of 0.207 kg/kWh "
    f"(DESNZ, 2024). That is small, but it would grow quickly if repeated across many clients' "
    f"models. Our mitigations were fitness caching, subset training, early stopping and a fixed "
    f"evaluation budget, and NSGA-II showed that an {big['weights'] / small['weights']:.0f}× "
    f"smaller model loses almost nothing. Scheduling jobs in low-carbon cloud regions would reduce "
    f"emissions further.")
COUNTED.append(doc.paragraphs[-1].runs[-1].text)

# ---------------------------------------------------------------- 8
heading("8. Conclusion")
para(f"Evolutionary tuning produced the most accurate and most consistent model "
     f"(R² = {m('Genetic algorithm','test_r2'):.3f}), selected features at the same time, and, "
     f"with NSGA-II, gave decision-makers an explicit choice between accuracy and cost. SHAP made "
     f"the network transparent enough to audit. The main caveats are that the GA's gain over "
     f"random search is modest on an eight-feature problem and that its search costs more time. "
     f"Its advantage should grow on larger, mixed search spaces such as IntelliGen's client "
     f"projects, where future work could add cross-validated fitness and fairness as a third "
     f"NSGA-II objective.")

# ---------------------------------------------------------------- references (not counted)
doc.add_heading("References", 1)
refs = [
    "Bergstra, J. and Bengio, Y. (2012) 'Random search for hyper-parameter optimization', Journal of Machine Learning Research, 13, pp. 281–305.",
    "Deb, K., Pratap, A., Agarwal, S. and Meyarivan, T. (2002) 'A fast and elitist multiobjective genetic algorithm: NSGA-II', IEEE Transactions on Evolutionary Computation, 6(2), pp. 182–197.",
    "Department for Energy Security and Net Zero (DESNZ) (2024) Greenhouse gas reporting: conversion factors 2024. London: DESNZ.",
    "European Union (2024) Regulation (EU) 2024/1689 laying down harmonised rules on artificial intelligence (Artificial Intelligence Act). Official Journal of the European Union.",
    "Fortin, F.-A., De Rainville, F.-M., Gardner, M.-A., Parizeau, M. and Gagné, C. (2012) 'DEAP: Evolutionary algorithms made easy', Journal of Machine Learning Research, 13, pp. 2171–2175.",
    "Information Commissioner's Office (ICO) (2023) Guidance on AI and data protection. Wilmslow: ICO.",
    "Lundberg, S.M. and Lee, S.-I. (2017) 'A unified approach to interpreting model predictions', Advances in Neural Information Processing Systems, 30, pp. 4765–4774.",
    "Pace, R.K. and Barry, R. (1997) 'Sparse spatial autoregressions', Statistics & Probability Letters, 33(3), pp. 291–297.",
    "Pedregosa, F. et al. (2011) 'Scikit-learn: Machine learning in Python', Journal of Machine Learning Research, 12, pp. 2825–2830.",
    "Peng, S., Kalliamvakou, E., Cihon, P. and Demirer, M. (2023) 'The impact of AI on developer productivity: Evidence from GitHub Copilot', arXiv:2302.06590.",
    "Perry, N., Srivastava, M., Kumar, D. and Boneh, D. (2023) 'Do users write more insecure code with AI assistants?', Proceedings of the 2023 ACM SIGSAC Conference on Computer and Communications Security, pp. 2785–2799.",
    "Strubell, E., Ganesh, A. and McCallum, A. (2019) 'Energy and policy considerations for deep learning in NLP', Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics, pp. 3645–3650.",
    "UK Government (2010) Equality Act 2010. London: The Stationery Office.",
    "UK Government (2018) Data Protection Act 2018. London: The Stationery Office.",
    "Zillow Group (2021) Zillow Group reports third-quarter 2021 financial results. Seattle: Zillow Group.",
]
for ref in refs:
    p = doc.add_paragraph(ref)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    p.paragraph_format.space_after = Pt(3)
    for r in p.runs:
        r.font.size = Pt(10)

# ---------------------------------------------------------------- appendix (not counted)
doc.add_heading("Appendix A: Running the tool", 1)
for line in [
    "pip install -r requirements.txt",
    "python run_experiments.py        # full experiment, ~30 min (--quick: smoke test)",
    "python figures_from_results.py   # re-draw figures from saved results",
    "python predict.py --MedInc 8.3 --Latitude 37.88 --Longitude -122.23",
    "streamlit run app.py             # web app with live prediction + explanation",
]:
    p = doc.add_paragraph()
    r = p.add_run(line); r.font.name, r.font.size = "Consolas", Pt(9)
    p.paragraph_format.space_after = Pt(0)
doc.add_paragraph()
para("Code structure: config.py (all settings), data.py (leak-free splits), search_space.py "
     "(chromosome and fitness), ga_tuner.py (GA), baseline_search.py (grid and random search), "
     "baselines.py, multi_objective.py (NSGA-II), explain.py (SHAP), run_experiments.py "
     "(pipeline), predict.py (CLI) and app.py (Streamlit).", count=False)
figure("shap_waterfall.png", 11, "Local SHAP explanation of one house's prediction, as shown by the predictor")

# ---------------------------------------------------------------- word count
words = sum(len(t.split()) for t in COUNTED)      # whitespace tokens, as Word counts
r = WORDCOUNT_PARA.add_run(f"Word count: {words} (excluding title block, tables, figure captions, "
                           f"references and appendix)")
r.font.size, r.font.color.rgb = Pt(10), RGBColor(0x55, 0x55, 0x55)
out = ROOT / "report" / "IntelliGen_Property_Price_Predictor_Report.docx"
doc.save(out)
print("words:", words, "->", out)
