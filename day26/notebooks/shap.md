Let's build a complete, working **Random Forest + SHAP Explainable AI project**, from dataset creation to global and local explanations.

I'll use Matplotlib-compatible SHAP visualizations so you don't encounter the JavaScript `initjs()` problem with Force Plots.

We'll generate:

1. Random Forest classification model.
2. Model performance evaluation.
3. Global SHAP feature importance.
4. Global SHAP beeswarm plot.
5. Local SHAP waterfall plot.
6. Local SHAP feature contribution bar plot.
7. Explanation of multiple individual predictions.
8. Automated interpretation of results.

# **1. Install required libraries**

Run this in your VS Code terminal or Jupyter cell:

```
pip install pandas numpy scikit-learn shap matplotlib seaborn
```

# **2. Complete end-to-end Python program**

Copy this entire program into a file named `shap_explainable_ai.py` or a Jupyter notebook.

```
# ============================================================# PROJECT: EXPLAINABLE AI USING RANDOM FOREST AND SHAP# GLOBAL AND LOCAL MODEL EXPLANATIONS# ============================================================# STEP 1: IMPORT LIBRARIESimport pandas as pdimport numpy as npimport matplotlib.pyplot as pltimport seaborn as snsimport shapfrom sklearn.datasets import make_classificationfrom sklearn.model_selection import train_test_splitfrom sklearn.ensemble import RandomForestClassifierfrom sklearn.metrics import (    accuracy_score,    precision_score,    recall_score,    f1_score,    roc_auc_score,    confusion_matrix,    classification_report)# ============================================================# STEP 2: CREATE DATASET# ============================================================X, y = make_classification(    n_samples=2000,    n_features=5,    n_informative=4,
```

# **3. Understand the output: Global explanations**

Global explanation answers:

**Which features influence my model's predictions most across the dataset?**

## **A. Global SHAP bar plot**

[bar plot — SHAP latest documentation](https://images.openai.com/static-rsc-4/NPSc-JiAS6-1zfwenMsDAiU7tHD1VJig78e82gG1LBC8KI4BXlgB1aIhUVZAYiuRxYJ-uvwEZYG6nTWoV764HTWlpb_pWDNMvYYNVawC8p2zN_bZ51LPAZoV1socaFbsur2dw1f7Cuoy6vDEmYJ927pZNN5NduquXh_HLqOdMOY?purpose=inline)

[shap.readthedocs.io](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/plots/bar.html?utm_source=chatgpt.com)

Your code:

```
shap.plots.bar(shap_class1)
```

What happens internally?

SHAP calculates the average absolute contribution of each feature:

\\[ I_j=\frac{1}{N}\sum\_{i=1}^{N}|\phi\_{ij}| \\]

For example, if `support_calls` has the highest mean absolute SHAP value, it has the highest average influence on the model output.

Remember: It does not tell you whether increasing support calls increases or decreases the prediction.

## **B. Global SHAP beeswarm plot**

[Explainable AI With SHAP. From Complexity to Clarity: Exploring… | by Hakan Ateşli | Hepsiburada Data Science and Analytics | Medium](https://images.openai.com/static-rsc-4/-cl_WcSjd5g5GGbayPnFHyPKxwY4ALEy9xYjQ4CsZXlLUbVoPb8ORKjcwck6-7FWVpVGYEYZnlYaH3QW-3vI2XUreLpHfJw_SkaBDzl8ujONE8aw1DvW5wnPlfLtOitr0srRVHxdrsZ3y6HrKqycLSHkXIRCPgPOlM-kUtmp8Mk?purpose=inline)

[medium.com](https://medium.com/hepsiburada-data-science/explainable-ai-with-shap-6f629dfa6eef?utm_source=chatgpt.com)

Your code:

```
shap.plots.beeswarm(shap_class1)
```

How to interpret:

| Component     | Interpretation                        |
| ------------- | ------------------------------------- |
| Y-axis        | Features ranked by importance         |
| X-axis        | SHAP values                           |
| Red           | Higher feature values                 |
| Blue          | Lower feature values                  |
| Positive SHAP | Pushes model output towards class 1   |
| Negative SHAP | Pushes model output away from class 1 |

For example:

If red dots for `support_calls` appear mostly on the right, higher support-call values tend to push the model towards class 1.

This is a model relationship, not a causal relationship.

# **4. Understand the output: Local explanations**

Local explanation answers:

**Why did my model make this particular prediction?**

## **A. SHAP waterfall plot**

[An introduction to explainable AI with Shapley values — SHAP latest documentation](https://images.openai.com/static-rsc-4/KsvoOUxabvP-PZUCxmQhYISCZCMVt8_dJkgEhjxCfHqU_TMc5VsiGFML7psnOfs-Lr8WSXq8G2lhpvY0-rbRgYCNgh87kVtf_cV5pocqftrCtQcG3qtMszuEOt0vbTCRXhuMBP1DzygvLSFEBJvtHSKlz3IcVnZ5PoeKSvHvwPA?purpose=inline)

[shap-community.readthedocs.io](https://shap-community.readthedocs.io/en/latest/example_notebooks/overviews/An%20introduction%20to%20explainable%20AI%20with%20Shapley%20values.html?utm_source=chatgpt.com)

Your code:

```
shap.plots.waterfall(customer_shap)
```

Suppose your customer has the following hypothetical SHAP contributions:

| Feature         | Contribution |
| --------------- | ------------ |
| support_calls   | +0.18        |
| monthly_charges | +0.12        |
| tenure          | -0.09        |
| age             | +0.04        |
| contract_score  | -0.03        |

Interpretation:

- Support calls push the prediction towards class 1.
- Monthly charges also push it towards class 1.
- Tenure pushes it away from class 1.
- Contract score also pushes it away from class 1.

The waterfall visualizes how contributions move the model output from its baseline to the individual output.

**Technical note:** With the default TreeExplainer configuration for a Random Forest classifier, the SHAP values explain the model's raw output, generally class-specific log-odds. They are not necessarily probability contributions.

## **B. Local SHAP bar plot**

[SHAP (SHapley Additive exPlanations): Complete Guide to Model Interpretability - Interactive | Michael Brenndoerfer | Michael Brenndoerfer](https://images.openai.com/static-rsc-4/9MhN_30VmudWNrXoXLo8o5j0mxMlO2j1d4qmTCt6wZo4CFUSmdha23IwOT83ToHeLSu_EMcm6v0_AAA-gRziyG-DnZ6gDmAXEsmeRs-RxyPboHhrQiTgNcBO-OVeR_kYEomyCFzTYcSzMwl8AzZVYSOyGqgy9bn2ZDX-OmaF0MM?purpose=inline)

[mbrenndoerfer.com](https://mbrenndoerfer.com/writing/shap-shapley-additive-explanations-complete-guide-model-interpretability-feature-attribution?utm_source=chatgpt.com)

Your code:

```
shap.plots.bar(customer_shap)
```

This ranks features according to their absolute SHAP contribution for this individual customer.

Unlike the global bar plot, this explains just one observation.

# **5. Global vs Local: Important differences**

| Question                               | Global SHAP | Local SHAP |
| -------------------------------------- | ----------- | ---------- |
| Which feature matters most overall?    | Yes         | No         |
| Why was this customer classified as 1? | No          | Yes        |
| Which features increase model output?  | Beeswarm    | Waterfall  |
| Which features decrease model output?  | Beeswarm    | Waterfall  |
| Uses multiple customers?               | Yes         | No         |

# **6. Important: Understanding the Force Plot error**

You originally encountered:

`Visualization omitted, Javascript library not loaded!`

That happens because the traditional interactive Force Plot relies on JavaScript rendering.

For this project, we intentionally use:

- `shap.plots.bar()`
- `shap.plots.beeswarm()`
- `shap.plots.waterfall()`

These are static Matplotlib-compatible visualizations and do not require `shap.initjs()`.

You do not need Force Plot to complete global and local SHAP explanations.

# **7. What you should learn next**

Once this project runs successfully, I recommend progressing through explainable AI in this order:

## **Your Explainable AI learning roadmap**

1. **SHAP — Global and Local**

   Current project

   Understand feature contributions and individual predictions.
2. **LIME**

   Understand model-agnostic local explanations.
3. **PDP — Partial Dependence Plot**

   Understand average relationships between features and model predictions.
4. **ICE — Individual Conditional Expectation**

   Understand how a feature changes predictions for individual observations.
5. **Model explainability dashboard**

   Build a Streamlit dashboard where users select a customer and explore global and local explanations.

## **8. One important improvement for your portfolio**

Your current dataset is synthetically generated. It is useful for learning SHAP, but it should not be presented as a real customer-churn analysis.

For a portfolio-quality project, use a real customer churn dataset and build:

- Random Forest / XGBoost classification.
- Model performance evaluation.
- Global SHAP analysis.
- Individual customer explanations.
- Streamlit explainability dashboard.
- Downloadable explanation reports.

That gives you a demonstrable Explainable AI project for AI/ML Engineer interviews.

**Your immediate next step:** Run the complete program above. Once it works, we can turn it into a real-world customer churn explainability dashboard using Streamlit.