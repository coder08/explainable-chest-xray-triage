# Explainable Multi-Class Chest X-Ray Triage with Focal Loss & Grad-CAM
[![Live Clinical Triage App](https://shields.io🚀_Launch_Live_Web_App-Streamlit-FF4B4B?style=for-the-badge)](https://streamlit.app)

> **Interactive Web Application:** Test the model directly in your browser at **[explainable-chest-xray-triage.streamlit.app](https://explainable-chest-xray-triage.streamlit.app/)** — upload any frontal chest radiograph (`.jpg`/`.png`) to inspect real-time class probabilities, Grad-CAM lung saliency heatmaps, and the Shannon-entropy safety deferral gate.

### Live Application Preview (Safety-Gated Triage & Grad-CAM Output)
![Live App Header and Safety Gate](streamlit_demo_header.jpg)
![Grad-CAM Saliency Map and Probability Breakdown](streamlit_demo_probs.jpg)

*Please, I beg you, do not use this tool to diagnose, rule out, or manage any medical condition. I made this strictly for research and educative use only.*

A safety-first deep learning triage pipeline built in PyTorch to classify frontal chest radiographs into **Normal**, **Pneumonia**, and **Tuberculosis (TB)** under severe class imbalance, paired with **Grad-CAM** visual explanations and a **Shannon-entropy uncertainty deferral gate**.

## 1. Clinical Motivation
In resource-constrained triage settings across Sub-Saharan Africa, infectious respiratory conditions such as pneumonia and tuberculosis carry high mortality when diagnostic delays occur. Deploying black-box classifiers in clinical workflows introduces two major failure modes:
1. **Severe Class Imbalance:** Routine/normal cases heavily outnumber rare active pathology cases, causing standard cross-entropy models to favor majority classes.
2. **Overconfident Failures Under Domain Shift:** Standard softmax classifiers output forced probabilities even on out-of-distribution or degraded images.

## 2. Dataset Composition & Mathematical Design
- **Data Sources & Stratified Split:** Constructed from two open medical imaging repositories; the **Chest X-Ray Images (Pneumonia)** pediatric cohort (`1,500 Normal`, `1,500 Pneumonia`) and the **Tuberculosis (TB) Chest X-Ray Database** adult cohort (`450 Tuberculosis`), creating a realistic **3.3 : 3.3 : 1** class imbalance. The 3,450 radiographs were partitioned via stratified sampling into **70% Train (2,415) / 15% Validation (517) / 15% Test (518)** and audited via set-intersection assertions for zero index overlap.
- **Backbone:** Transfer learning via pretrained **DenseNet-121** (unfreezing `denseblock4` and `norm5` with `Dropout(p=0.3)`, `AdamW` optimization, and cosine annealing learning rate schedule).
- **Imbalance-Aware Objective (Multi-Class Focal Loss):**
  `FL(p_t) = -α_t · (1 - p_t)^γ · log(p_t)`, with focusing parameter `γ = 2.0`
- **Class Weighting & Gradient Damping:** Inverse class frequency weights (`α = [0.562, 0.562, 1.875]`) and the modulating term `(1 - p_t)²` down-weight easy majority examples so gradient updates focus on hard minority TB cases.
- **Visual Interpretability (Grad-CAM):** Extracts gradients from the final convolutional feature maps (`norm5`) to generate localized lung saliency heatmaps.
- **Safety-First Deferral Gate:** Evaluates prediction confidence alongside Shannon entropy `H(p) = -Σ p_i · log(p_i)` to suppress automated triage labels and defer low-confidence or out-of-scope inputs (`max_conf < 0.75` or `H(p) > 0.75`) to human clinicians.

## 3. Quantitative Evaluation (Unseen Test Set, n = 518)
Full confusion matrices, multi-class ROC/Precision-Recall curves, and Grad-CAM saliency visualizations are rendered directly inside [`Explainable_ChestXray_Triage_CNN.ipynb`](Explainable_ChestXray_Triage_CNN.ipynb).
- **Overall Unseen Test Accuracy:** `95.75%`
- **AUROC:** `0.9930` (Normal), `0.9930` (Pneumonia), `1.0000` (Tuberculosis)
- **Tuberculosis Sensitivity (Recall):** `100.0%` (`68 / 68` unseen test cases detected)

## 4. Domain-Shift Evaluation & Future Research Directions
Because the `Normal`/`Pneumonia` images originate from a pediatric cohort while the `Tuberculosis` images originate from a separate adult scanner repository, stress-testing the model on external web radiographs containing scanner borders and textbook annotations highlighted **inter-scanner and demographic domain shift**. Crucially, the **Shannon-entropy safety gate** successfully intercepted these external radiographs (`max_conf = 53.6%`, `H(p) = 0.946`) and triggered a clinician deferral warning rather than issuing an overconfident misclassification.

Planned extensions to further strengthen cross-hospital generalization include:
1. **Contrast-Limited Adaptive Histogram Equalization (CLAHE):** Standardizing radiographic contrast distributions during preprocessing to mitigate inter-scanner brightness shortcuts across pediatric and adult cohorts.
2. **Multi-Center Harmonization & Temperature Scaling:** Retraining across multi-institutional adult and pediatric chest radiograph repositories (e.g., NIH ChestX-ray14 and CheXpert) alongside post-hoc temperature scaling for calibrated clinical probability estimates.
