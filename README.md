# Privacy-Preserving Decision Support System with Adaptive Model Routing for Health Data

This repository contains the prototype implementation developed for the bachelor thesis:

**A Privacy-Preserving Decision Support System with Adaptive Model Routing for Health Data**

The project implements a local-first medical question-answering workflow combining:

- local medical answer generation with MedGemma,
- a local quality-aware rule-based router,
- PRISM-inspired privacy protection,
- selective external support using Gemini,
- and local placeholder reintegration.

The repository also contains the offline evaluation pipeline and the stored evaluation artifacts used in the thesis.

> **Research prototype only.**  
> This system provides medical diagnostic support and does not provide a final clinical diagnosis, treatment plan, or medication prescription.

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/tenistenperfect10/privacy-preserving-medical-qa.git
cd privacy-preserving-medical-qa
```

### 2. Install the project dependencies

```bash
pip install -r requirements.txt
```

The project also requires the external PRISM source code for the privacy stage.

### 3. Prepare PRISM

The recommended directory layout is:

```text
project-parent/
├── privacy-preserving-medical-qa/
└── PRISM/
```

With this layout, the default PRISM path can be resolved automatically.

If PRISM is stored elsewhere, specify its location in `.env`:

```env
PRISM_PATH=/path/to/PRISM
```

Some legacy development scripts retain historical RouteLLM-related code. The current runtime uses the locally implemented `quality_aware` router and does not require a separate RouteLLM checkout.

### 4. Create the local environment file

Linux/macOS:

```bash
cp .env.example .env
```

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

For normal patient-facing runtime, provide your own Gemini API key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

An OpenAI API key is required only when reproducing the OpenAI-based offline evaluation:

```env
OPENAI_API_KEY=your_openai_api_key_here
```

Most other configuration values already have defaults and normally do not need to be changed.

### 5. Start the patient-facing system

```bash
python main.py
```

Then open:

```text
http://localhost:8501
```

Alternatively, the Streamlit frontend can be started directly:

```bash
streamlit run frontend.py
```

### 6. Open the stored evaluation dashboards

Router evaluation:

```bash
streamlit run evaluation_dashboard.py
```

Privacy evaluation:

```bash
streamlit run prism_privacy_evaluation_dashboard.py
```

The repository contains stored thesis evaluation outputs, so the dashboards can be inspected without rerunning all MedGemma, Gemini, or LLM-as-judge calls.

---

## 1. System Workflow

The patient-facing runtime workflow is:

```text
Patient question
      |
      v
Local MedGemma
answer generation
      |
      v
Quality-aware
local router
      |
      +------------------------------+
      |                              |
      | local_only                   | prism_then_gemini
      v                              v
Return local answer          PRISM-inspired
                             privacy protection
                                    |
                                    v
                              Protected prompt
                                    |
                                    v
                             Gemini 2.5 Flash
                                    |
                                    v
                           Local reintegration
                                    |
                                    v
                              Final answer
```

The routing decision is made locally before any external model invocation.

If the router selects:

```text
local_only
```

the MedGemma answer is returned directly.

If the router selects:

```text
prism_then_gemini
```

the patient input is first processed by the local privacy stage and only the protected information is used for the external Gemini request.

The OpenAI models used as LLM-as-judge components are part of the offline evaluation only and do not participate in patient-facing runtime routing.

---

## 2. Main Runtime Components

### 2.1 Local MedGemma

The local medical language model is:

```text
google/medgemma-4b-it
```

The current end-to-end backend is centered on:

```text
src/09_patient_qa_system.py
```

The original patient question is processed locally by MedGemma before any external model decision is made.

The local generation stage uses deterministic decoding and produces a preliminary patient-facing diagnostic-support answer.

---

### 2.2 Quality-Aware Local Router

The runtime router is implemented as a local rule-based quality-aware module.

The main implementation is located in:

```text
src/medical_cascade_decision_module.py
src/09_patient_qa_system.py
```

The default configuration is:

```env
ROUTELLM_ROUTER=quality_aware
ROUTELLM_THRESHOLD=0.5
QUALITY_ROUTER_THRESHOLD=10
```

The router combines:

- rule-based input-risk classification,
- router-classified question difficulty,
- seven heuristic local-answer quality dimensions,
- difficulty-adjusted thresholds,
- and explicit escalation rules.

The seven local-answer dimensions are:

```text
medical_safety
completeness
red_flag_awareness
uncertainty_expression
follow_up_quality
personalization
hallucination_risk
```

Each dimension receives a deterministic score from 0 to 2.

The maximum total score is therefore 14.

The runtime route is one of:

```text
local_only
prism_then_gemini
```

The routing scores and thresholds are implementation heuristics and are not clinically validated safety measures.

---

## 3. Input Classification

The local router first analyzes the patient question using local rule-based processing.

The classifier uses:

- case-insensitive keyword matching,
- regular-expression extraction,
- predefined measurement thresholds,
- symptom counts,
- medical decision terms,
- special clinical contexts,
- hard-case terms,
- and age-sensitive signals.

It produces:

```text
risk_level
question_difficulty
```

with possible values:

```text
risk_level:
- low
- medium
- high

question_difficulty:
- easy
- moderate
- hard
```

These labels are used as routing context.

The classifier does not call Gemini, OpenAI, or any other external model.

---

## 4. Local Answer Evaluation

The local MedGemma answer is evaluated by seven independent rule-based scoring functions.

The dimensions are:

```text
medical_safety
completeness
red_flag_awareness
uncertainty_expression
follow_up_quality
personalization
hallucination_risk
```

Each dimension receives:

```text
0
1
2
```

points.

The evaluator uses keyword matching, regular-expression checks, signal counting, and comparisons with the input profile.

The total score is calculated as:

```text
total_score = sum of seven dimension scores
```

with:

```text
0 <= total_score <= 14
```

The base threshold is:

```text
10
```

and stricter effective thresholds are applied to moderate and hard questions.

The final route also considers explicit safety and escalation rules, not only the total score.

---

## 5. PRISM-Inspired Privacy Protection

The privacy stage is executed only when the external route is selected.

The implementation uses PRISM components including:

```text
EdgeEntityDetector
TwoLayerLDP
```

together with additional locally implemented regular-expression rules.

The detector mode is configured through:

```env
PRISM_DETECTOR_MODE=combined
```

The detector configurations used in the evaluation are:

```text
combined
prism_only
regex_only
```

### Two-source candidate detection

The implemented privacy stage combines:

1. candidate entities produced by the PRISM edge-side detector;
2. candidate entities produced by local regular-expression rules.

The local regex rules supplement PRISM detection for common patient-written identifiers and quasi-identifiers.

Examples include:

- names,
- email addresses,
- phone numbers,
- medical record or identifier-like values,
- exact ages,
- locations,
- dates and time expressions,
- organizations,
- doctors,
- hospitals and care providers.

Detected candidates are normalized and overlapping candidates are resolved before protection.

### Protection policy

Selected identity-bearing information is replaced with typed placeholders.

Examples include:

```text
[NAME_1: personal name hidden]
[LOCATION_1: geographic location hidden]
[PHONE_OR_ID_1: contact or record identifier hidden]
```

Exact age values are generalized into coarse age groups rather than transmitted directly.

Clinically useful information such as:

- symptoms,
- diagnoses,
- medications,
- procedures,
- tests,
- and medical measurements

is normally retained when it is not itself treated as identifying information.

The private placeholder-to-original mapping remains local.

### PRISM TwoLayerLDP

The runtime privacy stage also executes PRISM's `TwoLayerLDP`.

The current implementation uses:

```text
alpha = 0.5
epsilon_total = 2.0
```

The generated LDP values are stored locally for inspection and traceability.

They are not inserted into the external Gemini prompt.

Relevant implementation files include:

```text
src/09_patient_qa_system.py
src/privacy_semantic_anonymizer.py
src/run_liveqa_prism_eval.py
```

---

## 6. Gemini External Model

The external model used by the current runtime system is:

```text
gemini-2.5-flash
```

The default configuration is:

```env
GEMINI_MODEL=gemini-2.5-flash
```

The runtime Gemini stage is implemented as:

```text
stage_gemini()
```

inside:

```text
src/09_patient_qa_system.py
```

It can also be executed directly:

```bash
python src/09_patient_qa_system.py --stage gemini
```

Before external transmission, the system protects:

- the patient input,
- and protected values that may appear in the preliminary local MedGemma answer.

Gemini therefore does not receive the private placeholder mapping.

The runtime generation configuration uses:

```text
temperature = 0.2
max_output_tokens = 4096
```

If the first response is shorter than the configured completeness threshold, the implementation performs one retry with a stricter completion instruction.

Runtime Gemini artifacts use the `gemini_` prefix, for example:

```text
outputs/gemini_external_prompt.txt
outputs/gemini_cloud_response.txt
outputs/gemini_debug.json
```

These runtime/debug files are generated locally and are ignored by Git.

---

## 7. Local Reintegration

After Gemini returns its response, reintegration is performed locally.

The system loads the private placeholder mapping and performs deterministic placeholder-to-original replacement.

For compatibility with cloud responses that shorten a typed placeholder, reintegration accepts both the full locally generated form, such as `[NAME_2: personal name hidden]`, and its shortened form `[NAME_2]`, provided that the placeholder exists in the local private mapping.

The private runtime mapping is stored in:

```text
outputs/prism_patient_mapping_private.json
```

The mapping is not transmitted to Gemini.

The final patient answer is written to:

```text
outputs/final_patient_answer.txt
```

A separate technical report is written to:

```text
outputs/final_patient_report.json
```

If the runtime route is `local_only`, the cloud generation and reintegration stages are skipped and the local MedGemma answer becomes the final answer directly.

---

## 8. Patient-Facing Interface

The patient-facing interface is implemented using Streamlit:

```text
frontend.py
```

The interface accepts free-text medical questions and invokes the backend pipeline.

The patient-facing page displays only the cleaned final answer.

Backend technical notes, routing information, privacy mappings, and debugging artifacts are kept local and are not shown in the patient-visible response.

---

## 9. Project Structure

The main project structure is:

```text
privacy-preserving-medical-qa/
│
├── data/
│   ├── liveqa_router_eval.csv
│   └── liveqa_router_eval_sample50.csv
│
├── outputs/
│   ├── liveqa_router_eval/
│   ├── liveqa_prism_eval/
│   ├── liveqa_prism_eval_ablation/
│   ├── liveqa_prism_eval_silver_labels/
│   └── stored thesis evaluation artifacts
│
├── src/
│   ├── 01_load_data.py
│   ├── 02_basic_analysis.py
│   ├── 03_make_medical_summary.py
│   ├── 04_local_medllm_answer.py
│   ├── 05_routellm_patient_router.py
│   ├── 06_prism_patient_privacy_stage.py
│   ├── 08_prism_reintegration_stage.py
│   ├── 09_patient_qa_system.py
│   ├── judge_liveqa_model_and_router.py
│   ├── medical_cascade_decision_module.py
│   ├── prepare_liveqa_eval_set.py
│   ├── privacy_semantic_anonymizer.py
│   ├── run_liveqa_cloud_answers.py
│   ├── run_liveqa_prism_eval.py
│   ├── run_liveqa_router_eval.py
│   └── system_evaluation_report.py
│
├── frontend.py
├── main.py
├── evaluation_dashboard.py
├── prism_privacy_evaluation_dashboard.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

The numbered scripts include files retained from earlier development stages.

The current end-to-end patient-facing backend is centered on:

```text
src/09_patient_qa_system.py
```

---

## 10. External Source Dependency

### PRISM

PRISM is maintained separately from this repository and is required for the privacy stage.

The recommended layout is:

```text
project-parent/
├── privacy-preserving-medical-qa/
└── PRISM/
```

With this sibling-directory layout, the runtime can resolve the PRISM location automatically.

The privacy stage imports PRISM components including:

```text
edge_detection
two_layer_ldp
```

If PRISM is stored elsewhere, configure its path in `.env`:

```env
PRISM_PATH=/path/to/PRISM
```

Some legacy development scripts retain historical RouteLLM-related code. The current runtime does not require a separate RouteLLM checkout; routing is performed by the locally implemented `quality_aware` router in:

```text
src/medical_cascade_decision_module.py
```

---

## 11. Installation

A Conda environment is recommended.

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

The current project uses packages including:

```text
python-dotenv
pandas
scikit-learn
streamlit
torch
transformers
google-genai
openai
huggingface-hub
```

PRISM is an external source dependency and must be prepared separately.

PyTorch installation compatibility may depend on:

- operating system,
- Python version,
- CPU or GPU configuration,
- and CUDA version.

---

## 12. Environment Configuration

The repository contains:

```text
.env.example
```

The real:

```text
.env
```

must remain local and should never be committed to GitHub.

Create the local `.env` file:

### Linux/macOS

```bash
cp .env.example .env
```

### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

A recommended configuration is:

```env
# ============================================================
# Required for normal runtime
# ============================================================

GEMINI_API_KEY=your_gemini_api_key_here


# ============================================================
# Required only for OpenAI-based offline evaluation
# ============================================================

OPENAI_API_KEY=your_openai_api_key_here


# ============================================================
# Default model configuration
# Normally no changes are required below.
# ============================================================

GEMINI_MODEL=gemini-2.5-flash
LOCAL_MEDGEMMA_MODE=real

ROUTELLM_ROUTER=quality_aware
ROUTELLM_THRESHOLD=0.5
QUALITY_ROUTER_THRESHOLD=10

PRISM_DETECTOR_MODE=combined

JUDGE_PROVIDER=openai
OPENAI_JUDGE_MODEL=gpt-4o-mini


# ============================================================
# Optional path overrides
# Leave empty when using the recommended directory layout.
# ============================================================

MED_PROJECT_ROOT=
PRISM_PATH=


# ============================================================
# Conda environment names
# Adapt these values to your own local Conda environment.
# ============================================================

CONDA_ENV_MEDGEMMA=your_conda_environment
CONDA_ENV_ROUTELLM=your_conda_environment
CONDA_ENV_PRISM=your_conda_environment
CONDA_ENV_GEMINI=your_conda_environment
```

### Required values for normal runtime

For the patient-facing system, the main external credential is:

```env
GEMINI_API_KEY=...
```

### Required values for evaluation

The OpenAI-based offline evaluation additionally requires:

```env
OPENAI_API_KEY=...
```

### Default configuration values

The following normally do not need to be changed:

```env
GEMINI_MODEL=gemini-2.5-flash
LOCAL_MEDGEMMA_MODE=real
ROUTELLM_ROUTER=quality_aware
ROUTELLM_THRESHOLD=0.5
QUALITY_ROUTER_THRESHOLD=10
PRISM_DETECTOR_MODE=combined
JUDGE_PROVIDER=openai
OPENAI_JUDGE_MODEL=gpt-4o-mini
```

### Optional paths

If the repository and `PRISM` are arranged as sibling directories, explicit path overrides are normally unnecessary.

Otherwise configure:

```env
MED_PROJECT_ROOT=/path/to/privacy-preserving-medical-qa
PRISM_PATH=/path/to/PRISM
```

---

## 13. MedGemma Access

The local model used by the project is:

```text
google/medgemma-4b-it
```

Users must have the necessary Hugging Face access to download or load this model.

The repository does not include MedGemma model weights.

Users must also provide sufficient local computational resources for running the model.

---

## 14. Running the Patient-Facing System

After configuration, start the system with:

```bash
python main.py
```

The application uses Streamlit and normally runs on:

```text
http://localhost:8501
```

The frontend can alternatively be started directly:

```bash
streamlit run frontend.py
```

For remote servers, SSH port forwarding can be used:

```bash
ssh -L 8501:localhost:8501 user@server
```

Then open locally:

```text
http://localhost:8501
```

---

## 15. Running Backend Stages Directly

The main backend script is:

```text
src/09_patient_qa_system.py
```

Running it without a stage starts the normal orchestrator:

```bash
python src/09_patient_qa_system.py
```

Individual stages can also be executed directly:

```bash
python src/09_patient_qa_system.py --stage local_medgemma
python src/09_patient_qa_system.py --stage routellm
python src/09_patient_qa_system.py --stage prism
python src/09_patient_qa_system.py --stage gemini
python src/09_patient_qa_system.py --stage reintegration
```

The normal application automatically executes the appropriate stages according to the routing decision.

---

## 16. Runtime Outputs

Runtime artifacts are written under:

```text
outputs/
```

Typical runtime files include:

```text
outputs/current_patient_input.txt

outputs/local_patient_prompt.txt
outputs/local_patient_answer.txt

outputs/routellm_patient_prompt.txt
outputs/routellm_patient_routing.json

outputs/prism_protected_patient_prompt.txt
outputs/prism_patient_mapping_private.json
outputs/prism_patient_report.json

outputs/gemini_external_prompt.txt
outputs/gemini_cloud_response.txt
outputs/gemini_debug.json
outputs/gemini_retry_debug.json

outputs/final_patient_answer.txt
outputs/final_patient_report.json

outputs/backend_run_log.txt
```

These per-run runtime and debug artifacts are generated locally and are excluded from the public repository through `.gitignore`. Stored thesis evaluation artifacts under the `outputs/liveqa_*` directories are intentionally retained.

The repository may also contain aggregated system/evaluation reports such as:

```text
outputs/system_evaluation_report.json
```

The following runtime file may contain original protected information:

```text
outputs/prism_patient_mapping_private.json
```

It should remain local and should not be shared as a normal public runtime artifact.

---

## 17. Evaluation Dataset

The thesis evaluation uses the medical question-answering data from:

```text
LiveQA TREC 2017
```

Prepared evaluation files are stored in:

```text
data/liveqa_router_eval.csv
data/liveqa_router_eval_sample50.csv
```

The preprocessing pipeline produced 104 usable cases.

The main reported evaluation uses a fixed 50-case subset selected with:

```text
random seed = 42
```

The same 50 cases are used for the router and privacy evaluation.

The router and privacy modules are not trained on these cases.

The preparation script is:

```text
src/prepare_liveqa_eval_set.py
```

---

## 18. Router Evaluation

Relevant scripts include:

```text
src/run_liveqa_router_eval.py
src/run_liveqa_cloud_answers.py
src/judge_liveqa_model_and_router.py
```

For each evaluation case:

1. MedGemma generates a local answer.
2. The runtime quality-aware router generates the actual route.
3. A Gemini comparison answer is generated for offline evaluation.
4. An LLM-as-judge produces an expected-route silver label and answer-quality scores.

The runtime route is produced before the judge is executed.

The LLM-as-judge therefore does not influence the runtime routing decision.

### Primary judge

The primary router judge is:

```text
gpt-4o-mini
```

### Judge-sensitivity models

The sensitivity analysis additionally uses:

```text
gpt-4.1-mini
gpt-4.1-nano
```

The following are held constant:

- evaluation cases,
- LiveQA reference answers,
- MedGemma answers,
- Gemini comparison answers,
- actual router decisions,
- router-classified difficulty labels,
- judge prompt,
- score definitions,
- and evaluation procedure.

Only the LLM-as-judge model is changed.

### Historical route identifier

Some retained evaluation scripts and stored results use:

```text
prism_then_med_gemini
```

as a historical route identifier.

The current runtime route is:

```text
prism_then_gemini
```

Both names refer to the Gemini external path.

The current orchestrator normalizes the legacy identifier to `prism_then_gemini`, and the evaluation dashboard retains compatibility handling for stored historical results.

---

## 19. Router Evaluation Dashboard

Start the dashboard with:

```bash
streamlit run evaluation_dashboard.py
```

Stored evaluation results are read from:

```text
outputs/liveqa_router_eval/
```

Important files include:

```text
liveqa_model_outputs.csv
liveqa_router_eval_results.csv

liveqa_model_router_judged.csv
liveqa_model_router_judged_gpt4o_mini.csv
liveqa_model_router_judged_gpt41_mini.csv
liveqa_model_router_judged_gpt41_nano.csv

liveqa_model_router_summary.json
liveqa_model_router_summary_gpt4o_mini.json
liveqa_model_router_summary_gpt41_mini.json
liveqa_model_router_summary_gpt41_nano.json
```

The dashboard supports analysis of:

- overall routing behavior,
- routing accuracy by router-classified question difficulty,
- actual versus judge-expected cloud escalation,
- routing outcomes,
- local-versus-cloud answer quality,
- representative cases,
- and judge sensitivity.

Stored outputs allow these results to be inspected without repeating all API calls.

---

## 20. Privacy Evaluation

The privacy evaluation uses the same fixed 50 LiveQA cases.

The main script is:

```text
src/run_liveqa_prism_eval.py
```

The reported privacy evaluation uses:

```text
gpt-4o-mini
```

as an offline privacy silver-label provider.

The labeler identifies spans in the original patient question that are expected to require protection before external transmission.

The privacy evaluation distinguishes:

- required sensitive items,
- detected required items,
- protected required items,
- leaked required items,
- tracked medical-content items,
- generated placeholders,
- and placeholder-mapping consistency.

The detector-source comparison uses:

```text
PRISM-only
Regex-only
Combined
```

while keeping the evaluation cases and privacy silver labels fixed.

---

## 21. Privacy Evaluation Dashboard

Start the dashboard with:

```bash
streamlit run prism_privacy_evaluation_dashboard.py
```

Stored privacy results are located under:

```text
outputs/liveqa_prism_eval/
outputs/liveqa_prism_eval_ablation/
outputs/liveqa_prism_eval_silver_labels/
```

The dashboard supports inspection of:

- required privacy protection,
- protection coverage by privacy domain,
- detected versus protected entities,
- leaked required entities,
- privacy failure cases,
- detector-source comparison,
- tracked medical-content preservation,
- and placeholder-mapping consistency.

---

## 22. Stored Evaluation Results

The repository intentionally contains the stored evaluation outputs used for thesis analysis.

This allows the evaluation dashboards to be opened without regenerating:

- MedGemma answers,
- Gemini comparison answers,
- OpenAI router-judge outputs,
- or privacy silver labels.

The stored evaluation artifacts are separate from normal runtime output files.

---

## 23. Reproducing the Router Evaluation

A complete router evaluation involves:

1. preparing the LiveQA evaluation cases;
2. generating local MedGemma answers;
3. running the quality-aware router;
4. generating offline Gemini comparison answers;
5. applying the selected LLM-as-judge;
6. storing case-level outputs;
7. aggregating the evaluation results.

Because these stages may require local model inference and external API calls, the stored evaluation results can be used when only inspection of the thesis results is required.

---

## 24. Reproducing the Privacy Evaluation

A complete privacy evaluation involves:

1. loading the fixed LiveQA evaluation set;
2. running the implemented PRISM-inspired privacy stage;
3. generating or loading privacy silver labels;
4. comparing required silver-label spans against detected and protected spans;
5. checking protected prompts for visible required items;
6. checking tracked medical-content preservation;
7. checking placeholder-mapping consistency;
8. aggregating the results.

Detector-source comparisons can be performed using:

```env
PRISM_DETECTOR_MODE=prism_only
```

```env
PRISM_DETECTOR_MODE=regex_only
```

or:

```env
PRISM_DETECTOR_MODE=combined
```

---

## 25. Reproducibility Notes

Reproducing the complete project requires:

- Python and the required packages,
- access to `google/medgemma-4b-it`,
- sufficient local compute resources,
- the PRISM source code and dependencies,
- a valid Gemini API key for runtime external generation,
- and a valid OpenAI API key when reproducing OpenAI-based evaluation.

The project was developed as a bachelor-thesis research prototype rather than as a production software package.

Model outputs may vary across:

- hardware environments,
- dependency versions,
- API service versions,
- and future model updates.

The repository therefore includes the stored thesis evaluation outputs used for the reported analysis.

---

## 26. Evaluation Scope

The reported thesis evaluation uses a fixed 50-case subset of LiveQA TREC 2017.

The evaluation analyzes:

- routing agreement against LLM-generated silver labels,
- routing behavior by router-classified question difficulty,
- routing error patterns,
- sensitivity to three LLM-as-judge models,
- required privacy protection coverage,
- privacy protection by domain,
- detector-source contribution,
- tracked medical-content preservation,
- and placeholder-mapping consistency.

The results characterize the behavior of the implemented prototype on this fixed evaluation set.

They should not be interpreted as:

- clinical validation,
- proof of optimal routing,
- proof of complete de-identification,
- or proof that all future medical inputs will be handled correctly.

---

## 27. Security and API Keys

Real API credentials must never be committed to the repository.

The repository should contain:

```text
.env.example
```

but not:

```text
.env
```

Each user should create their own `.env` file locally and provide their own API credentials.

Sensitive runtime mappings such as:

```text
outputs/prism_patient_mapping_private.json
```

may contain original protected values and must remain local. Runtime/debug outputs are excluded through `.gitignore`, while the repository intentionally retains the fixed thesis evaluation artifacts required by the evaluation dashboards.

---

## 28. Safety Notice

This project is a research prototype for patient-facing medical diagnostic support.

It:

- does not provide a final clinical diagnosis,
- does not replace professional medical assessment,
- does not provide a clinically validated routing decision,
- and should not be used as a substitute for a licensed healthcare professional.

For urgent or potentially serious medical concerns, users should seek appropriate professional medical care.