# `r4driveguard` — Resilient Level-2 Autonomous Steering ADAS Warning System (M1 + M2)

**Course:** YZM5110 — Multimodal Learning (Practical Project)  
**Author:** Tayyip Enes Turhan (26587011)  
**Repository:** `https://github.com/rag0nn/masters-ADAS2-5110-risk-backbone`  
**Pinned Submission Tag:** `v1.0-yzm5110-submission`

Modular research and practical Level-2 Steering Assist ADAS codebase combining:
- **M1 — Multimodal Perception & Hard Safety Lock:** `MambaVision-T` (~31M, RGB front camera) + `ContextEncoder` (~0.1M, `weather`, `timeofday`, `scene` + explicit index-0 `MISSING` token), trained end-to-end with **Joint Multi-Head Loss** ($L_{\text{total}} = L_{\text{fusion}} + 0.5 L_{\text{cam}} + 0.3 L_{\text{aux}}$) and **40% Modality Dropout**, paired with validation-only **Temperature Scaling**, **Dual-Channel Modality Conflict Detection** (JS-Divergence + upper-half sky brightness/contrast consistency), and a 6-step **Hard Safety Lock** (`HARD_DISENGAGE`).
- **M2 — Contextual Decision & Turkish Structured-Output LLM:** `Qwen/Qwen2.5-1.5B-Instruct` (Turkish LoRA `r=16, alpha=32`) consuming `M1Output`, `sensor_context`, `vehicle/driver profile`, live Turkish `V2X/navigation text`, and a 3-frame `temporal_window` (anti-flicker) to emit strict Pydantic-validated JSON (`KEEP_ACTIVE` / `CAUTION_HANDS_ON` / `DISENGAGE_TAKEOVER`) guarded by a deterministic **Post-LLM Safety Clamp** (*monotonic safety escalation*).

---

## 1. Setup Instructions & Dependency Versions

Tested with **Python 3.10 – 3.13** (Google Colab Pro Python 3.11 for training; Local Linux Python 3.13.11 + CUDA 12.8 on NVIDIA RTX 3050 4 GB for inference and live Gradio/video demo). All bounded dependency versions are listed in [`requirements.txt`](requirements.txt) and [`pyproject.toml`](pyproject.toml).

```bash
cd r4driveguard
pip install -r requirements.txt
pip install --no-deps -e .
```

---

## 2. Small Runnable Example (`sample_data/` — No Full Dataset Download Needed)

The repository bundles **10 real adverse-weather driving frames** under [`sample_data/`](sample_data/) (`sample_data/manifest.jsonl`). Run the complete M1 $\rightarrow$ M2 verification (typical inference, `ALL_MISSING` auxiliary dropout resilience, and `black_frame` `HARD_DISENGAGE` fail-safe) and unit test suite (`27` tests) in one command:

```bash
# 1) 10-sample real driving verification + missing-sensor & corrupted-camera checks
PYTHONPATH=. python scripts/test_sample_data.py

# 2) Full unit & integration test suite (27 tests)
PYTHONPATH=. pytest -v

# 3) Architecture & CUDA dummy-batch smoke test
PYTHONPATH=. python scripts/smoke_test.py --config configs/m1_base.yaml
```

---

## 3. Data-Access Instructions & Manifest Preparation

Raw full datasets are not redistributed in Git due to size and third-party academic terms, while deterministic locked manifests are stored under [`data/manifests/`](data/manifests/):

1. **`BDD100K` (In-Domain Training, Validation & Locked Test — 4,500 Stratified Subset):**
   - **Access & License:** Download `bdd100k_images_100k.zip` and `bdd100k_labels_release.zip` from the official UC Berkeley BDD100K portal (`https://bdd-data.berkeley.edu/`, free academic registration required; Berkeley BDD100K license).
   - **Build Locked Manifests (`seed=42`, 3,150 train / 675 val / 675 test; 1,500 per risk class):**
     ```bash
     PYTHONPATH=. python -m r4driveguard.data.prepare_bdd100k \
       --config configs/m1_base.yaml \
       --labels-path /path/to/bdd100k_labels_images_train.json \
       --images-dir /path/to/bdd100k/images/100k/train
     ```
2. **`DAWN` (Zero-Shot Adverse-Weather Domain Shift & Partial-Missing Sensor Test — 1,027 Frames):**
   - **Access & License:** Download DAWN (*Detection in Adverse Weather Nature*, Kenk & Hassaballah, 2020) from Mendeley Data (`https://data.mendeley.com/datasets/766ygrbt8y/3`, CC BY 4.0) or Kaggle (`shuvoalok/dawn-dataset`).
   - **Build Adverse Test Manifest (`timeofday=MISSING`, `scene=MISSING`):**
     ```bash
     PYTHONPATH=. python -m r4driveguard.data.prepare_adverse \
       --dataset dawn \
       --root /path/to/DAWN \
       --output data/manifests/adverse_test.jsonl
     ```

---

## 4. Exact Run Commands: Training, Calibration, Evaluation & Report Artifacts

All hyperparameters and RNG seeds (`seeds: [42, 123, 2026]`, primary evaluated seed `42`) are controlled strictly via [`configs/m1_base.yaml`](configs/m1_base.yaml) and [`configs/m2_llm.yaml`](configs/m2_llm.yaml) (also executable end-to-end on Colab via [`notebooks/colab_m1_train.ipynb`](notebooks/colab_m1_train.ipynb) and [`notebooks/colab_m2_train.ipynb`](notebooks/colab_m2_train.ipynb)).

```bash
# 1) Train all 4 M1 variants (Google Colab Pro T4/L4/A100, >= 15 GB VRAM)
for MODE in aux_only camera_only multimodal_no_dropout multimodal; do
  PYTHONPATH=. python scripts/train_m1.py --config configs/m1_base.yaml --mode "$MODE" --seed 42
done

# 2) Validation-ONLY Temperature Scaling & Safety-Lock Entropy Calibration + M1Output Export
PYTHONPATH=. python scripts/calibrate_m1.py \
  --config configs/m1_base.yaml \
  --checkpoint results/yzm5110/multimodal_mambavision_t_seed42/best.pt \
  --output-dir data/m1_outputs

# 3) Run Full 6-Axis YZM5110 Evaluation & Failure Case Extraction
PYTHONPATH=. python scripts/run_yzm5110.py \
  --m1-config configs/m1_base.yaml \
  --results-dir results/yzm5110 \
  --calibration data/m1_outputs/calibration.json \
  --seed 42

# 4) Build Turkish M2 Dataset, Fine-Tune LoRA (Qwen2.5-1.5B), and Evaluate E1–E5
PYTHONPATH=. python scripts/build_m2_dataset.py --m1-outputs-dir data/m1_outputs --output-dir data/manifests
PYTHONPATH=. python scripts/train_m2_lora.py --config configs/m2_llm.yaml --seed 42
PYTHONPATH=. python scripts/run_yzm5109.py --config configs/m2_llm.yaml --seed 42

# 5) Regenerate ALL Report 300-DPI Figures (TR & EN) and CSV Summary Tables from Saved JSONs
PYTHONPATH=. python scripts/generate_figures.py
```

Saved experimental evidence resides in [`results/yzm5110/`](results/yzm5110/) (`yzm5110_m1_summary_seed42.json`, `failure_cases_seed42.json`, `rtx3050_profile.json`, `figures/*.png`, `tables/*.csv`) and [`results/yzm5109/`](results/yzm5109/) (`E1..E5_*_summary.json`).

---

## 5. Demonstration: Live Gradio App, Dashcam Video HUD & Fallback Recording

```bash
# 1) Interactive 2-Tab Live Gradio Demo (Tab 1: Live Video HUD Stream, Tab 2: Single-Frame Stress Tester)
PYTHONPATH=. python scripts/demo_gradio.py --quantization int8

# 2) Batch Dashcam Video Runner (3-frame jump, Turkish ADAS HUD MP4 + frame-level JSONL/CSV)
PYTHONPATH=. python scripts/run_video_inference.py \
  --input data/vid \
  --frame-stride 3 \
  --start-sec 6.0 \
  --m2-mode event_driven \
  --quantization int8
```
- **Fallback Demonstration Recording:** A pre-rendered H.264 annotated dashcam demonstration video showing `KEEP_ACTIVE` (Green), `CAUTION_HANDS_ON` (Amber), and `DISENGAGE_TAKEOVER` / `HARD_DISENGAGE` (Red) on local RTX 3050 (`1972.4 MB` Peak VRAM) is saved at [`results/yzm5110/demo_fallback.mp4`](results/yzm5110/demo_fallback.mp4).

---

## 6. Resource Requirements, External Dependencies & Limits of Reproducibility

- **Hardware Resource Requirements:**
  - *Training (Colab Pro):* Single NVIDIA T4 / L4 GPU (`>= 15 GB` VRAM; M2 FP16 LoRA peak `3838 MB`).
  - *Local Inference & Demo:* Tested on **NVIDIA GeForce RTX 3050 Laptop GPU (`4096 MiB` VRAM)**. Measured combined M1 + M2 Peak VRAM is **`1321.56 MB`** (`4-bit NF4`) and **`1972.44 MB`** (`8-bit INT8`), well within the `< 3 GB` edge budget. When `mamba_ssm` CUDA kernels are absent (e.g., Python 3.13), `r4driveguard/models/mambavision.py` automatically registers an exact pure-PyTorch `O(log2 L)` Hillis-Steele parallel selective scan fallback.
- **External Model Dependencies:**
  - First-time initialization downloads `nvidia/MambaVision-T-1K` (with `trust_remote_code=True`) and `Qwen/Qwen2.5-1.5B-Instruct` from **HuggingFace Hub**. No paid cloud APIs or external web services are called during training or inference; once cached locally, the entire pipeline runs offline.
- **Limits of Reproducibility:**
  1. *Upstream HuggingFace Changes:* Because `nvidia/MambaVision-T-1K` uses remote modelling code on HuggingFace Hub, upstream repository edits could alter model loading; our trained `best.pt` and `best_adapter/` checkpoints preserve exact learned weights locally.
  2. *Hardware Floating-Point Non-Determinism:* Greedy decoding (`do_sample=False`) and fixed RNG seeds (`seed=42`) make outputs deterministic on a given GPU, but minor FP16/`bitsandbytes` (`INT8`/`NF4`) rounding differences across GPU architectures (T4 vs. RTX 3050) can slightly shift borderline token probabilities. The deterministic `M1SafetyLock` and `apply_post_llm_safety_clamp` guarantee identical `HARD_DISENGAGE` safety invariants across all hardware.
