![EEG Stress Detection — a signal-processing and LSTM research demo](docs/assets/banner.svg)

# EEG Stress Detection

A Streamlit research demo that loads MATLAB EEG recordings, transforms them into model inputs and visualizes the supplied LSTM model's outputs.

**Python 3.10 · TensorFlow · SciPy · scikit-learn · Streamlit · Matplotlib**

## The implemented signal path

```mermaid
flowchart LR
  MAT[MAT file with Data matrix] --> T[Transpose channels and time]
  T --> Scale[Fit StandardScaler on this recording]
  Scale --> Windows[Non-overlapping 32-point windows]
  Windows --> Mean[Average across channels]
  Mean --> LSTM[Saved LSTM model]
  LSTM --> Summary[Mean score and threshold label]
  Summary --> Plots[Waveform and score plots]
  Summary --> Gemini[Optional remote text interpretation]
```

The upload path expects a numeric `Data` matrix conventionally shaped **32 channels × time samples**. It averages model scores over all segments and labels the result “Stressed” above 0.5, otherwise “Relaxed.”

An application screenshot is withheld because the declared TensorFlow package could not install on this Mac. The diagram documents the preserved inference path; only the key lookup was changed with approval.

## Research interpretation

- The displayed happiness, calmness, anxiety, anger, focus and confidence values are arithmetic transformations of score and variability. They are **not separately trained emotion predictions**.
- The app is file based. It does not implement live EEG acquisition or headset integration.
- The notebook contains multiple exploratory pipelines, including Welch band-power features and recurrent models. The deployed upload path uses standardized windows averaged across channels; it does not use those band-power features.
- Training scales data before splitting and reuses a fitted model across validation folds. The application also transforms inference data differently from the notebook's training examples. These limit the interpretation of the recorded evaluation.

No independent accuracy, diagnostic validity or calibrated probability is established. This project should be presented as an experimental software and signal-processing study.

## Local setup and current runtime blocker

The supplied runtime targets **Python 3.10** and pins `tensorflow-cpu==2.12.0`. Package availability is platform dependent. See [verification](docs/VERIFICATION.md) for the actual installation outcome on the inspection machine.

```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Before startup, run `export GEMINI_API_KEY="your-own-key"` in that terminal. Use [.env.example](.env.example) as a variable reference. Run from the repository root: model paths are relative to the process working directory. The app first loads `my_model.h5` and then tries the `saved_model/` fallback. Open `http://127.0.0.1:8501`.

The owner-approved publishing copy reads its key from `GEMINI_API_KEY`. Export that variable before starting Streamlit; the app does not automatically load `.env`. Rotate the previously embedded key. Remote interpretation is automatically requested after analysis; review that data flow before processing personal recordings.

Raw subject recordings are withheld from the publishing copy because consent and redistribution rights were not supplied. The sample checkbox therefore needs owner-provided, permitted sample data at its expected path. Upload your own authorized file instead; no fake patient or application results have been created.

<details>
<summary>Files to inspect</summary>

| Path | Role |
| --- | --- |
| `app.py` | Streamlit UI, preprocessing, inference and Gemini text call |
| `EEG_model_training.ipynb` | Unchanged exploratory notebook with saved outputs |
| `my_model.h5` | Primary model artifact |
| `saved_model/` | Alternate saved-model artifact used as fallback |
| `requirements.txt`, `runtime.txt` | Existing dependency and runtime declarations |

</details>

## Provenance

The supplied README referenced [loadingscreen78/Stress-Detection-using-EEG-SIgnal](https://github.com/loadingscreen78/Stress-Detection-using-EEG-SIgnal). That attribution is retained here without claiming sole authorship. No LICENSE file was supplied, so the earlier README's MIT badge is not treated as a verified license grant. Confirm ownership and upstream terms before public release.

[Methodology notes](docs/METHODOLOGY.md) · [Verification and known issues](docs/VERIFICATION.md)
