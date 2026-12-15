# EcoSound AI

Self-supervised acoustic change detection for environmental soundscapes. This repository accompanies the MSc thesis
*Self-Supervised AI for Generalizable Ecological Change Detection from Environmental Soundscapes*.

EcoSound AI is a Streamlit application. You upload two recordings, hear and see how they differ, and read an
evidence-based explanation of what changed.

## How it works

1. **Self-supervised representation.** Each recording is converted to 16 kHz mono, cut into 5-second segments and encoded
   by [BEATs](https://github.com/microsoft/unilm/tree/master/beats), an audio transformer pre-trained with self-supervised
   learning on unlabelled audio. BEATs is used frozen: no fine-tuning and no species labels.
2. **Temporal aggregation.** Segment embeddings are averaged into recording embeddings, and recordings from one site and
   date into a site-date embedding.
3. **Unsupervised change models.** Two separate IsolationForest models score how unusual a change is:
   change detection (daily change rate between consecutive site-dates) and habitat generalization
   (768-D embedding difference, evaluated on held-out sites).
4. **Evidence-based explanation.** Plain-language findings are generated only from measured acoustic features and model outputs.

The representation is self-supervised; the change detectors are unsupervised. No labelled ecological events exist for these
data, so results mean *acoustically unusual*, not *ecologically changed*.

## Data

BirdCLEF 2025 soundscapes (secondary data): 9,726 recordings, 56 sites, 38 dates, 1,680 observed site-dates.
The audio is not included; obtain it from the [Kaggle competition](https://www.kaggle.com/competitions/birdclef-2025)
under its terms.

## Run the app

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
streamlit run app/app.py
```

The BEATs checkpoint (`BEATs_iter3.pt`, about 345 MB) is not stored in Git. Download it from the official BEATs release and
place it at `models/BEATs_iter3.pt`. The saved change and generalization models and the aggregated embeddings are in `models/`.

Optional: the *Pipeline validation* check on the *Reports & validation* page re-embeds reference recordings. Point it at your copy of the BirdCLEF 2025 `train_soundscapes` folder with the `ECOSOUND_REFERENCE_AUDIO` environment variable (switch on *Developer diagnostics* to see it).

## Repository layout

| Path | Contents |
|---|---|
| `app/app.py` | The Streamlit application |
| `src/embeddings/beats_official/` | BEATs source code (Microsoft, MIT licence) |
| `models/` | Saved IsolationForest models and temporal-aggregation arrays |
| `notebooks/` | Thesis notebooks, in the order below |
| `requirements.txt` | Python dependencies |

## Notebooks

Run in this order (they were developed in Google Colab with data on Google Drive; adjust the paths to your own setup):

1. `data_suitability.ipynb` and `data_exploration.ipynb`: dataset checks and exploration
2. `audio processing.ipynb`: BEATs embedding extraction (embeddings were pre-computed)
3. `Temporal_Aggregation.ipynb`: recording and site-date embeddings
4. `Ecological Change Detection.ipynb`: change-detection model
5. `Generalization and Evaluation.ipynb`: held-out-site evaluation and model comparison

## Limitations

- Anomaly flags are screening signals, not confirmed ecological events.
- Scores from dates with fewer than 4 recordings are indicative only; sparsely sampled dates are flagged far more often in the reference data.
- Analysis covers 0 to 8 kHz, because BEATs operates at 16 kHz.
- The site split and threshold fitting are still being audited for leakage.

## References

- Chen et al. (2023). *BEATs: Audio Pre-Training with Acoustic Tokenizers.*
- BirdCLEF 2025, Kaggle.
