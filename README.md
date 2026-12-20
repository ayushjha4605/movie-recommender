# Movie Recommender

A Streamlit app that recommends movies similar to one you liked, using **item-based collaborative filtering** on the **MovieLens** dataset.

## Approach

- Item–item similarity computed with **cosine similarity** over user-rating patterns (scikit-learn)
- Pick a movie, choose how many recommendations you want (5–20), and the app returns the most similar titles with genres and average ratings, sorted by rating
- Precomputed artefacts (`movies.pkl`, `item_sim.pkl`, `matrix.pkl`) are loaded at startup for fast inference

> Note: this is collaborative filtering from ratings, not a TF-IDF/content-based system.

## How to run

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Repository contents

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI and recommendation logic |
| `movies.pkl` | Movie metadata (title, genres, average rating) |
| `item_sim.pkl` / `matrix.pkl` | Precomputed similarity / rating matrix |
| `requirements.txt` | Python dependencies |

## Limitations & next steps

- Cold-start: movies or users with few ratings get weaker recommendations.
- Offline evaluation (e.g. precision@k / recall@k on a held-out split) is not yet included; adding it, plus the data-preparation code and MovieLens version/size used, is the next step.
- Planned: hybrid content + collaborative model and example recommendation lists in this README.

## Author

Ayush Kumar Jha — BS Computer Science & Data Analytics, IIT Patna (Class of 2028).
