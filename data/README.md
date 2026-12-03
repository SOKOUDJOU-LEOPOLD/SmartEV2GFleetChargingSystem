# data/

Downloaded datasets live here and are **not committed** (see `.gitignore`).

| Dataset | Phase | How to get it |
|---|---|---|
| ACN-Data (Caltech / JPL charging sessions) [R2] | 6 | `python scripts/download_acn.py` (needs `ACN_API_TOKEN` in `.env`, free at https://ev.caltech.edu/dataset). Writes `data/acn/raw/<site>/<YYYY-MM>.jsonl` and `data/acn/sessions.csv` (~15 min; resumable). Then `python scripts/analyze_acn.py` |

EV2Gym's own data (prices, arrival distributions, EV specs) ships inside the `ev2gym` package.
