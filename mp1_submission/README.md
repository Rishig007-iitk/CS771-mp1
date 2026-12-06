# CS771 Mini-Project 1 submission

| File | Contents |
|---|---|
| `report.pdf` | Report: Parts 0-5, limitations, Use of AI tools |
| `report_tex/` | LaTeX source of the report and its figures |
| `main.ipynb` | Parts 0-5 in one notebook, executed top to bottom |
| `kanpur_hourly_clean.csv` | Part 0 output: hourly long table with a `flag` column, gaps not filled |
| `submission/forecast.py` | Part 5 forecast function |
| `submission/model.pkl` | Final kernel ridge as numpy arrays |
| `submission/bihar_stations.csv` | Station coordinates used by `forecast.py` |

## Running

Put these files next to the course package's `data/` and `starter/` folders, then

```
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 main.ipynb
python starter/check_submission.py submission
```

`main.ipynb` took about 21 minutes on a laptop and rewrites `submission/model.pkl` and `kanpur_hourly_clean.csv`.
Tested with Python 3.12, numpy 2.4, pandas 3.0, scikit-learn 1.8.
