# Gelato Lab: ice cream sales ML web app

Every number in the UI comes from `ml/train_and_export.py`, run on `data/Ice-cream-sales-dataset.csv`.

## Run (PowerShell, from the project folder)

```powershell
uv venv --python 3.12 .venv; uv pip install --python .venv -r requirements.txt
```

```powershell
.venv\Scripts\python ml\train_and_export.py
```

```powershell
.venv\Scripts\python -m http.server 8765 --bind 127.0.0.1 -d web
```

Open <http://localhost:8765>. A copied `.venv` does not survive moving the folder: recreate it with the first command.

Three.js, GSAP and the fonts load from public CDNs, so the page needs internet access.

## Checks

```powershell
.venv\Scripts\python -m unittest discover -s ml
```

```powershell
node ml\parity.mjs
```

The first covers parsing and leakage; the second proves the browser inference matches scikit-learn.

## Decisions to defend

| Topic | Decision |
|---|---|
| `"None"` rain | Means "no rain". pandas reads it as NaN by default, so `keep_default_na=False`. |
| Rain categories | None/Light/Moderate/Heavy/Extreme = 0/5/15/30/45 mm. This is an assumption. |
| Order | types, duplicates, drop missing target, split, then fit everything on train. |
| Outliers | 3×IQR inside 10 °C bins plus a valid temperature range of −10..50 °C. A global IQR fence deletes real cold days because sales are U-shaped over temperature. Bin width and multiplier were chosen on train only. |
| Evaluation | The test set is filtered with train-fitted fences. Unfiltered test metrics are reported too. |
| CV | Outlier fences, imputer and scaler are refitted inside every fold. |
| Degree | GridSearchCV picks 4, but its lead over 2 is far below one standard error. Degree 2 is the simpler choice. |
| Class labels | Tertiles of cleaned train sales. They define the task and are not refitted per fold. |
| Injected outliers | "Sales > 4000" is used only to evaluate the outlier rule (the data has no values from 2500 to 8000). |

## Share as one file

```powershell
.venv\Scripts\python ml\build_standalone.py
```

Writes `GelatoLab.html`, which opens by double click (internet still needed for the CDN libraries).
