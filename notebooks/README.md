# Notebooks

The pipeline does not depend on notebooks; every result comes from `python run.py ...`.
Use this folder for exploratory work that reads the saved outputs, for example:

```python
import pandas as pd
folds = pd.read_csv("../results/tables/GSE46687/nested_cv_folds.csv")
sel = pd.read_csv("../results/tables/GSE46687/nested_cv_selection_frequency.csv", index_col=0)
```

Do not fit models on full datasets here and report them as test results.
