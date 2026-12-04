# NHL Draft – will the player play at least 100 NHL games?

Project for the course Mathematical Software (0MS), VUT Brno.

Three models (decision tree, random forest, logistic regression) predict from
draft information whether a drafted player will play at least 100 NHL games.

## Requirements

```
pip install pandas scikit-learn matplotlib
```

## How to run

```
python src/models.py
```

Results are written to `cleaning_report.txt`, `data_stats.txt` and `model_results.txt`.

To create the graphs for the poster (saved to `poster_graphs/`):

```
python src/poster_graphs.py
```
