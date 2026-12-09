# predict anime score

A model that predicts the [AniList](https://anilist.co) mean score (0-100) of an anime
using mostly information that is known **before** its release. Test it [here](https://anidash.streamlit.app/predictor)

> This is my first machine learning model. It surely contains errors and things that
> could have been done better.

## What the model does

Given an anime, it estimates the mean score it will end up with on AniList.

Since the goal is to predict future anime, everything that only exists after the
release (popularity, rank, members, favorites, watching...) was excluded. The model
uses:

- type, source, number of episodes and episode duration
- release season and year, country of origin (Japan or China)
- genres and tags
- main studios, number of studios involved and main staff
- streaming sites, whether it has an English title, whether it is adult
- relations: whether it is a prequel, sequel, parent, side story, spin-off, summary or
  alternative version of another show

Two of them are not completely clean:

- **Relations** come from AniList as it is today, not as it was at release, so they can
  depend on shows made later (an anime only becomes a prequel once its sequel exists).
  This is future information, kept on purpose.
- **Streaming sites** may be added once the anime is released, so they might carry some
  post-release information.

It was trained with finished Japanese and Chinese anime (excluding music videos)
released before 2026. Korean anime were removed because the model made large errors
with them twice as often as with the rest. The 2026 ones were kept apart for the final test.

The model is a scikit-learn pipeline: the preprocessing in
[`anime_transformers.py`](anime_transformers.py) followed by a
`HistGradientBoostingRegressor`. The steps are explained in [`notebooks/`](notebooks/),
in this order:

| notebook | what it does |
|---|---|
| `clean` | cleans the pre-2026 anime (train set) |
| `clean_test` | cleans the 2026 anime (test set) |
| `train_1` | compares HistGradientBoosting and RandomForest with nested cross validation |
| `train_2` | tunes the encoders and the model, trains and saves `model/pipe.joblib` |
| `test` | scores the model on the test set |

The search results are in [`notebooks/outcomes/`](notebooks/outcomes/).

## Final scores

Errors are in score points, on the 0-100 scale.

| Set | Entries | RMSE | MAE | R² |
|---|---|---|---|---|
| Cross validation (5 folds, pre-2026 anime) | 17,611 | 6.30 | - | 0.70 |
| Test (2026 anime) | 402 | 6.69 | 5.11 | 0.58 |
| Test, only Japanese | 339 | 6.31 | 4.88 | 0.60 |
| Test, only Chinese | 63 | 8.43 | 6.33 | 0.46 |

R² compares the model with always predicting the mean score of the same set, which
gives an RMSE of 11.48 in cross validation and 10.28 in the whole test set.

Both scores have their limits:

- **Cross validation** uses all the pre-2026 anime, but the same folds were used to take
  decisions while building the model (thresholds, encodings, hyperparameters), so its
  scores might be optimistic.
- **Test** was kept apart while building the model, but it only has 402 entries (63 of
  them Chinese), all from the same year and all already finished. It does not
  necessarily reflect accurately the precision and capacities of the model.

The model is clearly worse with Chinese anime.

## Errors in the test set

![Histogram of real minus predicted score in the test set](images/hist_test.png)

Distribution of `real - predicted` for the 402 anime of the test set, with its mean
and 1, 2 and 3 standard deviations. On average the real score was 1.7 points higher
than the predicted one.

With so few entries each bar holds only a handful of anime, so the shape of this
chart could change quite a bit with more data. The box plot is in
[`./images/`](images/).

## Most important features

To see which features the model relies on most, each feature of the test set was
shuffled across rows 20 times (the others left as they were) and the RMSE was computed
again. The table shows how much the RMSE went up compared with the unshuffled 6.69, in
score points, as the mean and standard deviation of the 20 shuffles.

| Feature | RMSE increase | Std |
|---|---|---|
| tags | 2.48 | 0.20 |
| type | 0.90 | 0.10 |
| country_of_origin | 0.54 | 0.06 |
| episode_duration_min | 0.53 | 0.08 |
| main_studios | 0.49 | 0.08 |
| is_sequel | 0.48 | 0.07 |
| genres | 0.45 | 0.06 |
| streaming_sites | 0.27 | 0.06 |
| source | 0.21 | 0.05 |
| episodes | 0.13 | 0.05 |
| has_english_title | 0.11 | 0.03 |
| n_studios_involved | 0.08 | 0.03 |
| main_staff | 0.06 | 0.03 |
| is_prequel | 0.05 | 0.05 |
| is_side_story | 0.04 | 0.02 |
| release_season | 0.02 | 0.02 |
| is_summary | 0.01 | 0.02 |
| is_adult | 0.01 | 0.01 |
| is_parent | 0.00 | 0.00 |
| is_spin_off | 0.00 | 0.00 |
| release_year | 0.00 | 0.00 |
| n_streaming_sites | 0.00 | 0.00 |
| is_alternative | -0.01 | 0.01 |

Tags matter by far the most: shuffling them alone takes the RMSE from 6.69 to about 9.2.

Some values need context:

- **release_year** is 0 because every anime in the test set is from 2026, so shuffling
  it changes nothing. It does not mean the model ignores the year.
- **n_streaming_sites** is 0 because the final pipeline drops it.
- **is_alternative** is slightly negative, so shuffling it made the RMSE a tiny bit
  better. That is within noise and only means the feature does not help on this set.

These numbers come from the same 402 anime as the test scores, so they share its limits.

## How to run

Install the dependencies with one of these options.

```bash
# conda
conda env create -f environment.yml
conda activate anime_pred

# pip
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# uv
uv venv --python 3.13
source .venv/bin/activate
uv pip install -r requirements.txt
```

Then start Jupyter with `jupyter notebook`, open the notebooks in `notebooks/` and run
them in this order:

| notebook | reads | writes |
|---|---|---|
| `clean.ipynb` | `data/train/anime.csv` | `data/train/anime_clean.csv` |
| `clean_test.ipynb` | `data/train/anime.csv` | `data/test/test_clean.csv` |
| `train_1.ipynb` | `data/train/anime_clean.csv` | `notebooks/outcomes/nested_cv_results.md` |
| `train_2.ipynb` | `data/train/anime_clean.csv` | `model/pipe.joblib`, `notebooks/outcomes/hgb_final_search_*` |
| `test.ipynb` | `data/test/test_clean.csv`, `model/pipe.joblib` | nothing, shows the scores and two charts |

The searches of `train_1` and `train_2` take hours. `train_1` is not needed to get the
model, its result is already written into `train_2`.

The clean data and the trained model are already in the repo, so `test.ipynb` can be
run directly.

## Credits

- **[AniList](https://anilist.co)** is the rightful owner of the information. They
  collect it and provide the API it comes from.

This project is not affiliated with AniList.
