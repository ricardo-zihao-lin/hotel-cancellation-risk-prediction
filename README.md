# Hotel Cancellation Risk Prediction

Predict whether a hotel booking will be cancelled using cleaned tabular booking data. **Best verified result: Random Forest test F1 = 0.8235.**

## Problem

Hotel room nights are time-sensitive services: if a room is cancelled too late or left empty, that night cannot simply be stored and sold tomorrow like a physical product. This makes cancellations a revenue-management and operational-planning problem. This project builds a binary classifier for `is_canceled`, where `1` indicates a cancelled booking and `0` indicates a non-cancelled booking.

## Project Background

This project demonstrates an end-to-end tabular machine learning workflow using 2015–2017 booking data from two hotels in Portugal. The work covers data cleaning, EDA, feature engineering, classifier training, model evaluation, and feature importance.

## Data

The project includes `data/hotel_bookings.csv`, a hotel booking dataset covering City Hotel and Resort Hotel bookings in Portugal.

Data source: [Hotel booking demand datasets, Data in Brief](https://www.sciencedirect.com/science/article/pii/S2352340918315191).

The dataset is based on the public "Hotel booking demand datasets" data article by Nuno Antonio, Ana de Almeida, and Luis Nunes, published in Data in Brief / ScienceDirect. The source article is open access and available under a Creative Commons attribution license. It contains booking records for a Resort Hotel and a City Hotel in Portugal; both hotel datasets share the same structure, and booking arrival dates cover 2015-07-01 to 2017-08-31.

The dataset includes booking lead time, hotel type, stay length, guest counts, meal type, country, market segment, room type, deposit type, price (`adr`), special requests, and the cancellation target.

## Approach

- Cleaned missing values, inconsistent records, and unrealistic booking records.
- Converted datatypes safely: categorical features to `category`, integer-like numeric fields to integer types only where valid, and `adr` to float.
- Refactored IQR-based outlier analysis into reusable functions and applied it only to continuous variables where IQR filtering is meaningful.
- Removed leakage-prone outcome columns before modelling.
- Engineered interpretable features: booking lead-time bins, ADR bins, stay-length bins, total nights, and country frequency encoding fitted on the training set.
- Used a stratified 70/30 train/test split to preserve the cancellation rate.
- Compared class-weighted Decision Tree and Random Forest models with F1 as the main selection metric.

## Results

Verified by rerunning `hotel_cancellation_prediction.ipynb` end to end.

Cancellations are the minority class, so accuracy alone may hide missed cancellations. F1 is the main metric because it balances precision and recall for the cancelled class.

| Model | CV F1 | Test Accuracy | Test Precision | Test Recall | Test F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0.8226 | 0.8772 | 0.8699 | 0.7818 | 0.8235 |
| Decision Tree | 0.7602 | 0.8154 | 0.7300 | 0.7874 | 0.7576 |

The Random Forest achieved the best Test F1, with stronger precision than the Decision Tree and similar recall. The model still misses some cancelled bookings, so recall remains an area for improvement.

## How to Run

The dataset is included at `data/hotel_bookings.csv`.

```bash
python -m pip install -r requirements.txt
jupyter notebook hotel_cancellation_prediction.ipynb
```

## Project Structure

```text
data/
  hotel_bookings.csv
  README.md
hotel_cancellation_prediction.ipynb
README.md
requirements.txt
.gitignore
```

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- Matplotlib
- Jupyter Notebook

## Limitations

- The model is trained on historical hotel data from two hotels, so performance may not transfer directly to other markets or booking systems.
- Country frequency encoding is learned only from the training set, so the test set is not used to create this feature.
- Country frequency encoding is still calculated before cross-validation within the training set; a stricter version should place it inside the preprocessing pipeline.
- The model predicts cancellation risk but does not estimate financial impact or recommend operational actions.

## Future Work

- Add time-based validation to test whether the model remains stable across booking seasons.
- Compare additional models such as gradient boosting and calibrated probability models.
- Add probability calibration so predicted cancellation risks can support threshold-based business decisions.
- Move country frequency encoding into a custom scikit-learn transformer so it is fully cross-validation-safe.
- Package the preprocessing and model pipeline into a reusable script for batch scoring.
