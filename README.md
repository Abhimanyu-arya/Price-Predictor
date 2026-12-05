# 🏠 UrbanNest Rent Predictor

A machine-learning web app that estimates the **monthly rent of a residential property** in Indian cities (Mumbai, Pune, Delhi and Hisar) from its location, size, layout, furnishing and listing details.

Built with **scikit-learn** (Random Forest regression) and served through an interactive **Streamlit** UI, containerised with **Docker** and deployed on **Hugging Face Spaces**.

**🔗 Live demo:** [huggingface.co/spaces/Abhimanyy/predictor](https://huggingface.co/spaces/Abhimanyy/predictor)

<p align="center"><img src="assets/screenshot.png" alt="UrbanNest Rent Predictor screenshot" width="600"></p>

---

## Features

- Pick a **city** and the app shows only the **localities** in that city
- Inputs: property type, furnishing status, BHK/RK, size (sq ft), rooms, bathrooms, balconies, security deposit, price negotiability and days since listing
- The latitude and longitude for a locality are filled in from the average of its listings in the training data
- Instant rent estimate in ₹

## Dataset

`Dataset/train.csv` has **11,128 rental listings** with 15 columns:

| City   | Listings |
|--------|---------:|
| Delhi  | 4,000 |
| Mumbai | 3,994 |
| Pune   | 3,128 |
| Hisar  | 6 |

Rent ranges from ₹1,500 to ₹30 lakh per month (median ₹33,000).

| Column | Description |
|---|---|
| `location`, `city` | Locality and city |
| `latitude`, `longitude` | Coordinates of the listing |
| `price` | **Target:** monthly rent (₹) |
| `numBathrooms`, `numBalconies`, `rooms_num` | Layout |
| `Size_ft²` | Carpet/built-up area in sq ft |
| `BHK` | 1 = BHK, 0 = RK |
| `Status` | Unfurnished / Semi-Furnished / Furnished |
| `property_type` | Apartment, Studio Apartment, Independent Floor, Independent House, Villa, Penthouse |
| `isNegotiable` | Whether the price is negotiable (0/1) |
| `SecurityDeposit` | Security deposit (₹) |
| `verification_days` | Days since the listing was verified/posted |

The dataset was provided as part of the course **CS 203: Software Tools and Techniques for AI**. The held-out `test.csv` used for evaluation isn't included in this repo.

## Model and training

Training and tuning are in [`notebooks/train_and_tune.ipynb`](notebooks/train_and_tune.ipynb).

1. **Preprocessing.** The four categorical columns (`city`, `Status`, `property_type`, `location`) are label-encoded, and the encoders are saved to `models/encoders.pkl` so the app uses the same mapping. Localities that weren't in the training data are mapped to `-1` at test time.
2. **Hyperparameter tuning.** Three search strategies were compared on a `RandomForestRegressor`, each with 5-fold cross-validation scored on MAE:
   - **Grid search**: 60 combinations of `n_estimators ∈ {50…200}`, `max_depth ∈ {10…30}`, `min_samples_split ∈ {2, 5, 8}`
   - **Random search**: 60 samples from the same ranges
   - **Bayesian optimisation** with **Optuna**: 60 trials

   Runs were tracked with **Trackio**.
3. **Final model.** Retrained on the full training set with the best parameters and evaluated on a held-out test set.

| | |
|---|---|
| Algorithm | `RandomForestRegressor` (scikit-learn) |
| Best hyperparameters | `n_estimators=200`, `max_depth=25`, `min_samples_split=2` |
| Best 5-fold CV MAE (grid search) | ₹13,269 |
| **Test MAE** | **₹12,417** |
| Training MAE | ₹4,914 |
| Features | 14 |

For scale, the median rent is ₹33,000. The gap between training and test MAE shows the forest overfits somewhat, which is typical for deep random forests.


## Project structure

```
Price-Predictor/
├── app.py                 # Streamlit app
├── assets/
│   └── screenshot.png
├── Dataset/
│   └── train.csv          # Rental listings
├── models/
│   ├── encoders.pkl       # LabelEncoders for city, location, Status, property_type
│   └── best_rf_model.pkl  # Trained model (~145 MB, not in git, see below)
├── notebooks/
│   └── train_and_tune.ipynb  # Encoding, hyperparameter search, final training and evaluation
├── requirements.txt          # App dependencies
├── requirements-train.txt    # Extra dependencies for the notebook
├── Dockerfile
└── LICENSE
```

## Running locally

### 1. Get the trained model

`best_rf_model.pkl` is about 145 MB, which is over GitHub's 100 MB file limit, so it isn't in this repo. Download it from the Hugging Face Space and put it at `models/best_rf_model.pkl`:

```bash
curl -L -o models/best_rf_model.pkl https://huggingface.co/spaces/Abhimanyy/predictor/resolve/main/models/best_rf_model.pkl
```

### 2a. With Python

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

### 2b. With Docker

```bash
docker build -t rent-predictor .
docker run -p 7860:7860 rent-predictor
```

Then open http://localhost:7860.

### Retraining

```bash
pip install -r requirements-train.txt
```

Then run `notebooks/train_and_tune.ipynb`. It was written for Google Colab, so change the `/content/...` file paths to `Dataset/train.csv` when running locally. The full grid, random and Optuna search fits about 900 forests, so expect it to take a while.

## Limitations

- Hisar has only 6 listings, so its predictions are unreliable.
- Coordinates are averaged per locality, so the app can't tell apart two properties in the same locality.
- Label encoding gives locations an arbitrary order. Target encoding might work better.
- Rents are heavily right-skewed (a few listings are in lakhs), which affects the error on luxury properties.

## Tech stack

Python · pandas · NumPy · scikit-learn · Optuna · Trackio · Streamlit · Docker · Hugging Face Spaces

## License

[MIT](LICENSE)
