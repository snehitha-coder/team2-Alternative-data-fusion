import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 45

os.environ["PYTHONHASHSEED"] = str(SEED)

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

tf.config.experimental.enable_op_determinism()


# ============================================================
# 2. CONFIGURATION
# ============================================================

STOCK_FILE = "data/nifty50.csv"
NEWS_FILE = "results/daily_et_sentiment.csv"

OUTPUT_BACKTEST = "results/phase3_experiment_b_backtest.csv"
OUTPUT_METRICS = "results/phase3_experiment_b_metrics.csv"
OUTPUT_HISTORY = "results/phase3_experiment_b_training_history.csv"
OUTPUT_CONFIG = "results/phase3_experiment_b_config.csv"

CHECKPOINT_PATH = "results/phase3_experiment_b_best.weights.h5"

SEQ_LEN = 5

UNITS = 32
UPDATE_INTERVALS = [1, 3, 5]

LEARNING_RATE = 0.0005

EPOCHS = 100
BATCH_SIZE = 32

TRAIN_START = pd.Timestamp("2023-01-01")
TRAIN_END = pd.Timestamp("2023-12-31")

TEST_START = pd.Timestamp("2024-01-01")
TEST_END = pd.Timestamp("2024-12-31")

VALIDATION_RATIO = 0.20


# ============================================================
# 3. LOAD STOCK DATA
# ============================================================

print("=" * 65)
print("EXPERIMENT B - DCWRNN + FINANCIAL NEWS SENTIMENT")
print("=" * 65)

print("\nLoading stock data...")

data = pd.read_csv(
    STOCK_FILE,
    parse_dates=["Date"]
)

data.set_index("Date", inplace=True)
data = data.sort_index()

print(f"Stock rows: {len(data)}")
print(
    f"Stock range: "
    f"{data.index.min().date()} -> "
    f"{data.index.max().date()}"
)


# ============================================================
# 4. EXACT BASELINE ADAPTIVE KALMAN FILTER
# ============================================================

print("\nApplying Adaptive Kalman Filter...")

z = data["Close"].dropna().values

akf_scaler = MinMaxScaler()

z_norm = akf_scaler.fit_transform(
    z.reshape(-1, 1)
).flatten()

n = len(z_norm)

x = np.zeros(n)
P = np.zeros(n)
Q = np.zeros(n)
R = np.zeros(n)
K = np.zeros(n)

x[0] = z_norm[0]
P[0] = 1.0
Q[0] = 1e-5
R[0] = 0.01

alpha = 0.5
beta = 0.5
eps = 1e-4

for k in range(1, n):

    x_pred = x[k - 1]
    P_pred = P[k - 1] + Q[k - 1]

    K[k] = P_pred / (
        P_pred + R[k - 1]
    )

    x[k] = (
        x_pred
        + K[k] * (z_norm[k] - x_pred)
    )

    P[k] = (
        1 - K[k]
    ) * P_pred

    Q[k] = max(
        beta * Q[k - 1]
        + (1 - beta) * abs(P_pred - P[k - 1]),
        eps
    )

    R[k] = max(
        alpha * R[k - 1]
        + (1 - alpha) * (z_norm[k] - x[k]) ** 2,
        eps
    )

x_est = akf_scaler.inverse_transform(
    x.reshape(-1, 1)
).flatten()


# ============================================================
# 5. CREATE FILTERED DATAFRAME
# ============================================================

filtered_df = pd.DataFrame({

    "Date": data.index,

    "Filtered_Close": x_est,

    "High": data["High"].values.flatten(),

    "Low": data["Low"].values.flatten(),

    "Close": data["Close"].values.flatten(),

    "Open": data["Open"].values.flatten(),

    "Volume": data["Volume"].values.flatten()

})

filtered_df.set_index(
    "Date",
    inplace=True
)


# ============================================================
# 6. EXACT BASELINE TECHNICAL INDICATORS
# ============================================================

print("Calculating technical indicators...")


filtered_df["EMA_9"] = (
    filtered_df["Filtered_Close"]
    .ewm(
        span=9,
        adjust=False
    )
    .mean()
)


filtered_df["EMA_21"] = (
    filtered_df["Filtered_Close"]
    .ewm(
        span=21,
        adjust=False
    )
    .mean()
)


delta = (
    filtered_df["Filtered_Close"]
    .diff()
)

gain = delta.clip(
    lower=0
)

loss = -delta.clip(
    upper=0
)

avg_gain = (
    gain
    .rolling(window=14)
    .mean()
)

avg_loss = (
    loss
    .rolling(window=14)
    .mean()
)

rs = avg_gain / avg_loss

filtered_df["RSI_14"] = (
    100
    - (
        100 / (1 + rs)
    )
)


filtered_df["HL"] = (
    filtered_df["High"]
    - filtered_df["Low"]
)

filtered_df["HC"] = (
    filtered_df["High"]
    - filtered_df["Filtered_Close"].shift()
).abs()

filtered_df["LC"] = (
    filtered_df["Low"]
    - filtered_df["Filtered_Close"].shift()
).abs()

filtered_df["TR"] = (
    filtered_df[
        ["HL", "HC", "LC"]
    ]
    .max(axis=1)
)

filtered_df["ATR_14"] = (
    filtered_df["TR"]
    .rolling(window=14)
    .mean()
)


# ============================================================
# 7. REMOVE INDICATOR WARM-UP NaNs
# ============================================================

technical_features = [
    "Filtered_Close",
    "EMA_9",
    "EMA_21",
    "ATR_14",
    "RSI_14"
]

filtered_df.dropna(
    inplace=True
)


# ============================================================
# 8. LOAD DAILY NEWS SENTIMENT
# ============================================================

print("\nLoading daily news sentiment...")

news_df = pd.read_csv(
    NEWS_FILE,
    parse_dates=["Trading_Date"]
)

news_df = news_df.rename(
    columns={
        "Trading_Date": "Date"
    }
)

news_df = news_df.sort_values(
    "Date"
)

print(f"News days: {len(news_df)}")

print(
    f"News range: "
    f"{news_df['Date'].min().date()} -> "
    f"{news_df['Date'].max().date()}"
)


# ============================================================
# 9. MERGE STOCK FEATURES + NEWS
# ============================================================

print("\nMerging technical features with news sentiment...")

news_columns = [
    "Date",
    "Daily_Sentiment",
    "News_Count",
    "Positive_Ratio",
    "Negative_Ratio",
    "Neutral_Ratio"
]

news_df = news_df[
    news_columns
]

experiment_df = (
    filtered_df
    .reset_index()
    .merge(
        news_df,
        on="Date",
        how="inner"
    )
)

experiment_df = (
    experiment_df
    .sort_values("Date")
    .reset_index(drop=True)
)


print(
    f"Merged rows before experiment window: "
    f"{len(experiment_df)}"
)


# ============================================================
# 10. RESTRICT TO 2023-2024
# ============================================================

experiment_df = experiment_df[
    (
        experiment_df["Date"] >= TRAIN_START
    )
    &
    (
        experiment_df["Date"] <= TEST_END
    )
].copy()

experiment_df.reset_index(
    drop=True,
    inplace=True
)


# ============================================================
# 11. VALIDATE EXPERIMENT DATA
# ============================================================

print("\nEXPERIMENT DATA")
print("-" * 65)

print(
    f"Rows: {len(experiment_df)}"
)

print(
    f"First date: "
    f"{experiment_df['Date'].min().date()}"
)

print(
    f"Last date: "
    f"{experiment_df['Date'].max().date()}"
)

print(
    f"2023 rows: "
    f"{len(experiment_df[experiment_df['Date'].dt.year == 2023])}"
)

print(
    f"2024 rows: "
    f"{len(experiment_df[experiment_df['Date'].dt.year == 2024])}"
)


required_columns = [
    "Date",
    "Filtered_Close",
    "EMA_9",
    "EMA_21",
    "ATR_14",
    "RSI_14",
    "Daily_Sentiment"
]

missing_columns = [
    c
    for c in required_columns
    if c not in experiment_df.columns
]

if missing_columns:

    raise ValueError(
        f"Missing columns: {missing_columns}"
    )


missing_values = (
    experiment_df[required_columns]
    .isna()
    .sum()
)

print("\nMissing values:")

print(
    missing_values[
        missing_values > 0
    ]
)

if missing_values.sum() > 0:

    raise ValueError(
        "Missing values detected."
    )


# ============================================================
# 12. FEATURES
# ============================================================

FEATURES = [
    "Filtered_Close",
    "EMA_9",
    "EMA_21",
    "ATR_14",
    "RSI_14",
    "Daily_Sentiment"
]

TARGET = "Filtered_Close"

print("\nFEATURES")

for i, feature in enumerate(
    FEATURES,
    start=1
):

    print(
        f"{i}. {feature}"
    )


# ============================================================
# 13. TRAIN / TEST DATAFRAME SPLIT
# ============================================================

train_df = experiment_df[
    (
        experiment_df["Date"] >= TRAIN_START
    )
    &
    (
        experiment_df["Date"] <= TRAIN_END
    )
].copy()

test_df = experiment_df[
    (
        experiment_df["Date"] >= TEST_START
    )
    &
    (
        experiment_df["Date"] <= TEST_END
    )
].copy()


print("\nTRAIN / TEST PERIOD")
print("-" * 65)

print(
    f"Training period: "
    f"{train_df['Date'].min().date()} -> "
    f"{train_df['Date'].max().date()}"
)

print(
    f"Training rows: {len(train_df)}"
)

print(
    f"Testing period: "
    f"{test_df['Date'].min().date()} -> "
    f"{test_df['Date'].max().date()}"
)

print(
    f"Testing rows: {len(test_df)}"
)


# ============================================================
# 14. TRAIN / VALIDATION SPLIT
# ============================================================

validation_size = int(
    len(train_df) * VALIDATION_RATIO
)

train_model_df = train_df.iloc[
    :-validation_size
].copy()

validation_df = train_df.iloc[
    -validation_size:
].copy()


print("\nMODEL TRAIN / VALIDATION SPLIT")
print("-" * 65)

print(
    f"Model training: "
    f"{train_model_df['Date'].min().date()} -> "
    f"{train_model_df['Date'].max().date()}"
)

print(
    f"Model training rows: "
    f"{len(train_model_df)}"
)

print(
    f"Validation: "
    f"{validation_df['Date'].min().date()} -> "
    f"{validation_df['Date'].max().date()}"
)

print(
    f"Validation rows: "
    f"{len(validation_df)}"
)

print(
    f"Final test: "
    f"{test_df['Date'].min().date()} -> "
    f"{test_df['Date'].max().date()}"
)

print(
    f"Final test rows: "
    f"{len(test_df)}"
)


# ============================================================
# 15. SCALE FEATURES
# ============================================================

print(
    "\nScaling features using MODEL TRAINING DATA only..."
)

feature_scaler = MinMaxScaler()

train_X_values = (
    feature_scaler
    .fit_transform(
        train_model_df[FEATURES]
    )
)

validation_X_values = (
    feature_scaler
    .transform(
        validation_df[FEATURES]
    )
)

test_X_values = (
    feature_scaler
    .transform(
        test_df[FEATURES]
    )
)


# ============================================================
# 16. SCALE TARGET
# ============================================================

target_scaler = MinMaxScaler()

train_y_values = (
    target_scaler
    .fit_transform(
        train_model_df[[TARGET]]
    )
    .flatten()
)

validation_y_values = (
    target_scaler
    .transform(
        validation_df[[TARGET]]
    )
    .flatten()
)

test_y_values = (
    target_scaler
    .transform(
        test_df[[TARGET]]
    )
    .flatten()
)


# ============================================================
# 17. CREATE SEQUENCES
# ============================================================

def create_sequences(
    features,
    target,
    dates,
    seq_len
):

    X = []
    y = []
    target_dates = []

    for i in range(
        len(features) - seq_len
    ):

        X.append(
            features[
                i:i + seq_len
            ].astype(np.float32)
        )

        y.append(
            target[
                i + seq_len
            ]
        )

        target_dates.append(
            dates[
                i + seq_len
            ]
        )

    return (
        np.array(X),
        np.array(y),
        pd.DatetimeIndex(
            target_dates
        )
    )


X_train, y_train, train_dates = (
    create_sequences(
        train_X_values,
        train_y_values,
        train_model_df["Date"].values,
        SEQ_LEN
    )
)

X_val, y_val, val_dates = (
    create_sequences(
        validation_X_values,
        validation_y_values,
        validation_df["Date"].values,
        SEQ_LEN
    )
)

X_test, y_test, test_dates = (
    create_sequences(
        test_X_values,
        test_y_values,
        test_df["Date"].values,
        SEQ_LEN
    )
)


print("\nSEQUENCES")
print("-" * 65)

print(
    f"X_train: {X_train.shape}"
)

print(
    f"y_train: {y_train.shape}"
)

print(
    f"X_val  : {X_val.shape}"
)

print(
    f"y_val  : {y_val.shape}"
)

print(
    f"X_test : {X_test.shape}"
)

print(
    f"y_test : {y_test.shape}"
)


# ============================================================
# 18. EXACT BASELINE DCWRNN CELL
# ============================================================

@tf.keras.utils.register_keras_serializable()
class DCWRNNCell(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        units,
        update_interval,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.units = units
        self.update_interval = (
            update_interval
        )

    def build(
        self,
        input_shape
    ):

        self.W_h = self.add_weight(
            shape=(
                self.units,
                self.units
            ),
            initializer="glorot_uniform"
        )

        self.W_x = self.add_weight(
            shape=(
                input_shape[-1],
                self.units
            ),
            initializer="glorot_uniform"
        )

        self.b = self.add_weight(
            shape=(
                self.units,
            ),
            initializer="zeros"
        )

    def call(
        self,
        x,
        h_prev,
        t
    ):

        should_update = tf.equal(
            tf.math.floormod(
                t,
                self.update_interval
            ),
            0
        )

        h_tilde = tf.nn.tanh(
            tf.matmul(
                h_prev,
                self.W_h
            )
            +
            tf.matmul(
                x,
                self.W_x
            )
            +
            self.b
        )

        return tf.where(
            should_update,
            h_tilde,
            h_prev
        )


# ============================================================
# 19. EXACT BASELINE DCWRNN
# ============================================================

@tf.keras.utils.register_keras_serializable()
class DCWRNN(
    tf.keras.layers.Layer
):

    def __init__(
        self,
        units,
        update_intervals,
        **kwargs
    ):

        super().__init__(
            **kwargs
        )

        self.units = units
        self.update_intervals = (
            update_intervals
        )

        self.cells = [
            DCWRNNCell(
                units,
                c
            )
            for c in update_intervals
        ]

    def build(
        self,
        input_shape
    ):

        for cell in self.cells:

            cell.build(
                input_shape[1:]
            )

        self.built = True

    def call(
        self,
        inputs
    ):

        batch_size = tf.shape(
            inputs
        )[0]

        time_steps = tf.shape(
            inputs
        )[1]

        h = [
            tf.zeros(
                (
                    batch_size,
                    self.units
                )
            )
            for _ in self.cells
        ]

        outputs_ta = tf.TensorArray(
            dtype=tf.float32,
            size=time_steps
        )

        def loop_body(
            t,
            h,
            outputs_ta
        ):

            x_t = inputs[:, t, :]

            new_h = []
            step_outputs = []

            for i, cell in enumerate(
                self.cells
            ):

                h_i = cell(
                    x_t,
                    h[i],
                    t
                )

                new_h.append(h_i)
                step_outputs.append(h_i)

            outputs_ta = (
                outputs_ta.write(
                    t,
                    tf.concat(
                        step_outputs,
                        axis=1
                    )
                )
            )

            return (
                t + 1,
                new_h,
                outputs_ta
            )

        t0 = tf.constant(0)

        _, _, outputs_final = (
            tf.while_loop(
                lambda t, *_:
                    t < time_steps,
                loop_body,
                (
                    t0,
                    h,
                    outputs_ta
                )
            )
        )

        outputs = (
            outputs_final.stack()
        )

        return tf.transpose(
            outputs,
            [1, 0, 2]
        )


# ============================================================
# 20. BUILD EXACT BASELINE MODEL
# ============================================================

def build_dcwrnn_model(
    input_shape,
    units=32,
    update_intervals=[1, 3, 5]
):

    inputs = tf.keras.Input(
        shape=input_shape
    )

    x = DCWRNN(
        units,
        update_intervals,
        name="dcwrnn_1"
    )(inputs)

    x_last = x[:, -1, :]

    output = (
        tf.keras.layers.Dense(1)
        (x_last)
    )

    model = tf.keras.Model(
        inputs,
        output
    )

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="mse",
        metrics=["mae"]
    )

    return model


# ============================================================
# 21. BUILD MODEL
# ============================================================

print("\nBUILDING MODEL...")

model = build_dcwrnn_model(
    input_shape=(
        SEQ_LEN,
        len(FEATURES)
    ),
    units=UNITS,
    update_intervals=UPDATE_INTERVALS
)

model.summary()


# ============================================================
# 22. CHECKPOINT
# ============================================================

checkpoint_cb = ModelCheckpoint(
    filepath=CHECKPOINT_PATH,
    monitor="val_loss",
    save_best_only=True,
    save_weights_only=True,
    verbose=1
)


# ============================================================
# 23. TRAIN
# ============================================================

print("\nTRAINING EXPERIMENT B")
print("=" * 65)

history = model.fit(
    X_train,
    y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(
        X_val,
        y_val
    ),
    callbacks=[
        checkpoint_cb
    ],
    verbose=1
)


# ============================================================
# 24. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame(
    history.history
)

history_df.insert(
    0,
    "epoch",
    np.arange(
        1,
        len(history_df) + 1
    )
)

history_df.to_csv(
    OUTPUT_HISTORY,
    index=False
)


# ============================================================
# 25. LOAD BEST WEIGHTS
# ============================================================

print("\nLoading best model weights...")

model.load_weights(
    CHECKPOINT_PATH
)

print(
    "Best model weights loaded."
)


# ============================================================
# 26. FINAL TEST PREDICTIONS
# ============================================================

print("\nGenerating FINAL 2024 TEST predictions...")

y_pred_scaled = (
    model.predict(
        X_test,
        verbose=1
    )
    .flatten()
)


# ============================================================
# 27. UNSCALE PREDICTIONS
# ============================================================

y_pred = (
    target_scaler
    .inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    )
    .flatten()
)

y_actual = (
    target_scaler
    .inverse_transform(
        y_test.reshape(-1, 1)
    )
    .flatten()
)


# ============================================================
# 28. REGRESSION METRICS
# ============================================================

mae = mean_absolute_error(
    y_actual,
    y_pred
)

mse = mean_squared_error(
    y_actual,
    y_pred
)

rmse = np.sqrt(
    mse
)

r2 = r2_score(
    y_actual,
    y_pred
)


print("\nFINAL 2024 TEST PERFORMANCE")
print("=" * 65)

print(
    f"MAE  : {mae:.6f}"
)

print(
    f"MSE  : {mse:.6f}"
)

print(
    f"RMSE : {rmse:.6f}"
)

print(
    f"R²   : {r2:.6f}"
)


# ============================================================
# 29. BACKTEST DATAFRAME
# ============================================================

results_df = pd.DataFrame({

    "Date": test_dates,

    "Actual_Close": y_actual,

    "Predicted_Close": y_pred

})

results_df = (
    results_df
    .sort_values("Date")
    .reset_index(drop=True)
)


# ============================================================
# 30. DIRECTIONAL ACCURACY
# ============================================================

results_df["Actual_Change"] = (
    results_df["Actual_Close"]
    .diff()
)

results_df["Predicted_Change"] = (
    results_df["Predicted_Close"]
    .diff()
)

results_df["Actual_Dir"] = np.sign(
    results_df["Actual_Change"]
)

results_df["Predicted_Dir"] = np.sign(
    results_df["Predicted_Change"]
)

results_df["Correct"] = (
    results_df["Actual_Dir"]
    ==
    results_df["Predicted_Dir"]
).astype(int)

directional_accuracy = (
    results_df["Correct"]
    .iloc[1:]
    .mean()
    * 100
)


# ============================================================
# 31. RETURNS
# ============================================================

results_df["Market_Return"] = (
    results_df["Actual_Close"]
    .pct_change()
)

results_df["Strategy_Return"] = (
    results_df["Market_Return"]
    *
    results_df["Predicted_Dir"].shift()
)

results_df["Cumulative_Market"] = (
    1
    +
    results_df["Market_Return"]
).cumprod()

results_df["Cumulative_Strategy"] = (
    1
    +
    results_df["Strategy_Return"]
).cumprod()


# ============================================================
# 32. SHARPE RATIO
# ============================================================

strategy_returns = (
    results_df["Strategy_Return"]
    .dropna()
)

if len(strategy_returns) > 1:

    mean_return = (
        strategy_returns.mean()
    )

    std_return = (
        strategy_returns.std()
    )

    if std_return != 0:

        sharpe_ratio = (
            mean_return
            /
            std_return
        ) * np.sqrt(252)

    else:

        sharpe_ratio = np.nan

else:

    sharpe_ratio = np.nan


# ============================================================
# 33. CUMULATIVE RETURNS
# ============================================================

market_return = (
    results_df[
        "Cumulative_Market"
    ].iloc[-1]
    - 1
) * 100

strategy_return = (
    results_df[
        "Cumulative_Strategy"
    ].iloc[-1]
    - 1
) * 100


# ============================================================
# 34. BACKTEST REPORT
# ============================================================

print("\nFINAL 2024 BACKTEST")
print("=" * 65)

print(
    f"Total Test Samples        : "
    f"{len(results_df)}"
)

print(
    f"Directional Accuracy      : "
    f"{directional_accuracy:.2f}%"
)

print(
    f"Cumulative Market Return  : "
    f"{market_return:.2f}%"
)

print(
    f"Cumulative Strategy Return: "
    f"{strategy_return:.2f}%"
)

print(
    f"Sharpe Ratio              : "
    f"{sharpe_ratio:.2f}"
)


# ============================================================
# 35. SAVE BACKTEST
# ============================================================

results_df.to_csv(
    OUTPUT_BACKTEST,
    index=False
)


# ============================================================
# 36. SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame({

    "Metric": [

        "MAE",
        "MSE",
        "RMSE",
        "R2",
        "Directional Accuracy",
        "Cumulative Market Return",
        "Cumulative Strategy Return",
        "Sharpe Ratio"

    ],

    "Value": [

        mae,
        mse,
        rmse,
        r2,
        directional_accuracy,
        market_return,
        strategy_return,
        sharpe_ratio

    ]

})

metrics_df.to_csv(
    OUTPUT_METRICS,
    index=False
)


# ============================================================
# 37. SAVE CONFIGURATION
# ============================================================

config_df = pd.DataFrame({

    "Parameter": [

        "Experiment",
        "Stock File",
        "News File",
        "Features",
        "Sequence Length",
        "DCWRNN Units",
        "Update Intervals",
        "Learning Rate",
        "Epochs",
        "Batch Size",
        "Model Training Period",
        "Validation Period",
        "Final Testing Period",
        "Validation Ratio",
        "News Sampling"

    ],

    "Value": [

        "Experiment B",
        STOCK_FILE,
        NEWS_FILE,
        ", ".join(FEATURES),
        SEQ_LEN,
        UNITS,
        str(UPDATE_INTERVALS),
        LEARNING_RATE,
        EPOCHS,
        BATCH_SIZE,
        "First 80% of 2023",
        "Last 20% of 2023",
        "2024",
        VALIDATION_RATIO,
        "20 headlines/day"

    ]

})

config_df.to_csv(
    OUTPUT_CONFIG,
    index=False
)


# ============================================================
# 38. FINAL
# ============================================================

print("\nOUTPUT FILES")
print("-" * 65)

print(
    f"Backtest : {OUTPUT_BACKTEST}"
)

print(
    f"Metrics  : {OUTPUT_METRICS}"
)

print(
    f"History  : {OUTPUT_HISTORY}"
)

print(
    f"Config   : {OUTPUT_CONFIG}"
)

print(
    f"Weights  : {CHECKPOINT_PATH}"
)

print("\n" + "=" * 65)
print("EXPERIMENT B COMPLETE")
print("=" * 65)