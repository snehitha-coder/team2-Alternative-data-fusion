# ============================================================
# PHASE 3 - EXPERIMENT A'
# MATCHED TECHNICAL BASELINE
#
# A' = Technical features only
# B  = Technical features + Daily_Sentiment
#
# Dataset:
#   results/experiment_b_dataset.csv
#
# Protocol:
#   2023 -> training + validation
#   2024 -> final test
#
# IMPORTANT:
#   Daily_Sentiment is NOT used in A'.
# ============================================================

import os
import random
import warnings

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from tensorflow.keras.optimizers import Adam


# ============================================================
# 1. REPRODUCIBILITY
# ============================================================

SEED = 45

os.environ["PYTHONHASHSEED"] = str(SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

warnings.filterwarnings("ignore")


# ============================================================
# 2. PATHS
# ============================================================

DATA_PATH = "results/experiment_b_dataset.csv"

RESULTS_DIR = "results"

os.makedirs(RESULTS_DIR, exist_ok=True)


# ============================================================
# 3. SETTINGS
# ============================================================

SEQ_LEN = 5

UNITS = 32

UPDATE_INTERVALS = [1, 3, 5]

LEARNING_RATE = 0.0005

EPOCHS = 100

BATCH_SIZE = 32


# ============================================================
# 4. FEATURES
# ============================================================

FEATURES = [
    "Filtered_Close",
    "EMA_9",
    "EMA_21",
    "ATR_14",
    "RSI_14"
]

TARGET = "Filtered_Close"


# ============================================================
# 5. OUTPUT FILES
# ============================================================

BACKTEST_OUTPUT = (
    "results/phase3_experiment_a_prime_backtest.csv"
)

METRICS_OUTPUT = (
    "results/phase3_experiment_a_prime_metrics.csv"
)

HISTORY_OUTPUT = (
    "results/phase3_experiment_a_prime_training_history.csv"
)

CONFIG_OUTPUT = (
    "results/phase3_experiment_a_prime_config.csv"
)

BEST_WEIGHTS = (
    "results/phase3_experiment_a_prime_best.weights.h5"
)


# ============================================================
# 6. LOAD DATA
# ============================================================

print("\n")
print("=" * 60)
print("PHASE 3 - EXPERIMENT A'")
print("MATCHED TECHNICAL BASELINE")
print("=" * 60)

df = pd.read_csv(
    DATA_PATH,
    parse_dates=["Date"]
)

df = df.sort_values(
    "Date"
).reset_index(drop=True)


# ============================================================
# 7. DATA INFORMATION
# ============================================================

print("\nEXPERIMENT DATA")

print(
    f"Rows: {len(df)}"
)

print(
    f"First date: "
    f"{df['Date'].min().date()}"
)

print(
    f"Last date: "
    f"{df['Date'].max().date()}"
)

print(
    f"2023 rows: "
    f"{(df['Date'].dt.year == 2023).sum()}"
)

print(
    f"2024 rows: "
    f"{(df['Date'].dt.year == 2024).sum()}"
)


# ============================================================
# 8. CHECK REQUIRED RAW COLUMNS
# ============================================================

required_raw_columns = [
    "Date",
    "Close",
    "High",
    "Low"
]

missing = [
    col
    for col in required_raw_columns
    if col not in df.columns
]

if missing:

    raise ValueError(
        f"Missing required columns: {missing}"
    )


# ============================================================
# 9. CREATE TECHNICAL FEATURES
# ============================================================

print("\nCREATING TECHNICAL FEATURES")


# ------------------------------------------------------------
# Filtered_Close
# ------------------------------------------------------------
#
# NOTE:
# This uses Close directly.
# ------------------------------------------------------------

df["Filtered_Close"] = df["Close"]


# ------------------------------------------------------------
# EMA 9
# ------------------------------------------------------------

df["EMA_9"] = (
    df["Filtered_Close"]
    .ewm(
        span=9,
        adjust=False
    )
    .mean()
)


# ------------------------------------------------------------
# EMA 21
# ------------------------------------------------------------

df["EMA_21"] = (
    df["Filtered_Close"]
    .ewm(
        span=21,
        adjust=False
    )
    .mean()
)


# ------------------------------------------------------------
# RSI 14
# ------------------------------------------------------------

delta = (
    df["Filtered_Close"]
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
    .rolling(
        window=14
    )
    .mean()
)

avg_loss = (
    loss
    .rolling(
        window=14
    )
    .mean()
)

rs = (
    avg_gain
    /
    avg_loss
)

df["RSI_14"] = (
    100
    -
    (
        100
        /
        (1 + rs)
    )
)


# ------------------------------------------------------------
# ATR 14
# ------------------------------------------------------------

df["HL"] = (
    df["High"]
    -
    df["Low"]
)

df["HC"] = (
    df["High"]
    -
    df["Filtered_Close"].shift(1)
).abs()

df["LC"] = (
    df["Low"]
    -
    df["Filtered_Close"].shift(1)
).abs()

df["TR"] = df[
    [
        "HL",
        "HC",
        "LC"
    ]
].max(axis=1)

df["ATR_14"] = (
    df["TR"]
    .rolling(
        window=14
    )
    .mean()
)


# ============================================================
# 10. REMOVE NaN ROWS
# ============================================================

df = df.dropna().reset_index(
    drop=True
)

print(
    f"Rows after cleaning: {len(df)}"
)


# ============================================================
# 11. SPLIT 2023 / 2024
# ============================================================

train_df = df[
    df["Date"].dt.year == 2023
].copy()

test_df = df[
    df["Date"].dt.year == 2024
].copy()


# ============================================================
# 12. PRINT PERIODS
# ============================================================

print("\nTRAIN / TEST PERIOD")

print(
    f"Training period: "
    f"{train_df['Date'].min().date()} -> "
    f"{train_df['Date'].max().date()}"
)

print(
    f"Training rows: "
    f"{len(train_df)}"
)

print(
    f"Testing period: "
    f"{test_df['Date'].min().date()} -> "
    f"{test_df['Date'].max().date()}"
)

print(
    f"Testing rows: "
    f"{len(test_df)}"
)


# ============================================================
# 13. INTERNAL TRAIN / VALIDATION SPLIT
# ============================================================

model_train_end = int(
    len(train_df) * 0.80
)

model_train_df = train_df.iloc[
    :model_train_end
].copy()

validation_df = train_df.iloc[
    model_train_end:
].copy()


print("\nMODEL TRAIN / VALIDATION SPLIT")

print(
    f"Model training: "
    f"{model_train_df['Date'].min().date()} -> "
    f"{model_train_df['Date'].max().date()}"
)

print(
    f"Model training rows: "
    f"{len(model_train_df)}"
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
# 14. FEATURE SCALING
# ============================================================

print(
    "\nScaling features using "
    "MODEL TRAINING DATA only..."
)

feature_scaler = MinMaxScaler()

feature_scaler.fit(
    model_train_df[FEATURES]
)


model_train_scaled = (
    model_train_df.copy()
)

validation_scaled = (
    validation_df.copy()
)

test_scaled = (
    test_df.copy()
)


model_train_scaled[FEATURES] = (
    feature_scaler.transform(
        model_train_df[FEATURES]
    )
)

validation_scaled[FEATURES] = (
    feature_scaler.transform(
        validation_df[FEATURES]
    )
)

test_scaled[FEATURES] = (
    feature_scaler.transform(
        test_df[FEATURES]
    )
)


# ============================================================
# 15. TARGET SCALING
# ============================================================

target_scaler = MinMaxScaler()

target_scaler.fit(
    model_train_df[
        [TARGET]
    ]
)


model_train_scaled[TARGET] = (
    target_scaler.transform(
        model_train_df[
            [TARGET]
        ]
    )
)

validation_scaled[TARGET] = (
    target_scaler.transform(
        validation_df[
            [TARGET]
        ]
    )
)

test_scaled[TARGET] = (
    target_scaler.transform(
        test_df[
            [TARGET]
        ]
    )
)


# ============================================================
# 16. CREATE SEQUENCES
# ============================================================

def create_sequences(dataframe):

    X = []
    y = []
    dates = []

    feature_values = (
        dataframe[
            FEATURES
        ]
        .values
        .astype(np.float32)
    )

    target_values = (
        dataframe[
            TARGET
        ]
        .values
        .astype(np.float32)
    )

    date_values = (
        dataframe[
            "Date"
        ]
        .values
    )

    for i in range(
        len(dataframe) - SEQ_LEN
    ):

        X.append(
            feature_values[
                i:i + SEQ_LEN
            ]
        )

        y.append(
            target_values[
                i + SEQ_LEN
            ]
        )

        dates.append(
            date_values[
                i + SEQ_LEN
            ]
        )

    return (
        np.array(X),
        np.array(y),
        np.array(dates)
    )


X_train, y_train, train_dates = (
    create_sequences(
        model_train_scaled
    )
)

X_val, y_val, val_dates = (
    create_sequences(
        validation_scaled
    )
)

X_test, y_test, test_dates = (
    create_sequences(
        test_scaled
    )
)


# ============================================================
# 17. SEQUENCE INFORMATION
# ============================================================

print("\nSEQUENCES")

print(
    f"X_train: {X_train.shape}"
)

print(
    f"y_train: {y_train.shape}"
)

print(
    f"X_val: {X_val.shape}"
)

print(
    f"y_val: {y_val.shape}"
)

print(
    f"X_test: {X_test.shape}"
)

print(
    f"y_test: {y_test.shape}"
)


# ============================================================
# 18. DCWRNN CELL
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

        super().__init__(**kwargs)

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
            initializer="glorot_uniform",
            name="W_h"
        )

        self.W_x = self.add_weight(
            shape=(
                input_shape[-1],
                self.units
            ),
            initializer="glorot_uniform",
            name="W_x"
        )

        self.b = self.add_weight(
            shape=(
                self.units,
            ),
            initializer="zeros",
            name="b"
        )

        super().build(
            input_shape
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
# 19. DCWRNN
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

        super().__init__(**kwargs)

        self.units = units

        self.update_intervals = (
            update_intervals
        )

        self.cells = [
            DCWRNNCell(
                units,
                interval
            )
            for interval
            in update_intervals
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

        outputs_ta = (
            tf.TensorArray(
                dtype=tf.float32,
                size=time_steps
            )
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

                new_h.append(
                    h_i
                )

                step_outputs.append(
                    h_i
                )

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
# 20. BUILD MODEL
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
        tf.keras.layers.Dense(1)(
            x_last
        )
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
# 21. CREATE MODEL
# ============================================================

print("\nMODEL")

model = build_dcwrnn_model(
    input_shape=(
        X_train.shape[1],
        X_train.shape[2]
    ),
    units=UNITS,
    update_intervals=UPDATE_INTERVALS
)

model.summary()


# ============================================================
# 22. CHECKPOINT
# ============================================================

checkpoint = (
    tf.keras.callbacks.ModelCheckpoint(
        BEST_WEIGHTS,
        monitor="val_loss",
        save_best_only=True,
        save_weights_only=True,
        mode="min",
        verbose=1
    )
)


# ============================================================
# 23. TRAIN
# ============================================================

print("\nTRAINING")

history = model.fit(
    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=EPOCHS,

    batch_size=BATCH_SIZE,

    callbacks=[
        checkpoint
    ],

    shuffle=False,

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
    HISTORY_OUTPUT,
    index=False
)


# ============================================================
# 25. LOAD BEST MODEL
# ============================================================

print(
    "\nLoading best model based on "
    "2023 validation loss..."
)

model.load_weights(
    BEST_WEIGHTS
)


# ============================================================
# 26. FINAL 2024 PREDICTION
# ============================================================

y_pred_scaled = (
    model.predict(
        X_test,
        verbose=0
    )
    .flatten()
)


# ============================================================
# 27. INVERSE SCALING
# ============================================================

y_test_unscaled = (
    target_scaler
    .inverse_transform(
        y_test.reshape(-1, 1)
    )
    .flatten()
)

y_pred_unscaled = (
    target_scaler
    .inverse_transform(
        y_pred_scaled.reshape(-1, 1)
    )
    .flatten()
)


# ============================================================
# 28. REGRESSION METRICS
# ============================================================

mae = mean_absolute_error(
    y_test_unscaled,
    y_pred_unscaled
)

mse = mean_squared_error(
    y_test_unscaled,
    y_pred_unscaled
)

rmse = np.sqrt(mse)

r2 = r2_score(
    y_test_unscaled,
    y_pred_unscaled
)


# ============================================================
# 29. BACKTEST DATAFRAME
# ============================================================

backtest_df = pd.DataFrame({

    "Date":
        pd.to_datetime(
            test_dates
        ),

    "Actual_Close":
        y_test_unscaled,

    "Predicted_Close":
        y_pred_unscaled
})


backtest_df = (
    backtest_df
    .sort_values("Date")
    .reset_index(drop=True)
)


# ============================================================
# 30. DIRECTION
# ============================================================

backtest_df[
    "Actual_Change"
] = (
    backtest_df[
        "Actual_Close"
    ].diff()
)


backtest_df[
    "Predicted_Change"
] = (
    backtest_df[
        "Predicted_Close"
    ].diff()
)


backtest_df[
    "Actual_Dir"
] = np.sign(
    backtest_df[
        "Actual_Change"
    ]
)


backtest_df[
    "Predicted_Dir"
] = np.sign(
    backtest_df[
        "Predicted_Change"
    ]
)


backtest_df[
    "Correct"
] = (
    backtest_df[
        "Actual_Dir"
    ]
    ==
    backtest_df[
        "Predicted_Dir"
    ]
).astype(int)


directional_accuracy = (
    backtest_df[
        "Correct"
    ].mean()
)


# ============================================================
# 31. MARKET RETURN
# ============================================================

backtest_df[
    "Market_Return"
] = (
    backtest_df[
        "Actual_Close"
    ].pct_change()
)


# ============================================================
# 32. STRATEGY RETURN
# ============================================================

backtest_df[
    "Strategy_Return"
] = (
    backtest_df[
        "Market_Return"
    ]
    *
    backtest_df[
        "Predicted_Dir"
    ].shift()
)


# ============================================================
# 33. CUMULATIVE RETURNS
# ============================================================

backtest_df[
    "Cumulative_Market"
] = (
    1
    +
    backtest_df[
        "Market_Return"
    ]
).cumprod()


backtest_df[
    "Cumulative_Strategy"
] = (
    1
    +
    backtest_df[
        "Strategy_Return"
    ]
).cumprod()


# ============================================================
# 34. SHARPE RATIO
# ============================================================

strategy_returns = (
    backtest_df[
        "Strategy_Return"
    ]
    .dropna()
)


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
        *
        np.sqrt(252)
    )

else:

    sharpe_ratio = np.nan


# ============================================================
# 35. FINAL RETURNS
# ============================================================

market_return = (
    backtest_df[
        "Cumulative_Market"
    ].iloc[-1]
    - 1
)

strategy_return = (
    backtest_df[
        "Cumulative_Strategy"
    ].iloc[-1]
    - 1
)


# ============================================================
# 36. SAVE BACKTEST
# ============================================================

backtest_df.to_csv(
    BACKTEST_OUTPUT,
    index=False
)


# ============================================================
# 37. SAVE METRICS
# ============================================================

metrics_df = pd.DataFrame({

    "Experiment": [
        "A_prime"
    ],

    "Test_Samples": [
        len(y_test_unscaled)
    ],

    "MAE": [
        mae
    ],

    "MSE": [
        mse
    ],

    "RMSE": [
        rmse
    ],

    "R2": [
        r2
    ],

    "Directional_Accuracy": [
        directional_accuracy
    ],

    "Market_Return": [
        market_return
    ],

    "Strategy_Return": [
        strategy_return
    ],

    "Sharpe_Ratio": [
        sharpe_ratio
    ]
})


metrics_df.to_csv(
    METRICS_OUTPUT,
    index=False
)


# ============================================================
# 38. SAVE CONFIG
# ============================================================

config_df = pd.DataFrame({

    "Parameter": [

        "Experiment",

        "Features",

        "Target",

        "Sequence_Length",

        "Units",

        "Update_Intervals",

        "Learning_Rate",

        "Epochs",

        "Batch_Size",

        "Training_Year",

        "Validation_Year",

        "Test_Year",

        "Seed"

    ],

    "Value": [

        "A_prime",

        ", ".join(FEATURES),

        TARGET,

        SEQ_LEN,

        UNITS,

        str(UPDATE_INTERVALS),

        LEARNING_RATE,

        EPOCHS,

        BATCH_SIZE,

        "2023",

        "2023",

        "2024",

        SEED

    ]

})


config_df.to_csv(
    CONFIG_OUTPUT,
    index=False
)


# ============================================================
# 39. FINAL RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("EXPERIMENT A' — FINAL RESULTS")
print("=" * 60)

print(
    f"\nTest samples         : "
    f"{len(y_test_unscaled)}"
)

print(
    f"MAE                  : "
    f"{mae:.6f}"
)

print(
    f"MSE                  : "
    f"{mse:.6f}"
)

print(
    f"RMSE                 : "
    f"{rmse:.6f}"
)

print(
    f"R²                   : "
    f"{r2:.6f}"
)

print(
    f"Directional Accuracy : "
    f"{directional_accuracy * 100:.2f}%"
)

print(
    f"Market Return        : "
    f"{market_return * 100:.2f}%"
)

print(
    f"Strategy Return      : "
    f"{strategy_return * 100:.2f}%"
)

print(
    f"Sharpe Ratio         : "
    f"{sharpe_ratio:.4f}"
)


# ============================================================
# 40. OUTPUT FILES
# ============================================================

print("\nOUTPUT FILES")

print(
    f"Backtest: {BACKTEST_OUTPUT}"
)

print(
    f"Metrics: {METRICS_OUTPUT}"
)

print(
    f"Training history: {HISTORY_OUTPUT}"
)

print(
    f"Config: {CONFIG_OUTPUT}"
)

print(
    f"Best weights: {BEST_WEIGHTS}"
)

print("\nA' COMPLETED SUCCESSFULLY.")

print("=" * 60)