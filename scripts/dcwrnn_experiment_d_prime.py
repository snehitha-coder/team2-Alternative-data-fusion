"""
Phase 3 - Experiment D'
DCWRNN + Technical Features + News Sentiment + Market Microstructure

Research-clean matched-date version.

Protocol:
- Master experiment dates: results/experiment_b_dataset.csv
- Technical features: same 5 features as baseline/A'
- News feature: Daily_Sentiment from the master experiment dataset
- Microstructure features: 6 Phase-2 features
- Training period: 2023
- Validation: chronological 20% of 2023
- Final test target dates: 2024-01-08 through 2024-12-11
- Sequence length: 5
- DCWRNN: 32 units, update intervals [1, 3, 5]
- Optimizer: Adam(0.0005)
- Loss: MSE
- Metric: MAE
- Epochs: 100
- Batch size: 32
- Scaling: train-only
- Test data is never used for model selection
- Technical features are built from the complete NIFTY history before
  restricting to the master experiment dates.
- Sequences are created across the complete cleaned master-date set,
  then target dates are selected for train/test.

This script does NOT modify the original thesis baseline or original C/D scripts.

Run from project root:
    python scripts/dcwrnn_experiment_d_prime.py
"""

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from tensorflow.keras import Model, Input
from tensorflow.keras.layers import Dense, Layer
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

try:
    tf.config.experimental.enable_op_determinism()
except Exception:
    pass


# ============================================================
# 2. CONFIGURATION
# ============================================================

SEQ_LEN = 5

UNITS = 32
UPDATE_INTERVALS = [1, 3, 5]

LEARNING_RATE = 0.0005

EPOCHS = 100
BATCH_SIZE = 32

TRAIN_YEAR = 2023
TEST_YEAR = 2024

TRAIN_VALIDATION_RATIO = 0.80


# ============================================================
# 3. FILE PATHS
# ============================================================

MASTER_DATA_PATH = "results/experiment_b_dataset.csv"

STOCK_DATA_PATH = "data/nifty50.csv"

MICROSTRUCTURE_PATH = (
    "results/microstructure_features.csv"
)

RESULTS_DIR = "results"

BACKTEST_PATH = os.path.join(
    RESULTS_DIR,
    "phase3_experiment_d_prime_backtest.csv",
)

METRICS_PATH = os.path.join(
    RESULTS_DIR,
    "phase3_experiment_d_prime_metrics.csv",
)

HISTORY_PATH = os.path.join(
    RESULTS_DIR,
    "phase3_experiment_d_prime_training_history.csv",
)

CONFIG_PATH = os.path.join(
    RESULTS_DIR,
    "phase3_experiment_d_prime_config.csv",
)

WEIGHTS_PATH = os.path.join(
    RESULTS_DIR,
    "phase3_experiment_d_prime_best.weights.h5",
)


# ============================================================
# 4. FEATURES
# ============================================================

TECHNICAL_FEATURES = [
    "Filtered_Close",
    "EMA_9",
    "EMA_21",
    "ATR_14",
    "RSI_14",
]

NEWS_FEATURES = [
    "Daily_Sentiment",
]

MICROSTRUCTURE_FEATURES = [
    "intraday_range_pct",
    "overnight_gap_pct",
    "daily_return",
    "volume_shock",
    "parkinson_vol",
    "range_expansion",
]

FEATURES = (
    TECHNICAL_FEATURES
    + NEWS_FEATURES
    + MICROSTRUCTURE_FEATURES
)


# ============================================================
# 5. ADAPTIVE KALMAN FILTER
# ============================================================

def adaptive_kalman_filter(close_values):

    """
    Same adaptive Kalman filtering formulation
    used in the thesis baseline.
    """

    z = np.asarray(
        close_values,
        dtype=np.float64
    )

    scaler = MinMaxScaler()

    z_norm = scaler.fit_transform(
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

        P_pred = (
            P[k - 1]
            + Q[k - 1]
        )

        K[k] = (
            P_pred
            / (P_pred + R[k - 1])
        )

        x[k] = (
            x_pred
            + K[k]
            * (z_norm[k] - x_pred)
        )

        P[k] = (
            1 - K[k]
        ) * P_pred

        Q[k] = max(
            beta * Q[k - 1]
            + (1 - beta)
            * abs(
                P_pred - P[k - 1]
            ),
            eps,
        )

        R[k] = max(
            alpha * R[k - 1]
            + (1 - alpha)
            * (
                z_norm[k] - x[k]
            ) ** 2,
            eps,
        )

    filtered = scaler.inverse_transform(
        x.reshape(-1, 1)
    ).flatten()

    return filtered


# ============================================================
# 6. BUILD TECHNICAL FEATURES
# ============================================================

def build_technical_features():

    print("\nLoading NIFTY stock data...")

    data = pd.read_csv(
        STOCK_DATA_PATH
    )

    required_columns = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
    ]

    missing = [
        c for c in required_columns
        if c not in data.columns
    ]

    if missing:

        raise ValueError(
            f"Missing columns in "
            f"{STOCK_DATA_PATH}: {missing}"
        )

    data["Date"] = pd.to_datetime(
        data["Date"]
    )

    data = (
        data
        .sort_values("Date")
        .drop_duplicates("Date")
        .set_index("Date")
    )

    data["Open"] = data["Open"].astype(float)
    data["High"] = data["High"].astype(float)
    data["Low"] = data["Low"].astype(float)
    data["Close"] = data["Close"].astype(float)
    data["Volume"] = data["Volume"].astype(float)

    print(
        f"NIFTY rows: {len(data)}"
    )

    # --------------------------------------------------------
    # Adaptive Kalman Filter
    # --------------------------------------------------------

    filtered_close = adaptive_kalman_filter(
        data["Close"].values
    )

    df = pd.DataFrame(
        index=data.index
    )

    df["Filtered_Close"] = (
        filtered_close
    )

    df["Open"] = data["Open"].values
    df["High"] = data["High"].values
    df["Low"] = data["Low"].values
    df["Close"] = data["Close"].values
    df["Volume"] = data["Volume"].values

    # --------------------------------------------------------
    # EMA
    # --------------------------------------------------------

    df["EMA_9"] = (
        df["Filtered_Close"]
        .ewm(
            span=9,
            adjust=False
        )
        .mean()
    )

    df["EMA_21"] = (
        df["Filtered_Close"]
        .ewm(
            span=21,
            adjust=False
        )
        .mean()
    )

    # --------------------------------------------------------
    # RSI
    # --------------------------------------------------------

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
        .rolling(window=14)
        .mean()
    )

    avg_loss = (
        loss
        .rolling(window=14)
        .mean()
    )

    rs = (
        avg_gain
        / avg_loss
    )

    df["RSI_14"] = (
        100
        - (
            100
            / (1 + rs)
        )
    )

    # --------------------------------------------------------
    # ATR
    # --------------------------------------------------------

    df["HL"] = (
        df["High"]
        - df["Low"]
    )

    df["HC"] = (
        df["High"]
        - df["Filtered_Close"].shift()
    ).abs()

    df["LC"] = (
        df["Low"]
        - df["Filtered_Close"].shift()
    ).abs()

    df["TR"] = df[
        [
            "HL",
            "HC",
            "LC",
        ]
    ].max(axis=1)

    df["ATR_14"] = (
        df["TR"]
        .rolling(window=14)
        .mean()
    )

    return df


# ============================================================
# 7. LOAD MASTER EXPERIMENT DATA
# ============================================================

def load_master_dates():

    print(
        "\nLoading master experiment dataset..."
    )

    master = pd.read_csv(
        MASTER_DATA_PATH
    )

    if "Date" not in master.columns:

        raise ValueError(
            f"'Date' column missing in "
            f"{MASTER_DATA_PATH}"
        )

    master["Date"] = pd.to_datetime(
        master["Date"]
    )

    required = ["Date", "Daily_Sentiment"]
    missing = [c for c in required if c not in master.columns]
    if missing:
        raise ValueError(
            f"Missing columns in {MASTER_DATA_PATH}: {missing}"
        )

    master = (
        master[required]
        .drop_duplicates("Date")
        .sort_values("Date")
        .reset_index(drop=True)
    )

    print(
        f"Master experiment rows: "
        f"{len(master)}"
    )

    print(
        f"Master first date: "
        f"{master['Date'].min().date()}"
    )

    print(
        f"Master last date: "
        f"{master['Date'].max().date()}"
    )

    print(
        f"2023 dates: "
        f"{(
            master['Date'].dt.year
            == TRAIN_YEAR
        ).sum()}"
    )

    print(
        f"2024 dates: "
        f"{(
            master['Date'].dt.year
            == TEST_YEAR
        ).sum()}"
    )

    return master


# ============================================================
# 8. LOAD MICROSTRUCTURE FEATURES
# ============================================================

def load_microstructure():

    print(
        "\nLoading Phase 2 "
        "microstructure features..."
    )

    micro = pd.read_csv(
        MICROSTRUCTURE_PATH
    )

    if "Date" not in micro.columns:

        raise ValueError(
            f"'Date' column missing in "
            f"{MICROSTRUCTURE_PATH}"
        )

    missing = [
        c for c in MICROSTRUCTURE_FEATURES
        if c not in micro.columns
    ]

    if missing:

        raise ValueError(
            "Missing microstructure "
            f"features: {missing}"
        )

    micro["Date"] = pd.to_datetime(
        micro["Date"]
    )

    micro = (
        micro
        .sort_values("Date")
        .drop_duplicates("Date")
        .set_index("Date")
    )

    return micro[
        MICROSTRUCTURE_FEATURES
    ]


# ============================================================
# 9. DCWRNN CELL
# ============================================================

@tf.keras.utils.register_keras_serializable()
class DCWRNNCell(Layer):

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

    def build(self, input_shape):

        self.W_h = self.add_weight(
            shape=(
                self.units,
                self.units,
            ),
            initializer="glorot_uniform",
            name="W_h",
        )

        self.W_x = self.add_weight(
            shape=(
                input_shape[-1],
                self.units,
            ),
            initializer="glorot_uniform",
            name="W_x",
        )

        self.b = self.add_weight(
            shape=(
                self.units,
            ),
            initializer="zeros",
            name="b",
        )

        super().build(input_shape)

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
            0,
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

    def get_config(self):

        config = super().get_config()

        config.update({
            "units": self.units,
            "update_interval":
                self.update_interval,
        })

        return config


# ============================================================
# 10. DCWRNN LAYER
# ============================================================

@tf.keras.utils.register_keras_serializable()
class DCWRNN(Layer):

    def __init__(
        self,
        units,
        update_intervals,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.units = units

        self.update_intervals = list(
            update_intervals
        )

        self.cells = [
            DCWRNNCell(
                units,
                interval
            )
            for interval in self.update_intervals
        ]

    def build(self, input_shape):

        for cell in self.cells:

            cell.build(
                input_shape[1:]
            )

        self.built = True

    def call(self, inputs):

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

    def get_config(self):

        config = super().get_config()

        config.update({
            "units": self.units,
            "update_intervals":
                self.update_intervals,
        })

        return config


# ============================================================
# 11. BUILD MODEL
# ============================================================

def build_dcwrnn_model(
    input_shape
):

    inputs = Input(
        shape=input_shape
    )

    x = DCWRNN(
        UNITS,
        UPDATE_INTERVALS,
        name="dcwrnn_1"
    )(inputs)

    x_last = x[:, -1, :]

    output = Dense(1)(
        x_last
    )

    model = Model(
        inputs,
        output
    )

    model.compile(
        optimizer=Adam(
            learning_rate=LEARNING_RATE
        ),
        loss="mse",
        metrics=["mae"],
    )

    return model


# ============================================================
# 12. CREATE SEQUENCES
# ============================================================

def create_sequences(
    features,
    target,
    dates,
    sequence_length
):

    X = []
    y = []
    target_dates = []

    for i in range(
        len(features)
        - sequence_length
    ):

        target_index = (
            i + sequence_length
        )

        X.append(
            features[
                i:target_index
            ].astype(np.float32)
        )

        y.append(
            target[target_index]
        )

        target_dates.append(
            dates[target_index]
        )

    return (
        np.asarray(
            X,
            dtype=np.float32
        ),
        np.asarray(
            y,
            dtype=np.float32
        ),
        pd.DatetimeIndex(
            target_dates
        ),
    )


# ============================================================
# 13. MAIN
# ============================================================

def main():

    os.makedirs(
        RESULTS_DIR,
        exist_ok=True
    )

    print("\n" + "=" * 70)
    print(
        "PHASE 3 - EXPERIMENT D'"
    )
    print(
        "TECHNICAL + NEWS SENTIMENT + MICROSTRUCTURE (MATCHED TEST DATES)"
    )
    print("=" * 70)

    print(
        "\nThis is a separate matched-date Experiment D'."
    )

    # --------------------------------------------------------
    # Load master experiment dates
    # --------------------------------------------------------

    master = load_master_dates()

    # --------------------------------------------------------
    # Build technical features from the complete
    # NIFTY stock history.
    # --------------------------------------------------------

    technical = (
        build_technical_features()
    )

    # --------------------------------------------------------
    # News sentiment is already part of the master experiment dataset.
    # --------------------------------------------------------

    print("\nNews feature: Daily_Sentiment from master experiment dataset")

    # --------------------------------------------------------
    # Load Phase 2 microstructure features
    # --------------------------------------------------------

    micro = load_microstructure()

    # --------------------------------------------------------
    # Combine technical + microstructure
    # --------------------------------------------------------

    full_features = (
        technical[
            TECHNICAL_FEATURES
        ]
        .join(
            micro[
                MICROSTRUCTURE_FEATURES
            ],
            how="left"
        )
    )

    # --------------------------------------------------------
    # Restrict to exactly the master experiment dates and keep
    # the already-prepared Daily_Sentiment feature.
    # --------------------------------------------------------

    df = master.merge(
        full_features.reset_index(),
        on="Date",
        how="left"
    )

    df = (
        df
        .sort_values("Date")
        .reset_index(drop=True)
    )

    # --------------------------------------------------------
    # Check missing values BEFORE dropping.
    # --------------------------------------------------------

    print(
        "\nMissing values before cleaning:"
    )

    for feature in FEATURES:

        count = int(
            df[feature]
            .isna()
            .sum()
        )

        print(
            f"  {feature}: {count}"
        )

    # --------------------------------------------------------
    # Drop rows where required features are unavailable.
    # --------------------------------------------------------

    df = df.dropna(
        subset=FEATURES
    ).reset_index(
        drop=True
    )

    print(
        f"\nRows after cleaning: "
        f"{len(df)}"
    )

    # --------------------------------------------------------
    # Display final experiment data
    # --------------------------------------------------------

    print("\nFINAL EXPERIMENT DATA")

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
        f"{(
            df['Date'].dt.year
            == TRAIN_YEAR
        ).sum()}"
    )

    print(
        f"2024 rows: "
        f"{(
            df['Date'].dt.year
            == TEST_YEAR
        ).sum()}"
    )

    # --------------------------------------------------------
    # Training and testing periods
    # --------------------------------------------------------

    train_df = df[
        df["Date"].dt.year
        == TRAIN_YEAR
    ].copy()

    test_df = df[
        df["Date"].dt.year
        == TEST_YEAR
    ].copy()

    if len(train_df) == 0:
        raise ValueError(
            "No 2023 training data found."
        )

    if len(test_df) == 0:
        raise ValueError(
            "No 2024 test data found."
        )

    print(
        "\nTRAIN / TEST PERIOD"
    )

    print(
        f"Training period: "
        f"{train_df['Date'].min().date()}"
        f" -> "
        f"{train_df['Date'].max().date()}"
    )

    print(
        f"Training rows: "
        f"{len(train_df)}"
    )

    print(
        f"Testing period: "
        f"{test_df['Date'].min().date()}"
        f" -> "
        f"{test_df['Date'].max().date()}"
    )

    print(
        f"Testing rows: "
        f"{len(test_df)}"
    )

    # --------------------------------------------------------
    # Internal 2023 validation split
    # --------------------------------------------------------

    split_index = int(
        len(train_df)
        * TRAIN_VALIDATION_RATIO
    )

    model_train_df = (
        train_df.iloc[
            :split_index
        ].copy()
    )

    validation_df = (
        train_df.iloc[
            split_index:
        ].copy()
    )

    print(
        "\nMODEL TRAIN / VALIDATION SPLIT"
    )

    print(
        f"Model training: "
        f"{model_train_df['Date'].min().date()}"
        f" -> "
        f"{model_train_df['Date'].max().date()}"
    )

    print(
        f"Model training rows: "
        f"{len(model_train_df)}"
    )

    print(
        f"Validation: "
        f"{validation_df['Date'].min().date()}"
        f" -> "
        f"{validation_df['Date'].max().date()}"
    )

    print(
        f"Validation rows: "
        f"{len(validation_df)}"
    )

    print(
        f"Final test: "
        f"{test_df['Date'].min().date()}"
        f" -> "
        f"{test_df['Date'].max().date()}"
    )

    print(
        f"Final test rows: "
        f"{len(test_df)}"
    )

    # --------------------------------------------------------
    # Train-only scaling
    # --------------------------------------------------------

    print(
        "\nSCALING"
    )

    print(
        "Fitting feature scaler "
        "using MODEL TRAINING DATA ONLY..."
    )

    feature_scaler = (
        MinMaxScaler()
    )

    feature_scaler.fit(
        model_train_df[FEATURES]
    )

    # Target scaler is also fitted only on
    # model-training data.

    target_scaler = (
        MinMaxScaler()
    )

    target_scaler.fit(
        model_train_df[
            ["Filtered_Close"]
        ]
    )

    # --------------------------------------------------------
    # Scale all rows using train-only fitted scalers
    # --------------------------------------------------------

    scaled_df = df.copy()

    scaled_df[FEATURES] = (
        feature_scaler.transform(
            df[FEATURES]
        )
    )

    scaled_df[
        "Filtered_Close"
    ] = target_scaler.transform(
        df[
            ["Filtered_Close"]
        ]
    ).reshape(-1)

    # --------------------------------------------------------
    # Create chronological sequences over the cleaned
    # experiment date set.
    # --------------------------------------------------------

    (
        X_all,
        y_all,
        target_dates,
    ) = create_sequences(
        scaled_df[FEATURES].values,
        scaled_df[
            "Filtered_Close"
        ].values,
        scaled_df["Date"].values,
        SEQ_LEN,
    )

    # --------------------------------------------------------
    # Identify sequence target years.
    # --------------------------------------------------------

    train_mask = (
        target_dates.year
        == TRAIN_YEAR
    )

    test_mask = (
        (target_dates.year == TEST_YEAR)
        & (target_dates >= pd.Timestamp("2024-01-08"))
        & (target_dates <= pd.Timestamp("2024-12-11"))
    )

    X_trainval = X_all[
        train_mask
    ]

    y_trainval = y_all[
        train_mask
    ]

    trainval_dates = (
        target_dates[
            train_mask
        ]
    )

    X_test = X_all[
        test_mask
    ]

    y_test = y_all[
        test_mask
    ]

    test_dates = (
        target_dates[
            test_mask
        ]
    )

    # --------------------------------------------------------
    # Internal chronological validation split
    # --------------------------------------------------------

    sequence_split = int(
        len(X_trainval)
        * TRAIN_VALIDATION_RATIO
    )

    X_train = X_trainval[
        :sequence_split
    ]

    y_train = y_trainval[
        :sequence_split
    ]

    X_val = X_trainval[
        sequence_split:
    ]

    y_val = y_trainval[
        sequence_split:
    ]

    # --------------------------------------------------------
    # Sequence report
    # --------------------------------------------------------

    print(
        "\nSEQUENCES"
    )

    print(
        f"X_train: {X_train.shape}"
    )

    print(
        f"y_train: {y_train.shape}"
    )

    print(
        f"X_val:   {X_val.shape}"
    )

    print(
        f"y_val:   {y_val.shape}"
    )

    print(
        f"X_test:  {X_test.shape}"
    )

    print(
        f"y_test:  {y_test.shape}"
    )

    print(
        f"\nFinal test sequence period: "
        f"{test_dates[0].date()}"
        f" -> "
        f"{test_dates[-1].date()}"
    )

    # --------------------------------------------------------
    # Model
    # --------------------------------------------------------

    print(
        "\nMODEL"
    )

    tf.keras.backend.clear_session()

    tf.random.set_seed(
        SEED
    )

    np.random.seed(
        SEED
    )

    model = build_dcwrnn_model(
        input_shape=(
            SEQ_LEN,
            len(FEATURES)
        )
    )

    model.summary()

    # --------------------------------------------------------
    # Checkpoint
    # --------------------------------------------------------

    checkpoint = (
        ModelCheckpoint(
            WEIGHTS_PATH,
            monitor="val_loss",
            save_best_only=True,
            save_weights_only=True,
            mode="min",
            verbose=1,
        )
    )

    # --------------------------------------------------------
    # Training
    # --------------------------------------------------------

    print(
        "\nTRAINING"
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(
            X_val,
            y_val
        ),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        shuffle=False,
        callbacks=[
            checkpoint
        ],
        verbose=1,
    )

    # --------------------------------------------------------
    # Load best validation model
    # --------------------------------------------------------

    print(
        "\nLoading best model based "
        "on 2023 validation loss..."
    )

    model.load_weights(
        WEIGHTS_PATH
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print(
        "\nGenerating 2024 predictions..."
    )

    y_pred_scaled = (
        model.predict(
            X_test,
            verbose=0
        )
        .reshape(-1)
    )

    # --------------------------------------------------------
    # Convert predictions back to original price
    # --------------------------------------------------------

    y_test_unscaled = (
        target_scaler
        .inverse_transform(
            y_test.reshape(-1, 1)
        )
        .reshape(-1)
    )

    y_pred_unscaled = (
        target_scaler
        .inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        )
        .reshape(-1)
    )

    # --------------------------------------------------------
    # Regression metrics
    # --------------------------------------------------------

    mae = mean_absolute_error(
        y_test_unscaled,
        y_pred_unscaled
    )

    mse = mean_squared_error(
        y_test_unscaled,
        y_pred_unscaled
    )

    rmse = np.sqrt(
        mse
    )

    r2 = r2_score(
        y_test_unscaled,
        y_pred_unscaled
    )

    # --------------------------------------------------------
    # Backtest
    # --------------------------------------------------------

    backtest_df = pd.DataFrame({
        "Date": test_dates,

        "Actual_Close":
            y_test_unscaled,

        "Predicted_Close":
            y_pred_unscaled,
    })

    backtest_df["Actual_Change"] = (
        backtest_df[
            "Actual_Close"
        ].diff()
    )

    backtest_df["Predicted_Change"] = (
        backtest_df[
            "Predicted_Close"
        ].diff()
    )

    backtest_df["Actual_Dir"] = np.sign(
        backtest_df[
            "Actual_Change"
        ]
    )

    backtest_df["Predicted_Dir"] = np.sign(
        backtest_df[
            "Predicted_Change"
        ]
    )

    backtest_df["Correct"] = (
        backtest_df[
            "Actual_Dir"
        ]
        ==
        backtest_df[
            "Predicted_Dir"
        ]
    ).astype(int)

    # First row has no previous observation,
    # so exclude it from directional accuracy.

    directional_accuracy = (
        backtest_df[
            "Correct"
        ].iloc[1:].mean()
        * 100
    )

    # --------------------------------------------------------
    # Returns
    # --------------------------------------------------------

    backtest_df[
        "Market_Return"
    ] = (
        backtest_df[
            "Actual_Close"
        ].pct_change()
    )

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

    backtest_df[
        "Cumulative_Market"
    ] = (
        1
        + backtest_df[
            "Market_Return"
        ].fillna(0)
    ).cumprod()

    backtest_df[
        "Cumulative_Strategy"
    ] = (
        1
        + backtest_df[
            "Strategy_Return"
        ].fillna(0)
    ).cumprod()

    # --------------------------------------------------------
    # Sharpe ratio
    # --------------------------------------------------------

    strategy_returns = (
        backtest_df[
            "Strategy_Return"
        ]
        .dropna()
    )

    if (
        len(strategy_returns) > 1
        and strategy_returns.std() != 0
    ):

        sharpe_ratio = (
            strategy_returns.mean()
            / strategy_returns.std()
            * np.sqrt(252)
        )

    else:

        sharpe_ratio = np.nan

    market_return = (
        backtest_df[
            "Cumulative_Market"
        ].iloc[-1]
        - 1
    ) * 100

    strategy_return = (
        backtest_df[
            "Cumulative_Strategy"
        ].iloc[-1]
        - 1
    ) * 100

    # --------------------------------------------------------
    # Save backtest
    # --------------------------------------------------------

    backtest_df.to_csv(
        BACKTEST_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Save metrics
    # --------------------------------------------------------

    metrics_df = pd.DataFrame([{

        "Experiment":
            "D_prime",

        "Feature_Set":
            "Baseline + News Sentiment + Microstructure",

        "Num_Features":
            len(FEATURES),

        "Technical_Features":
            ", ".join(
                TECHNICAL_FEATURES
            ),

        "Microstructure_Features":
            ", ".join(
                MICROSTRUCTURE_FEATURES
            ),

        "Test_Samples":
            len(y_test),

        "Test_Start":
            test_dates[0].date(),

        "Test_End":
            test_dates[-1].date(),

        "MAE":
            mae,

        "MSE":
            mse,

        "RMSE":
            rmse,

        "R2":
            r2,

        "Directional_Accuracy_pct":
            directional_accuracy,

        "Market_Return_pct":
            market_return,

        "Strategy_Return_pct":
            strategy_return,

        "Sharpe_Ratio":
            sharpe_ratio,

    }])

    metrics_df.to_csv(
        METRICS_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Save training history
    # --------------------------------------------------------

    history_df = pd.DataFrame(
        history.history
    )

    history_df.insert(
        0,
        "Epoch",
        np.arange(
            1,
            len(history_df) + 1
        )
    )

    history_df.to_csv(
        HISTORY_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Save configuration
    # --------------------------------------------------------

    config_df = pd.DataFrame({

        "Parameter": [

            "Seed",

            "Sequence_Length",

            "Units",

            "Update_Intervals",

            "Learning_Rate",

            "Epochs",

            "Batch_Size",

            "Train_Year",

            "Validation_Split",

            "Test_Year",

            "Test_Date_Range",

            "Scaling",

            "Master_Dataset",

            "Microstructure_Dataset",

            "Technical_Features",

            "News_Features",

            "Microstructure_Features",

        ],

        "Value": [

            SEED,

            SEQ_LEN,

            UNITS,

            str(
                UPDATE_INTERVALS
            ),

            LEARNING_RATE,

            EPOCHS,

            BATCH_SIZE,

            TRAIN_YEAR,

            "20% chronological",

            TEST_YEAR,

            "2024-01-08 to 2024-12-11",

            "Train-only MinMaxScaler",

            MASTER_DATA_PATH,

            MICROSTRUCTURE_PATH,

            ", ".join(
                TECHNICAL_FEATURES
            ),

            ", ".join(NEWS_FEATURES),

            ", ".join(
                MICROSTRUCTURE_FEATURES
            ),

        ],
    })

    config_df.to_csv(
        CONFIG_PATH,
        index=False
    )

    # --------------------------------------------------------
    # Final report
    # --------------------------------------------------------

    print(
        "\n" + "=" * 70
    )

    print(
        "EXPERIMENT D' RESULTS"
    )

    print(
        "=" * 70
    )

    print(
        f"Test Samples          : "
        f"{len(y_test)}"
    )

    print(
        f"MAE                   : "
        f"{mae:.6f}"
    )

    print(
        f"MSE                   : "
        f"{mse:.6f}"
    )

    print(
        f"RMSE                  : "
        f"{rmse:.6f}"
    )

    print(
        f"R²                    : "
        f"{r2:.6f}"
    )

    print(
        f"Directional Accuracy  : "
        f"{directional_accuracy:.2f}%"
    )

    print(
        f"Cumulative Market     : "
        f"{market_return:.2f}%"
    )

    print(
        f"Cumulative Strategy   : "
        f"{strategy_return:.2f}%"
    )

    print(
        f"Sharpe Ratio          : "
        f"{sharpe_ratio:.4f}"
    )

    print(
        "\nSaved:"
    )

    print(
        f"  {BACKTEST_PATH}"
    )

    print(
        f"  {METRICS_PATH}"
    )

    print(
        f"  {HISTORY_PATH}"
    )

    print(
        f"  {CONFIG_PATH}"
    )

    print(
        f"  {WEIGHTS_PATH}"
    )

    print(
        "\nExperiment C completed successfully."
    )


# ============================================================
# 14. RUN
# ============================================================

if __name__ == "__main__":
    main()