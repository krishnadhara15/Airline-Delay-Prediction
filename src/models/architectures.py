"""CNN (1-D), RNN, and LSTM tabular classifiers."""

from tensorflow import keras
from tensorflow.keras import layers

import config


def _compile_classifier(model: keras.Model) -> keras.Model:
    model.compile(
        optimizer=keras.optimizers.Adam(config.NN_LEARNING_RATE),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
        ],
    )
    return model


def build_cnn_model(n_features: int) -> keras.Model:
    inputs = keras.Input(shape=(n_features, 1), name="features")
    x = layers.Conv1D(32, kernel_size=3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="delay_probability")(x)
    return _compile_classifier(keras.Model(inputs=inputs, outputs=outputs, name="cnn_1d"))


def build_rnn_model(n_features: int) -> keras.Model:
    inputs = keras.Input(shape=(n_features, 1), name="features")
    x = layers.SimpleRNN(64, return_sequences=False)(inputs)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="delay_probability")(x)
    return _compile_classifier(keras.Model(inputs=inputs, outputs=outputs, name="rnn"))


def build_lstm_model(n_features: int) -> keras.Model:
    inputs = keras.Input(shape=(n_features, 1), name="features")
    x = layers.LSTM(64, return_sequences=False)(inputs)
    x = layers.Dense(32, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="delay_probability")(x)
    return _compile_classifier(keras.Model(inputs=inputs, outputs=outputs, name="lstm"))
