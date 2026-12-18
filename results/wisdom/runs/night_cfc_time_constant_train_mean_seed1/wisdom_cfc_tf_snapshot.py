"""TensorFlow adapter for the exact ncps.torch CfCCell equations we use.

The stock ncps TF cell differs in candidate activation and time-gate sign.
This adapter is checked against actual PyTorch cells with shared weights.
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="wisdom")
def lecun_tanh(value):
    return 1.7159 * tf.tanh(0.666 * value)


@keras.utils.register_keras_serializable(package="wisdom")
class TorchEquivalentCfCCell(keras.layers.AbstractRNNCell):
    def __init__(self, units, backbone_units=64, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.backbone_units = backbone_units
        self.backbone = keras.layers.Dense(backbone_units, activation=lecun_tanh)
        self.ff1 = keras.layers.Dense(units)
        self.ff2 = keras.layers.Dense(units)
        self.time_a = keras.layers.Dense(units)
        self.time_b = keras.layers.Dense(units)

    @property
    def state_size(self):
        return self.units

    def call(self, inputs, states, training=None):
        signal, elapsed = inputs
        value = self.backbone(tf.concat([signal, states[0]], axis=-1))
        candidate1 = tf.tanh(self.ff1(value))
        candidate2 = tf.tanh(self.ff2(value))
        gate = tf.sigmoid(self.time_a(value) * tf.reshape(elapsed, [-1, 1]) + self.time_b(value))
        hidden = candidate1 * (1.0 - gate) + gate * candidate2
        return hidden, [hidden]

    def get_config(self):
        return dict(super().get_config(), units=self.units, backbone_units=self.backbone_units)

    def load_torch_weights(self, reference, index):
        for name in ["backbone", "ff1", "ff2", "time_a", "time_b"]:
            layer = getattr(self, name)
            layer.set_weights([reference[f"cell{index}_{name}_weight"].T,
                               reference[f"cell{index}_{name}_bias"]])


def verify_reference(path):
    reference = np.load(path)
    errors = {}
    for index, units in enumerate([70, 35]):
        cell = TorchEquivalentCfCCell(units)
        x = tf.Variable(reference[f"cell{index}_input"])
        h = tf.Variable(reference[f"cell{index}_hidden"])
        dt = tf.Variable(reference[f"cell{index}_dt"])
        cell((x, dt), [h])
        cell.load_torch_weights(reference, index)
        with tf.GradientTape() as tape:
            output, _ = cell((x, dt), [h])
            loss = tf.reduce_sum(output * reference[f"cell{index}_probe"])
        gradients = tape.gradient(loss, [x, h, dt])
        errors[f"cell{index}_output"] = float(np.max(np.abs(output.numpy() - reference[f"cell{index}_output"])))
        for name, value in zip(["input", "hidden", "dt"], gradients):
            error = float(np.max(np.abs(value.numpy() - reference[f"cell{index}_{name}_gradient"])))
            errors[f"cell{index}_{name}_gradient"] = error
    sequence = reference["sequence"]
    dt = reference["sequence_dt"]
    cells = [TorchEquivalentCfCCell(70), TorchEquivalentCfCCell(35)]
    hidden = [tf.zeros((len(sequence), n)) for n in [70, 35]]
    for index, cell in enumerate(cells):
        cell((sequence[:, 0] if index == 0 else hidden[0], dt[:, 0]), [hidden[index]])
        cell.load_torch_weights(reference, index)
    for t in range(sequence.shape[1]):
        value = sequence[:, t]
        for index, cell in enumerate(cells):
            value, _ = cell((value, dt[:, t]), [hidden[index]])
            hidden[index] = value
    errors["stacked_sequence"] = float(np.max(np.abs(hidden[-1].numpy() - reference["sequence_output"])))
    if max(errors.values()) > 2e-5:
        raise RuntimeError(f"TensorFlow/PyTorch CfC parity failed: {errors}")
    return errors


def build_model(shape, reference_path, readout="last"):
    if readout not in ("last", "mean"):
        raise ValueError("Unknown CfC readout: " + readout)
    amplitude = keras.Input(shape=shape, name="amplitudes")
    elapsed = keras.Input(shape=(shape[0], 1), name="delta_seconds")
    value = keras.layers.BatchNormalization()(amplitude)
    first = TorchEquivalentCfCCell(70)
    second = TorchEquivalentCfCCell(35)
    value = keras.layers.RNN(first, return_sequences=True)((value, elapsed))
    value = keras.layers.RNN(second, return_sequences=readout == "mean")((value, elapsed))
    if readout == "mean":
        value = keras.layers.GlobalAveragePooling1D(name="mean_states")(value)
    classifier = keras.layers.Dense(6, activation="softmax")
    output = classifier(value)
    model = keras.Model({"amplitudes": amplitude, "delta_seconds": elapsed}, output)
    with np.load(reference_path) as ref:
        first.load_torch_weights(ref, 0)
        second.load_torch_weights(ref, 1)
        classifier.set_weights([ref["classifier_weight"].T, ref["classifier_bias"]])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"],
                  jit_compile=True)
    return model
