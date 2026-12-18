"""Validated TensorFlow adapters of project ncps.torch WiredCfC/LTC cells."""
import numpy as np
import tensorflow as tf
from tensorflow import keras


@keras.utils.register_keras_serializable(package="wisdom")
class SparseCfCStage(keras.layers.Layer):
    def __init__(self, units, mask, **kwargs):
        super().__init__(**kwargs)
        self.units = units
        self.mask_values = np.asarray(mask, dtype=np.float32)
        self.ff1 = keras.layers.Dense(units)
        self.ff2 = keras.layers.Dense(units)
        self.time_a = keras.layers.Dense(units)
        self.time_b = keras.layers.Dense(units)

    def build(self, input_shape):
        self.mask = self.add_weight("sparsity_mask", shape=self.mask_values.shape,
                                    initializer=keras.initializers.Constant(self.mask_values), trainable=False)
        for layer in [self.ff1, self.ff2, self.time_a, self.time_b]:
            layer.build((None, self.mask_values.shape[0]))
        super().build(input_shape)

    def call(self, inputs):
        signal, hidden, elapsed = inputs
        joined = tf.concat([signal, hidden], axis=-1)
        first = tf.tanh(tf.matmul(joined, self.ff1.kernel * self.mask) + self.ff1.bias)
        second = tf.tanh(tf.matmul(joined, self.ff2.kernel * self.mask) + self.ff2.bias)
        gate = tf.sigmoid(self.time_a(joined) * elapsed + self.time_b(joined))
        return first * (1 - gate) + second * gate

    def get_config(self):
        return dict(super().get_config(), units=self.units, mask=self.mask_values.tolist())


@keras.utils.register_keras_serializable(package="wisdom")
class TorchEquivalentNCPCell(keras.layers.AbstractRNNCell):
    def __init__(self, layer_sizes, masks, **kwargs):
        super().__init__(**kwargs)
        self.layer_sizes = list(layer_sizes)
        self.masks = masks
        self.stages = [SparseCfCStage(n, mask) for n, mask in zip(layer_sizes, masks)]

    @property
    def state_size(self):
        return sum(self.layer_sizes)

    @property
    def output_size(self):
        return self.layer_sizes[-1]

    def call(self, inputs, states, training=None):
        signal, elapsed = inputs
        elapsed = tf.reshape(elapsed, [-1, 1])
        hidden = tf.split(states[0], self.layer_sizes, axis=-1)
        updated = []
        for stage, old in zip(self.stages, hidden):
            signal = stage((signal, old, elapsed))
            updated.append(signal)
        return signal, [tf.concat(updated, axis=-1)]

    def load_torch_weights(self, reference):
        for i, stage in enumerate(self.stages):
            for name in ["ff1", "ff2", "time_a", "time_b"]:
                getattr(stage, name).set_weights([reference[f"layer_{i}.{name}.weight"].T,
                                                 reference[f"layer_{i}.{name}.bias"]])

    def get_config(self):
        return dict(super().get_config(), layer_sizes=self.layer_sizes, masks=self.masks)


@keras.utils.register_keras_serializable(package="wisdom")
class TorchEquivalentLTCCell(keras.layers.AbstractRNNCell):
    def __init__(self, input_size, units, ode_unfolds=6, **kwargs):
        super().__init__(**kwargs)
        self.input_size = input_size
        self.units = units
        self.ode_unfolds = ode_unfolds
        self.params = {}

    @property
    def state_size(self):
        return self.units

    def build(self, input_shape):
        n, f = self.units, self.input_size
        shapes = {k: (n,) for k in ["gleak", "vleak", "cm", "output_w", "output_b"]}
        shapes.update({k: (n, n) for k in ["sigma", "mu", "w", "erev", "sparsity_mask"]})
        shapes.update({k: (f, n) for k in ["sensory_sigma", "sensory_mu", "sensory_w", "sensory_erev", "sensory_sparsity_mask"]})
        shapes.update({k: (f,) for k in ["input_w", "input_b"]})
        for name, shape in shapes.items():
            self.params[name] = self.add_weight(name, shape=shape, initializer="zeros", trainable="sparsity_mask" not in name)
        super().build(input_shape)

    def call(self, inputs, states, training=None):
        signal, elapsed = inputs
        p = self.params
        elapsed = tf.maximum(tf.reshape(elapsed, [-1, 1]), 1e-6)
        signal = signal * p["input_w"] + p["input_b"]
        sensory = tf.nn.softplus(p["sensory_w"]) * tf.sigmoid(p["sensory_sigma"] * (signal[:, :, None] - p["sensory_mu"]))
        sensory *= p["sensory_sparsity_mask"]
        sn = tf.reduce_sum(sensory * p["sensory_erev"], axis=1)
        sd = tf.reduce_sum(sensory, axis=1)
        cm = tf.nn.softplus(p["cm"]) / (elapsed / self.ode_unfolds)
        w = tf.nn.softplus(p["w"])
        gleak = tf.nn.softplus(p["gleak"])
        voltage = states[0]
        for _ in range(self.ode_unfolds):
            activation = w * tf.sigmoid(p["sigma"] * (voltage[:, :, None] - p["mu"]))
            activation *= p["sparsity_mask"]
            numerator = tf.reduce_sum(activation * p["erev"], axis=1) + sn
            denominator = tf.reduce_sum(activation, axis=1) + sd
            voltage = (cm * voltage + gleak * p["vleak"] + numerator) / (cm + gleak + denominator + 1e-8)
        # Project LTCClassifier uses raw state for both next layer and head.
        # Preserve the source's unused output affine parameters for auditing.
        return voltage, [voltage]

    def load_torch_weights(self, reference, index):
        for name, variable in self.params.items():
            variable.assign(reference[f"cell{index}.{name}"])

    def get_config(self):
        return dict(super().get_config(), input_size=self.input_size, units=self.units, ode_unfolds=self.ode_unfolds)


def ncp_cell(reference):
    sizes = [39, 25, 6]
    masks = [reference[f"layer_{i}.sparsity_mask"].T.tolist() for i in range(3)]
    return TorchEquivalentNCPCell(sizes, masks)


def verify_reference(path, kind):
    reference = np.load(path)
    cells = [ncp_cell(reference)] if kind == "cfc_ncp" else [TorchEquivalentLTCCell(reference["fixture0_input"].shape[-1], 70), TorchEquivalentLTCCell(70, 35)]
    errors = {}
    for index, cell in enumerate(cells):
        prefix = "fixture_" if kind == "cfc_ncp" else f"fixture{index}_"
        x = tf.Variable(reference[prefix + "input"])
        h = tf.Variable(reference[prefix + "hidden"])
        dt = tf.Variable(reference[prefix + "dt"])
        cell((x, dt), [h])
        if kind == "cfc_ncp":
            cell.load_torch_weights(reference)
        else:
            cell.load_torch_weights(reference, index)
        with tf.GradientTape() as tape:
            output, state = cell((x, dt), [h])
            loss = tf.reduce_sum(state[0] * reference[prefix + "probe"])
        gradients = tape.gradient(loss, [x, h, dt])
        checks = [("output", output.numpy(), reference[prefix + "output"]),
                  ("state", state[0].numpy(), reference[prefix + "gradient_target"])]
        checks += [(name + "_gradient", value.numpy(), reference[prefix + name + "_gradient"])
                   for name, value in zip(["input", "hidden", "dt"], gradients)]
        for name, value, expected in checks:
            errors[f"cell{index}_{name}"] = float(np.max(np.abs(value - expected)))
            if not np.allclose(value, expected, rtol=5e-4, atol=2e-5):
                raise RuntimeError(f"{kind} parity failed {index}/{name}: {errors}")
    seq, dt = reference["sequence"], reference["sequence_dt"]
    states = [tf.zeros((len(seq), c.state_size)) for c in cells]
    for t in range(seq.shape[1]):
        value = seq[:, t]
        for i, cell in enumerate(cells):
            value, next_state = cell((value, dt[:, t]), [states[i]])
            states[i] = next_state[0]
    errors["sequence_output"] = float(np.max(np.abs(value.numpy() - reference["sequence_output"])))
    assert np.allclose(value.numpy(), reference["sequence_output"], rtol=5e-4, atol=2e-5)
    return errors


def build_model(shape, path, kind, readout="last"):
    if readout not in ("last", "mean"):
        raise ValueError("Unknown liquid readout: " + readout)
    signal = keras.Input(shape=shape, name="amplitudes")
    elapsed = keras.Input(shape=(shape[0], 1), name="delta_seconds")
    value = keras.layers.BatchNormalization()(signal)
    with np.load(path) as reference:
        if kind == "cfc_ncp":
            cell = ncp_cell(reference)
            value = keras.layers.RNN(cell, return_sequences=readout == "mean")((value, elapsed))
            if readout == "mean":
                value = keras.layers.GlobalAveragePooling1D(name="mean_states")(value)
            output = keras.layers.Activation("softmax")(value)
            model = keras.Model({"amplitudes": signal, "delta_seconds": elapsed}, output)
            cell.load_torch_weights(reference)
        else:
            cells = [TorchEquivalentLTCCell(shape[1], 70), TorchEquivalentLTCCell(70, 35)]
            for i, cell in enumerate(cells):
                value = keras.layers.RNN(cell, return_sequences=i == 0 or readout == "mean")((value, elapsed))
            if readout == "mean":
                value = keras.layers.GlobalAveragePooling1D(name="mean_states")(value)
            classifier = keras.layers.Dense(6, activation="softmax")
            output = classifier(value)
            model = keras.Model({"amplitudes": signal, "delta_seconds": elapsed}, output)
            for i, cell in enumerate(cells):
                cell.load_torch_weights(reference, i)
            classifier.set_weights([reference["classifier_weight"].T, reference["classifier_bias"]])
    model.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"], jit_compile=True)
    return model
