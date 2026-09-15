# USAGE
# python3 solutions/task4_transfer_learning_resnet50.py
#
# Chapter 5, task 4 - Transfer learning with ResNet50 (worked answer)
# Needs tensorflow. The first run downloads CIFAR-10 (about 170 MB) and the
# ResNet50 weights (about 95 MB). On a CPU each epoch takes a few minutes.

import numpy as np
import tensorflow as tf
from tensorflow import keras

TRAIN, TEST, SIZE = 5000, 1000, 96
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer",
               "dog", "frog", "horse", "ship", "truck"]

# ------------------- 1. Data -------------------
(X_train, y_train), (X_test, y_test) = keras.datasets.cifar10.load_data()
X_train, y_train = X_train[:TRAIN], y_train[:TRAIN].ravel()
X_test, y_test = X_test[:TEST], y_test[:TEST].ravel()


def pipeline(images, labels, shuffle):
    ds = tf.data.Dataset.from_tensor_slices((images, labels))
    if shuffle:
        ds = ds.shuffle(len(images), seed=42)

    def prepare(image, label):
        image = tf.image.resize(tf.cast(image, tf.float32), (SIZE, SIZE))
        return keras.applications.resnet50.preprocess_input(image), label

    return ds.map(prepare, num_parallel_calls=tf.data.AUTOTUNE).batch(32).prefetch(tf.data.AUTOTUNE)


train_ds = pipeline(X_train, y_train, shuffle=True)
test_ds = pipeline(X_test, y_test, shuffle=False)

# ------------------- 2. Borrow the base, add a head -------------------
base = keras.applications.ResNet50(weights="imagenet", include_top=False,
                                   input_shape=(SIZE, SIZE, 3), pooling="avg")
base.trainable = False

inputs = keras.Input(shape=(SIZE, SIZE, 3))
features = base(inputs, training=False)
outputs = keras.layers.Dense(10, activation="softmax")(features)
model = keras.Model(inputs, outputs)


def trainable_count(m):
    return int(sum(np.prod(w.shape) for w in m.trainable_weights))


# ------------------- 3. Stage 1: only the head learns -------------------
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("stage 1 trainable parameters: {:,}".format(trainable_count(model)))
model.fit(train_ds, epochs=3, validation_data=test_ds)
_, head_only = model.evaluate(test_ds, verbose=0)

# ------------------- 4. Stage 2: fine-tune the last stage -------------------
base.trainable = True
for layer in base.layers:
    layer.trainable = layer.name.startswith("conv5")
model.compile(optimizer=keras.optimizers.Adam(1e-5),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
print("stage 2 trainable parameters: {:,}".format(trainable_count(model)))
model.fit(train_ds, epochs=2, validation_data=test_ds)
_, fine_tuned = model.evaluate(test_ds, verbose=0)

# ------------------- 5. Compare -------------------
print("\ntest accuracy -- head only {:.1%}, after fine-tuning conv5 {:.1%}".format(head_only, fine_tuned))
probabilities = model.predict(test_ds.take(1), verbose=0)
for p, true in zip(probabilities[:8], y_test[:8]):
    print("  predicted {:<11} true {}".format(CLASS_NAMES[int(np.argmax(p))], CLASS_NAMES[int(true)]))

# Answer: a new head starts random, so its first gradients are large. Send them
# back through an unfrozen base and they overwrite the ImageNet features you
# borrowed before the head has learned anything. Train the head first, then
# unfreeze at a learning rate small enough to adjust the features, not erase them.
