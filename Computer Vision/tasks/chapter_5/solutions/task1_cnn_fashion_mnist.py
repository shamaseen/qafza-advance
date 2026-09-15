# USAGE
# python3 task1_cnn_fashion_mnist.py --epochs 3
# add --augment to train the bonus model with data augmentation

import argparse
import numpy as np
from tensorflow import keras

ap = argparse.ArgumentParser()
ap.add_argument("-e", "--epochs", type=int, default=3, help="training epochs")
ap.add_argument("-a", "--augment", action="store_true", help="bonus: data augmentation")
args = vars(ap.parse_args())

CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
	"Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

# ------------------- 1. Load and prepare -------------------
(X_train_full, y_train_full), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
X_train_full = X_train_full[..., np.newaxis] / 255.0
X_test = X_test[..., np.newaxis] / 255.0

X_valid, X_train = X_train_full[:5000], X_train_full[5000:]
y_valid, y_train = y_train_full[:5000], y_train_full[5000:]
print("train {}, valid {}, test {}".format(X_train.shape, X_valid.shape, X_test.shape))

# ------------------- 2. The CNN from the chapter -------------------
from functools import partial

DefaultConv2D = partial(keras.layers.Conv2D, kernel_size=3, activation="relu", padding="same")

layers = [keras.layers.Input(shape=(28, 28, 1))]
if args["augment"]:
	layers += [keras.layers.RandomFlip("horizontal"), keras.layers.RandomRotation(0.05)]
layers += [
	DefaultConv2D(filters=64, kernel_size=7),
	keras.layers.MaxPooling2D(pool_size=2),
	DefaultConv2D(filters=128),
	DefaultConv2D(filters=128),
	keras.layers.MaxPooling2D(pool_size=2),
	DefaultConv2D(filters=256),
	DefaultConv2D(filters=256),
	keras.layers.MaxPooling2D(pool_size=2),
	keras.layers.Flatten(),
	keras.layers.Dense(units=128, activation="relu"),
	keras.layers.Dropout(0.5),
	keras.layers.Dense(units=64, activation="relu"),
	keras.layers.Dropout(0.5),
	keras.layers.Dense(units=10, activation="softmax"),
]
model = keras.models.Sequential(layers)

# ------------------- 3. Summary -------------------
model.summary()
# The first conv layer has 64 * (7*7*1) + 64 = 3200 parameters: a filter is
# shared across the whole image, so its cost does not depend on the image size.
# A Dense layer connects every input to every unit, which is why it dominates.

# ------------------- 4. Train and evaluate -------------------
model.compile(loss="sparse_categorical_crossentropy", optimizer="nadam", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=args["epochs"], validation_data=(X_valid, y_valid))

(loss, accuracy) = model.evaluate(X_test, y_test)
print("test loss={:.4f}  test accuracy={:.4f}".format(loss, accuracy))

# ------------------- 5. Predict the first 10 test images -------------------
predictions = model.predict(X_test[:10]).argmax(axis=1)
for (pred, true) in zip(predictions, y_test[:10]):
	mark = "ok " if pred == true else "MISS"
	print("{} predicted={:<12} true={}".format(mark, CLASSES[pred], CLASSES[true]))

# Bonus: run it both ways and compare the numbers instead of guessing. A
# horizontal flip is safe for Fashion-MNIST (the classes are left-right
# symmetric), but augmentation fights overfitting, and at 3 epochs this model is
# still underfitting - so expect little or no gain until you train much longer.
