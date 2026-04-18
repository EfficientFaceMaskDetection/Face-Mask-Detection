from keras.src.models import Sequential
from keras.src.layers import Dense, Dropout, LeakyReLU
import numpy as np
from Evaluation import evaluation


def Model_GAN(trainX, trainY, testX, testY, BS=None, sol=None, EP=None):
    if EP is None :
        EP = 5
    if sol is None:
        sol = [5, 100]
    trainX = np.reshape(trainX, (trainX.shape[0], 1, trainX.shape[1]))
    testX = np.reshape(testX, (testX.shape[0], 1, testX.shape[1]))

    DROPOUT = Dropout(0.4)  # Empirical hyperparameter
    discriminator = Sequential()
    discriminator.add(Dense(trainY.shape[1], activation="relu"))
    discriminator.add(DROPOUT)
    discriminator.add(Dense(trainY.shape[1], activation="relu"))
    discriminator.add(DROPOUT)
    discriminator.add(Dense(1, activation="sigmoid"))
    discriminator.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])

    LEAKY_RELU = LeakyReLU(0.2)  # Empirical hyperparameter
    generator = Sequential()
    generator.add(Dense(trainY.shape[1]))
    generator.add(LEAKY_RELU)
    generator.add(Dense(int(sol[0])))  # 512
    generator.add(LEAKY_RELU)
    generator.add(Dense(trainY.shape[1], activation="tanh"))
    generator.compile(optimizer="adam", loss="mse", metrics=["accuracy"])

    gan = Sequential()
    gan.add(generator)
    gan.add(discriminator)
    gan.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    gan.fit(trainX, trainY, epochs=EP, batch_size=BS, verbose=2, steps_per_epoch=int(sol[1]))
    out = gan.predict(testX)
    out = np.reshape(out, testY.shape)
    pred = np.round(out)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    Eval = evaluation(testY, pred)
    return Eval, pred

