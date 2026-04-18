import numpy as np
import cv2 as cv
from keras.src.applications.resnet import ResNet50
from keras.src.models import Sequential
from keras.src.layers import Dense, GlobalMaxPooling2D
from keras.src.optimizers import Adam
from Evaluation import evaluation


def Model_ResNet50(train_data, train_target, test_data, test_target, sol=None, EP=None):
    print('ResNet50')
    if EP is None:
        EP = 5
    IMG_SIZE = [224, 224, 3]  # ResNet50 expects input size of (224, 224, 3)

    # Resizing and processing the input data
    Feat1 = np.zeros((train_data.shape[0], IMG_SIZE[0], IMG_SIZE[1] * IMG_SIZE[2]))
    for i in range(train_data.shape[0]):
        Feat1[i, :] = cv.resize(train_data[i], (IMG_SIZE[1] * IMG_SIZE[2], IMG_SIZE[0]))
    Feat1 = Feat1.reshape(Feat1.shape[0], IMG_SIZE[0], IMG_SIZE[1], IMG_SIZE[2])

    # Resizing and processing the input data
    Feat2 = np.zeros((test_data.shape[0], IMG_SIZE[0], IMG_SIZE[1] * IMG_SIZE[2]))
    for i in range(test_data.shape[0]):
        Feat2[i, :] = cv.resize(test_data[i], (IMG_SIZE[1] * IMG_SIZE[2], IMG_SIZE[0]))
    Feat2 = Feat2.reshape(Feat2.shape[0], IMG_SIZE[0], IMG_SIZE[1], IMG_SIZE[2])

    # Pretrained ResNet50 model
    base_model = ResNet50(weights='imagenet', include_top=False, input_shape=IMG_SIZE)
    model = Sequential()
    model.add(base_model)
    model.add(GlobalMaxPooling2D())  # Pooling layer to reduce the feature maps
    model.add(Dense(units=train_target.shape[1], activation='sigmoid'))  # Output layer

    model.compile(optimizer=Adam(learning_rate=0.0001), loss='binary_crossentropy', metrics=['accuracy'])

    model.fit(Feat1, train_target, epochs=EP, batch_size=4, validation_data=(Feat2, test_target))
    pred = np.round(model.predict(Feat2)).astype(int)
    pred[pred >= 0.5] = 1
    pred[pred < 0.5] = 0
    Eval = evaluation(test_target, pred)
    return Eval
