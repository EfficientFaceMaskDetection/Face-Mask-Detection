import numpy as np
import cv2 as cv
from keras.src.models import Model, Sequential
from keras.src.layers import Dense, GlobalAveragePooling2D
from keras.src.optimizers import Adam
from keras_core.src.applications.resnet import ResNet101
from Evaluation import evaluation


def Model_DilatedResNet(train_data, train_target, test_data, test_target, sol=None, EP=None):
    if sol is None:
        sol = [5, 100]
    if EP is None:
        EP = 30

    IMG_SIZE = (224, 224, 3)

    # Resize training images
    train_resized = np.zeros((train_data.shape[0], *IMG_SIZE))
    for i in range(train_data.shape[0]):
        train_resized[i] = cv.resize(train_data[i], (IMG_SIZE[1], IMG_SIZE[0]))

    # Resize testing images
    test_resized = np.zeros((test_data.shape[0], *IMG_SIZE))
    for i in range(test_data.shape[0]):
        test_resized[i] = cv.resize(test_data[i], (IMG_SIZE[1], IMG_SIZE[0]))

    # Normalize
    train_resized = train_resized / 255.0
    test_resized = test_resized / 255.0

    # Load base ResNet
    base_model = ResNet101(include_top=False, weights='imagenet', input_shape=IMG_SIZE)

    for layer in base_model.layers:
        if hasattr(layer, 'strides'):
            if layer.strides == (2, 2):
                layer.strides = (1, 1)  # remove downsampling
        if hasattr(layer, 'dilation_rate'):
            layer.dilation_rate = (2, 2)  # apply dilation

    # Build model
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(int(sol[0]), activation='relu')(x)
    x = Dense(train_target.shape[1], activation='relu')(x)
    model = Model(inputs=base_model.input, outputs=x)
    model.compile(optimizer=Adam(), loss='binary_crossentropy', metrics=['accuracy'])
    model.fit(train_resized, train_target, batch_size=64, steps_per_epoch=int(sol[1]), epochs=EP, verbose=1)
    pred = model.predict(test_resized)
    avg = np.mean(pred)
    pred[pred >= avg] = 1
    pred[pred < avg] = 0
    pred = pred.astype('int')
    Eval = evaluation(test_target, pred)
    return Eval