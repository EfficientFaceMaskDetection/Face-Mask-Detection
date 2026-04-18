import keras
from keras.src.models import Model
from keras.src.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, Dropout, BatchNormalization, Activation
import numpy as np
from keras.src.optimizers import Adam
from Evaluation import net_evaluation


# -----------------------------
# Hybrid Atrous Convolution Block
# -----------------------------
def HAC_block(x, filters):
    conv1 = Conv2D(filters, 3, padding='same', dilation_rate=1, activation='relu')(x)
    conv2 = Conv2D(filters, 3, padding='same', dilation_rate=2, activation='relu')(x)
    conv3 = Conv2D(filters, 3, padding='same', dilation_rate=3, activation='relu')(x)

    concat = concatenate([conv1, conv2, conv3])
    concat = BatchNormalization()(concat)
    concat = Activation('relu')(concat)

    fused = Conv2D(filters, 1, padding='same', activation='relu')(concat)
    return fused


# -----------------------------
# AYOLOv3-HAC Model
# -----------------------------
def ayolov3_hac_model(input_size=(256, 256, 3), num_classes=3, HN=32):
    inputs = Input(input_size)

    # Encoder (YOLO-like + HAC)
    c1 = Conv2D(32, 3, activation='relu', padding='same')(inputs)
    c1 = HAC_block(c1, 32)
    p1 = MaxPooling2D((2, 2))(c1)

    c2 = Conv2D(64, 3, activation='relu', padding='same')(p1)
    c2 = HAC_block(c2, 64)
    p2 = MaxPooling2D((2, 2))(c2)

    c3 = Conv2D(128, 3, activation='relu', padding='same')(p2)
    c3 = HAC_block(c3, 128)
    p3 = MaxPooling2D((2, 2))(c3)

    c4 = Conv2D(256, 3, activation='relu', padding='same')(p3)
    c4 = HAC_block(c4, 256)
    d = Dropout(0.5)(c4)
    p4 = MaxPooling2D((2, 2))(d)

    # Bottleneck (strong HAC)
    c5 = Conv2D(512, 3, activation='relu', padding='same')(p4)
    c5 = HAC_block(c5, 512)
    d = Dropout(0.5)(c5)

    # Decoder (U-Net style reconstruction)
    u6 = UpSampling2D((2, 2))(d)
    u6 = concatenate([u6, c4])
    c6 = HAC_block(u6, 256)

    u7 = UpSampling2D((2, 2))(c6)
    u7 = concatenate([u7, c3])
    c7 = HAC_block(u7, 128)

    u8 = UpSampling2D((2, 2))(c7)
    u8 = concatenate([u8, c2])
    c8 = HAC_block(u8, 64)

    u9 = UpSampling2D((2, 2))(c8)
    u9 = concatenate([u9, c1])
    c9 = HAC_block(u9, HN)

    # Output Image
    outputs = Conv2D(num_classes, 1, activation='sigmoid')(c9)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model


def Model_AYolov3_HAC(Images, GT, HN=None, sol=None):
    if sol is None:
        sol = [5, 5, 50]
    if HN is None:
        HN = int(sol[0])

    IMG_SIZE = 256
    classes = 3
    optimizer = ['SGD', 'Adam', 'RMSprop', 'Adagrad', 'Adadelta']
    input_shape = (IMG_SIZE, IMG_SIZE, 3)

    # Resize Training Images
    Train_Temp = np.zeros((Images.shape[0], IMG_SIZE, IMG_SIZE, 3))
    for i in range(Images.shape[0]):
        Train_Temp[i] = np.resize(Images[i], input_shape)

    Train_X = Train_Temp

    # Resize Ground Truth
    GT_Temp = np.zeros((GT.shape[0], IMG_SIZE, IMG_SIZE, 3))
    for i in range(GT.shape[0]):
        GT_Temp[i] = np.resize(GT[i], input_shape)

    Train_Y = GT_Temp

    # Model
    model = ayolov3_hac_model(input_size=input_shape, num_classes=classes, HN=HN)

    model.compile(
        optimizer=Adam(),
        loss=keras.losses.binary_crossentropy,
        metrics=['accuracy']
    )

    model.summary()

    model.fit(Train_X, Train_Y, epochs=int(sol[1]), steps_per_epoch=int(sol[2]), verbose="auto")

    Predict = model.predict(Train_X)

    Eval = [net_evaluation(Train_Y[n].astype('uint8'),
                           Predict[n].astype('uint8'))
            for n in range(Predict.shape[0])]
    EVAl = np.mean(Eval, axis=0)
    return Predict, EVAl