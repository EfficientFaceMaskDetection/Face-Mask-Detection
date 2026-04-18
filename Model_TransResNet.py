import numpy as np
import cv2 as cv
import tensorflow as tf
from keras.src.models import Model
from keras.src.layers import Dense, GlobalAveragePooling2D, Reshape
from keras.src.layers import MultiHeadAttention, LayerNormalization, Add
from keras.src.optimizers import Adam
from keras_core.src.applications.resnet import ResNet101
from Evaluation import evaluation


def transformer_block(x, num_heads=4, key_dim=64):
    # Multi-head self-attention
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=key_dim)(x, x)
    x = Add()([x, attn_output])
    x = LayerNormalization()(x)

    # Feed-forward network
    ffn = Dense(256, activation='relu')(x)
    ffn = Dense(x.shape[-1])(ffn)

    x = Add()([x, ffn])
    x = LayerNormalization()(x)
    return x


def Model_TransResNet(train_data, train_target, test_data, test_target, sol=None, EP=None):
    if sol is None:
        sol = [5, 100]
    if EP is None:
        EP = 30

    IMG_SIZE = (224, 224, 3)

    # Resize
    train_resized = np.zeros((train_data.shape[0], *IMG_SIZE))
    for i in range(train_data.shape[0]):
        train_resized[i] = cv.resize(train_data[i], (IMG_SIZE[1], IMG_SIZE[0]))

    test_resized = np.zeros((test_data.shape[0], *IMG_SIZE))
    for i in range(test_data.shape[0]):
        test_resized[i] = cv.resize(test_data[i], (IMG_SIZE[1], IMG_SIZE[0]))

    # Normalize
    train_resized = train_resized / 255.0
    test_resized = test_resized / 255.0

    # Base ResNet
    base_model = ResNet101(include_top=False, weights='imagenet', input_shape=IMG_SIZE)

    # Extract feature maps
    x = base_model.output  # shape: (None, 7, 7, 2048)

    # Convert to sequence (important for transformer)
    x = Reshape((-1, x.shape[-1]))(x)  # (None, 49, 2048)

    # Transformer block
    x = transformer_block(x)

    # Back to global representation
    x = GlobalAveragePooling2D()(tf.reshape(x, (-1, 7, 7, x.shape[-1])))

    # Classification head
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