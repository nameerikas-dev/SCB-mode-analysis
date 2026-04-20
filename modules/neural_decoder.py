'''
import tensorflow as tf
from tensorflow import keras
from keras import regularizers

class decoder_nn:
    def __init__(self):
        self.keras_model = self.build_nn()
        self.compile_nn()

    def build_nn(self):
        model = tf.keras.models.Sequential([
            tf.keras.layers.Conv2D(28, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Conv2D(28, (3, 3), activation='relu', input_shape=(28, 28, 1)),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Conv2D(28, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        ])
        return model

    def compile_nn(self):
        self.keras_model.compile(
            optimizer=tf.keras.optimizers.Adam(0.001),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[tf.keras.metrics.SparseCategoricalAccuracy()],
        )

    def train_nn(self, input_images, output_images, epochs = 20, split = 0.8, batch_size = 100):
        """
        args: input_image (images before encoding), ouput_image(images after encoding)
        optional args: epochs, split, batch_size
        return: training history from keras
        """

        images = float(input_images/255) #turn into float value for NN

        [train_input, test_input] = split_train_test(input_images, split)
        [train_output, test_output] = split_train_test(output_images, split)
        
        self.history = self.keras_model.fit(
        train_input,
        train_output,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=(test_input, test_output),
        )

    def split_train_test(images, split):
        image_count = len(images)
        split_point = image_count*split
        train_images = input_images[0:split_point]
        test_images = input_images[split_point+1:image_count]
        return [train_images, test_images]
'''