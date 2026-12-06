from pathlib import Path

from sklearn.model_selection import train_test_split
import tensorflow as tf
import numpy as np


class HousePriceModel:

    def __init__(self):
        self.model = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None

    def load_data(self, test_size = 0.25, random_state = 31):
        file_path = Path(__file__).parent / "datasets" / "house_price_dataset.txt"
        data = np.loadtxt(file_path)
        
        #Data splitting
        X = data[:, 0:-1]  # From all data take all columns, but last
        Y = data[:, -1]    # From all data take only last column

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            Y,
            test_size=test_size,
            random_state=random_state
        )

    def build(self):
        self.model = tf.keras.Sequential([
            #Input layers is in the size of training data variable count
            tf.keras.layers.Input(shape=(self.X_train.shape[1],)),
            
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(32, activation="relu"),
            
            #Output layer, only 1 output - predicted price
            tf.keras.layers.Dense(1)
        ])

        self.model.compile(optimizer="adam",loss="mse",metrics=["mae"])

    def train(self, epochs=100):
        self.model.fit(
            self.X_train,
            self.y_train,
            epochs=epochs,
            batch_size=16,
            validation_split=0.2
        )

    def evaluate(self):
        return self.model.evaluate(self.X_test,self.y_test)
    
    def get_metrics(self):
        
        loss, mae = self.model.evaluate(
            self.X_test,
            self.y_test,
            verbose=0
        )

        rmse = np.sqrt(loss)

        metrics = {
            "MSE": loss,
            "MAE": mae,
            "RMSE": rmse
        }

        return metrics

    def predict(self, input_data):
        return self.model.predict(input_data)