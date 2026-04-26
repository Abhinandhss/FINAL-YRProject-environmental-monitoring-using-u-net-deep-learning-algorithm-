import tensorflow as tf
from tensorflow import keras
import numpy as np
import json
import os

MODEL_PATH = 'model/best_unet_model.keras'
MODEL_INFO_PATH = 'model/model_info.json'

class ModelLoader:
    def __init__(self):
        self.model = None
        self.model_info = None
        self.load_model()
    
    def load_model(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")
        
        if not os.path.exists(MODEL_INFO_PATH):
            raise FileNotFoundError(f"Model info file not found at {MODEL_INFO_PATH}")
        
        self.model = keras.models.load_model(MODEL_PATH, compile=False)
        
        with open(MODEL_INFO_PATH, 'r') as f:
            self.model_info = json.load(f)
        
        print("Model loaded successfully")
        print(f"Model Input Shape: {self.model.input_shape}")
        print(f"Model Output Shape: {self.model.output_shape}")
    
    def predict(self, preprocessed_image):
        if self.model is None:
            raise RuntimeError("Model not loaded")
        
        prediction = self.model.predict(preprocessed_image, verbose=0)
        return prediction
    
    def get_model_info(self):
        return self.model_info

model_loader = ModelLoader()