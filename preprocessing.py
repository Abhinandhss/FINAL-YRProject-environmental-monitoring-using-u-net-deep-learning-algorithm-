import cv2
import numpy as np

IMG_SIZE = 512
NUM_CLASSES = 7

CLASS_DICT = {
    0: {'name': 'urban_land', 'color': (0, 255, 255)},
    1: {'name': 'agriculture_land', 'color': (255, 255, 0)},
    2: {'name': 'rangeland', 'color': (255, 0, 255)},
    3: {'name': 'forest_land', 'color': (0, 255, 0)},
    4: {'name': 'water', 'color': (0, 0, 255)},
    5: {'name': 'barren_land', 'color': (255, 255, 255)},
    6: {'name': 'unknown', 'color': (0, 0, 0)}
}

def preprocess_image(image_bytes):
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    original_size = image.shape[:2]
    
    image_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    image_normalized = image_resized.astype(np.float32) / 255.0
    image_batch = np.expand_dims(image_normalized, axis=0)
    
    return image_batch, image_resized, original_size

def postprocess_prediction(prediction):
    pred_class_mask = np.argmax(prediction[0], axis=-1)
    return pred_class_mask

def calculate_area_statistics(pred_class_mask):
    total_pixels = IMG_SIZE * IMG_SIZE
    statistics = {}
    
    for cls_idx in range(NUM_CLASSES):
        pixel_count = np.sum(pred_class_mask == cls_idx)
        percentage = (pixel_count / total_pixels) * 100
        
        if percentage > 0:
            statistics[CLASS_DICT[cls_idx]['name']] = {
                'percentage': round(percentage, 2),
                'pixel_count': int(pixel_count)
            }
    
    return statistics

def create_colored_mask(pred_class_mask):
    h, w = pred_class_mask.shape
    colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
    
    for cls_idx in range(NUM_CLASSES):
        mask = pred_class_mask == cls_idx
        colored_mask[mask] = CLASS_DICT[cls_idx]['color']
    
    return colored_mask

def create_overlay(original_image, colored_mask, alpha=0.5):
    overlay = cv2.addWeighted(original_image, 1 - alpha, colored_mask, alpha, 0)
    return overlay