"""
Dataset Loader for VisDrone Dataset.
This script downloads the VisDrone dataset and prepares it for YOLOv8 training.
Ultralytics has built-in support for VisDrone, so we can just use their dataset YAML.
"""
import os
import yaml
from ultralytics.utils.downloads import download

def prepare_dataset(data_dir="data"):
    """
    Prepares the VisDrone dataset for YOLOv8.
    """
    os.makedirs(data_dir, exist_ok=True)
    print(f"Dataset will be downloaded and prepared in: {os.path.abspath(data_dir)}")
    
    # Ultralytics YOLOv8 can automatically download VisDrone using the VisDrone.yaml file.
    # We will create a custom yaml file if needed, or just rely on the built-in one.
    # The built-in VisDrone.yaml downloads to the datasets folder relative to the current working directory.
    
    print("To download the dataset, you can simply pass 'VisDrone.yaml' to the YOLO model during training.")
    print("Alternatively, you can manually download it from: https://github.com/VisDrone/VisDrone-Dataset")
    
    # Create a custom yaml to force download into our data directory
    custom_yaml_path = os.path.join(data_dir, "VisDrone_custom.yaml")
    
    yaml_content = {
        'path': os.path.abspath(data_dir),
        'train': 'VisDrone2019-DET-train/images',
        'val': 'VisDrone2019-DET-val/images',
        'test': 'VisDrone2019-DET-test-dev/images',
        'names': {
            0: 'pedestrian',
            1: 'people',
            2: 'bicycle',
            3: 'car',
            4: 'van',
            5: 'truck',
            6: 'tricycle',
            7: 'awning-tricycle',
            8: 'bus',
            9: 'motor'
        }
    }
    
    with open(custom_yaml_path, 'w') as f:
        yaml.dump(yaml_content, f)
        
    print(f"Created custom dataset configuration at: {custom_yaml_path}")
    print("Note: You will need to download the VisDrone images and labels into the data directory.")

if __name__ == "__main__":
    prepare_dataset()
