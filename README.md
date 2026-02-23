# Image Classification Project

This is a PyTorch-based custom image classification project designed for academic practice and structured as a professional deep learning repository.

## Project Structure
```text
c:/pycharm/Deep_learning/
├── src/                # Contains source code files
│   ├── dataset.py      # Custom Dataset implementation
│   ├── model.py        # Custom CNN model architecture
│   ├── train.py        # Training loops and evaluation pipeline
│   └── predict.py      # Inference script
├── data/               # Project data directory (not tracked)
├── checkpoint/         # Contains model weights over epochs
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Setup & Installation
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Put your train and valid data under `data/natural_scenes/train` and `data/natural_scenes/valid` respectively.

## Training the Model
To start training the model from scratch:
```bash
python src/train.py -e 50
```
Resume from a specific checkpoint:
```bash
python src/train.py -c checkpoint/checkpoint_scenes.pth -e 100
```

## Inference & Prediction
Use `predict.py` to classify images within a specific folder:
```bash
python src/predict.py -i <path_to_image_folder>
```
