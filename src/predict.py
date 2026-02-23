import torch
import torch.nn as nn
import torch.optim as optim
import os
import cv2
from torchvision.transforms.v2 import Resize

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from src.model import MyCNN
from argparse import ArgumentParser

def get_args():
    parser = ArgumentParser(description="Train CNN model")
    parser.add_argument("--image_path","-i",type=str)
    args = parser.parse_args()
    return args


def cv2_to_tensor(img_path):
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)  # BGR -> RGB
    img = cv2.resize(img, (224, 224))
    img = img.astype("float32") / 255.0
    img = torch.from_numpy(img).permute(2, 0, 1)
    img = img.unsqueeze(0) # (1,C,H,W)

    return img


if __name__ == '__main__':
    paths = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
    arg=get_args()
    if arg.image_path is None:
        print("bạn chưa nhập đường dẫn ảnh")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model=MyCNN().to(device)
    criterion=nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    checkpoint = torch.load("checkpoint/checkpoint_scenes.pth", map_location=device)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    for image_file in os.listdir(arg.image_path):
        img_path = os.path.join(arg.image_path, image_file)

        matrix=cv2_to_tensor(img_path).to(device)
        with torch.no_grad():
            prediction=model(matrix)
            value = torch.argmax(prediction, dim=1)
            print(f"dự đoán của ảnh có đường dẫn : {image_file} là :{paths[value]}")



