import torch
import torch.nn as nn
import torch.optim as optim
import os

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent))

from torch.utils.data import DataLoader
from src.model import MyCNN
from src.dataset import MyDataset
from sklearn.metrics import accuracy_score
from sklearn.metrics import  classification_report
from torchvision import transforms
from argparse import ArgumentParser
from tqdm import tqdm

def get_args():
    parser = ArgumentParser(description="Train CNN model")
    parser.add_argument("--checkpoint","-c",type=str, default=None)
    parser.add_argument("--epoch_num", "-e", type=int, default=50)

    args = parser.parse_args()
    return args



if __name__ == '__main__':
    arg=get_args()
    epoch_num=arg.epoch_num

    train_transform = transforms.Compose([
        transforms.RandomAffine(
            degrees=30,
            translate=(0.1, 0.1),
            scale=(0.8, 1.2),
            shear=10
        ),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.5,
            hue=0.1
        ),
        transforms.Resize((224,224)),
        transforms.ToTensor()
    ])  
    test_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor()
    ])
    train_dataset=MyDataset(train=True,transform=train_transform)
    test_dataset=MyDataset(train=False, transform=test_transform)

    train_dataloader=DataLoader(train_dataset, batch_size=32,drop_last=True,shuffle=True)
    test_dataloader=DataLoader(test_dataset,batch_size=32,drop_last=False,shuffle=False)

    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=MyCNN().to(device)

    criterion=nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.001, momentum=0.9)

    if arg.checkpoint is not None and os.path.exists(arg.checkpoint):
        checkpoint=torch.load(arg.checkpoint)
        start_epoch=checkpoint["epoch_num"]+1
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        best_accuracy=checkpoint["best_accuracy"]
    else:
        start_epoch=0
        best_accuracy = 0




    for epoch in range(start_epoch,epoch_num):

        model.train()
        process_bar=tqdm(train_dataloader,desc=f"Epoch {epoch+1}/{epoch_num}")
        for iter,(image,label) in enumerate(process_bar):
            image=image.to(device)
            label=label.to(device)

            output=model(image)
            loss=criterion(output,label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        all_predictions = []
        all_labels = []
        for image,label in test_dataloader:
            image = image.to(device)
            # label = label.to(device)
            all_labels.extend(label)

            with torch.no_grad():
                prediction=model(image)
                value = torch.argmax(prediction, dim=1)
                all_predictions.extend(value.cpu().numpy())
        accuracy = accuracy_score(all_labels, all_predictions)
        print(classification_report(all_labels, all_predictions))

        check_point={
            "epoch_num":epoch,
            "model":model.state_dict(),
            "optimizer":optimizer.state_dict(),
            "best_accuracy": best_accuracy
        }
        os.makedirs("checkpoint", exist_ok=True)
        torch.save(check_point, "checkpoint/checkpoint_scenes.pth")


        if accuracy > best_accuracy:
            best_accuracy = accuracy
            # torch.save(model.state_dict(), "best_model.pth")
            print(f"✅ Saved best model at epoch {epoch + 1} with accuracy {accuracy:.4f}")




