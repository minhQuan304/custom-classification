import torch
import os
import cv2

from  torch.utils.data import Dataset
from PIL import Image

class MyDataset(Dataset):
    def __init__(self, train,transform=None):
        self.image_paths=[]
        self.labels=[]
        self.transform=transform
        paths=["buildings", "forest","glacier","mountain","sea","street"]

        if train:
            for i,path in enumerate(paths):
                catergory_path=os.path.join("data/natural_scenes/train", path)
                for image_name in os.listdir(catergory_path):
                    self.image_paths.append(os.path.join(catergory_path, image_name))

                    self.labels.append(i)
        else:
            for i,path in enumerate(paths):
                catergory_path=os.path.join("data/natural_scenes/valid", path)
                for image_name in os.listdir(catergory_path):
                    self.image_paths.append(os.path.join(catergory_path, image_name))

                    self.labels.append(i)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        img_label = self.labels[idx]

        # đọc ảnh cv2
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # chuyển numpy -> PIL trước khi transform
        img = Image.fromarray(img)

        # apply transform nếu có (có thể gồm Resize, RandomAffine, ColorJitter, ToTensor)
        if self.transform:
            img = self.transform(img)

        return img, img_label


# if __name__ == "__main__":
#    dataset=MyDataset(train=True)

