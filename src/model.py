import torch
import torch.nn as nn

def conv_block(in_channels,out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels=in_channels,out_channels=out_channels,kernel_size=3,padding=1),
        nn.BatchNorm2d(out_channels),
        nn.LeakyReLU(),
        nn.MaxPool2d(kernel_size=2)
    )
def fc_block(in_feature, out_feature):
    return nn.Sequential(
        nn.Dropout(p=0.5),
        nn.Linear(in_features=in_feature,out_features=out_feature),
        nn.LeakyReLU()
    )



class MyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature=nn.Sequential(
            conv_block(3,16),
            conv_block(16,32),
            conv_block(32,64),
            conv_block(64,128),
            conv_block(128,256)
        )
        self.flatten=nn.Flatten()
        self.fc=nn.Sequential(
            fc_block(12544, 512),
            fc_block(512, 1024),
            fc_block(1024, 2048)
        )
        self.fc2 = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(in_features=2048, out_features=6),
        )



    def forward(self,x):
        x= self.feature(x)
        x=self.flatten(x)
        x=self.fc(x)
        x=self.fc2(x)
        return x