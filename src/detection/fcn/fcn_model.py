import torch.nn as nn
import torchvision.models as models
from torchvision.models.segmentation.fcn import FCNHead


class FCNResNet50(nn.Module):
    def __init__(self, n_classes, pretrained=True):
        super(FCNResNet50, self).__init__()
        
        self.n_classes = n_classes

        self.model = models.segmentation.fcn_resnet50(pretrained=pretrained)
        
        # 更改输入层以适应单通道输入
        self.model.backbone.conv1 = nn.Conv2d(1, 64, kernel_size=(7, 7), stride=(2, 2), padding=(3, 3), bias=False)
        
        # 更改输出层以适应您的类别数
        self.model.classifier = FCNHead(2048, n_classes)
        
    def forward(self, x):
        return self.model(x)