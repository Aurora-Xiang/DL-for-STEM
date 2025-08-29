import torch.nn as nn
from fcn import FCNResNet50
from unet import UNet


class DetectionModel(nn.Module):
    def __init__(self, model_type, n_classes, n_channels = 1):
        super(DetectionModel, self).__init__()

        self.n_classes = n_classes
        self.model_type = model_type
        self.n_channels = n_channels
        #self.softmax = nn.Softmax(dim = 1)
        if model_type == 'fcn':
            self.model = FCNResNet50(n_classes=n_classes)
        elif model_type == 'unet':
            self.model = UNet(in_channels=n_channels, n_classes=n_classes)
        else:
            raise NotImplementedError('model type [%s] is not supported now.' % model_type)
        
    def forward(self, x):
        y = self.model(x)
        if self.model_type == 'fcn':
            y = y['out']
        return y
        #return self.softmax(y)
