import torch
import torch.nn as nn

# class UNet(nn.Module):
#     def __init__(self, in_channels, n_classes):
#         super(UNet, self).__init__()

#         def conv_block(in_channels, n_classes):
#             return nn.Sequential(
#                 nn.Conv2d(in_channels, n_classes, kernel_size=3, padding=1),
#                 nn.BatchNorm2d(n_classes),
#                 nn.ReLU(inplace=True),
#                 nn.Conv2d(n_classes, n_classes, kernel_size=3, padding=1),
#                 nn.BatchNorm2d(n_classes),
#                 nn.ReLU(inplace=True)
#             )

#         self.n_classes = n_classes
#         self.encoder1 = conv_block(in_channels, 64)
#         self.encoder2 = conv_block(64, 128)
#         self.encoder3 = conv_block(128, 256)
#         self.encoder4 = conv_block(256, 512)

#         self.middle = conv_block(512, 1024)

#         self.decoder4 = conv_block(1024, 512)
#         self.decoder3 = conv_block(512, 256)
#         self.decoder2 = conv_block(256, 128)
#         self.decoder1 = conv_block(128, 64)

#         self.pool = nn.MaxPool2d(2)
#         self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
#         self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
#         self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
#         self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)

#         self.output = nn.Conv2d(64, n_classes, kernel_size=1) 
              
#     def forward(self, x):
#         enc1 = self.encoder1(x)
#         enc2 = self.encoder2(self.pool(enc1))
#         enc3 = self.encoder3(self.pool(enc2))
#         enc4 = self.encoder4(self.pool(enc3))

#         middle = self.middle(self.pool(enc4))

#         dec4 = self.decoder4(torch.cat([enc4, self.upconv4(middle)], 1))
#         dec3 = self.decoder3(torch.cat([enc3, self.upconv3(dec4)], 1))
#         dec2 = self.decoder2(torch.cat([enc2, self.upconv2(dec3)], 1))
#         dec1 = self.decoder1(torch.cat([enc1, self.upconv1(dec2)], 1))
        
#         return self.output(dec1)


class UNet(nn.Module):
    def __init__(self, in_channels, n_classes, dropout_prob=0.5):
        super(UNet, self).__init__()
 
        def conv_block(in_ch, out_ch, kernel_sizes=[3, 5], padding=[1, 2], use_dropout=False):
            layers = []
            for kernel_size, pad in zip(kernel_sizes, padding):
                layers.append(nn.Conv2d(in_ch, out_ch, kernel_size=kernel_size, padding=pad))
                layers.append(nn.BatchNorm2d(out_ch))
                layers.append(nn.ReLU(inplace=True))
                in_ch = out_ch

            if use_dropout:
                layers.append(nn.Dropout(dropout_prob))
            
            return nn.Sequential(*layers)

        self.n_classes = n_classes
        self.encoder1 = conv_block(in_channels, 64)
        self.encoder2 = conv_block(64, 128, use_dropout=False)
        self.encoder3 = conv_block(128, 256, use_dropout=False)
        self.encoder4 = conv_block(256, 512, use_dropout=False)

        self.middle = conv_block(512, 1024, use_dropout=False)

        self.decoder4 = conv_block(1024, 512)
        self.decoder3 = conv_block(512, 256)
        self.decoder2 = conv_block(256, 128)
        self.decoder1 = conv_block(128, 64)

        self.pool = nn.MaxPool2d(2)
        self.upconv4 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.upconv3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.upconv2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.upconv1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)

        self.output = nn.Conv2d(64, n_classes, kernel_size=1) 

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))

        middle = self.middle(self.pool(enc4))

        dec4 = self.decoder4(torch.cat([enc4, self.upconv4(middle)], 1))
        dec3 = self.decoder3(torch.cat([enc3, self.upconv3(dec4)], 1))
        dec2 = self.decoder2(torch.cat([enc2, self.upconv2(dec3)], 1))
        dec1 = self.decoder1(torch.cat([enc1, self.upconv1(dec2)], 1))
        
        return self.output(dec1)


if __name__ == '__main__':
    from torchsummary import summary
    # data = torch.ones([2, 1, 256, 256])
    model = UNet(1,4)
    summary(model, input_size=(1, 256, 256))