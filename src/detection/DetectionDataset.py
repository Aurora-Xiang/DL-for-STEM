import logging
import random
from os import listdir
from os.path import isfile, join, splitext
from pathlib import Path

import cv2
import DetectUtility
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image, ImageEnhance
from torch.utils.data import Dataset


# normlize to [0,1]
def preprocess(img):
    # img = DetectUtility.standardize(img)
    img = np.array(img)
    img = (img - img.min())/img.ptp().astype(np.float32)
    return img

class DetectionDataset(Dataset):
    def __init__(self, 
                 gan_images_dir,
                 sim_images_dir,
                 labels_dirs,
                 source_weight,
                 augment=False,
                 crop_size=None,
                 tol=0.5):
        self.gan_images_dir = Path(gan_images_dir)
        self.sim_images_dir = Path(sim_images_dir)
        self.labels_dirs = [Path(labels_dir) for labels_dir in labels_dirs]
        self.source_weight = source_weight
        self.crop_size = crop_size
        self.augment = augment
        self.ids = [splitext(file)[0] for file in listdir(gan_images_dir) if isfile(join(gan_images_dir, file)) and not file.startswith('.')]
        self.mask_values = list(range(len(labels_dirs)+1))
        if not self.ids:
            raise RuntimeError(f'No input file found in {gan_images_dir}, make sure you put your images there')
        
        logging.info(f'Creating dataset with {len(self.ids)} examples')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        name = self.ids[index]
        r = random.uniform(0, 1)
        if(r<self.source_weight):
            img_file = list(self.sim_images_dir.glob(name + '.*'))
        else:
            img_file = list(self.gan_images_dir.glob(name + '.*'))
        # img_file = list(self.images_dir.glob(name + '.*'))
        label_files = [list(labels_dir.glob('*'+name + '.*')) for labels_dir in self.labels_dirs]

        assert len(img_file) == 1, f'Either no image or multiple images found for the file {name}: {img_file}'
        for label_file in label_files:
            assert len(label_file) == 1, f'Either no label or multiple labels found for the file {name}: {label_file}'

        # uint8 [0,255]
        image = Image.open(img_file[0]).convert('L')

        # uint8 [0,255]
        label_files = [label_file[0] for label_file in label_files]
        # int64 (256,256) values:[0,1,2]
        label = torch.from_numpy(np.argmax(DetectUtility.create_label_from_files(label_files,0.1),axis=2))

        # Data augmentation
        if self.augment:
            image, label = self._augment_data(image, label)

        # Random crop
        if self.crop_size is not None:
            i, j, h, w = self._get_random_crop_params(image, self.crop_size)
            image = TF.crop(image, i, j, h, w)
            label = TF.crop(label, i, j, h, w)
        # Convert to tensor
        #image = DetectUtility.standardize(image)
        # float 32 [0,1] (batch, 1, n, n)
        image = preprocess(image)
        image = image[np.newaxis, ...]
        
        return {
            'image': torch.as_tensor(image.copy()).float().contiguous(),
            'mask': label.contiguous()
        }

    def _augment_data(self, image, label):
        # Random horizontal flip
        if random.random() > 0.5:
            image = TF.hflip(image)
            label = TF.hflip(label)

        if random.random() > 0.5:
            l, w  = image.size

            if random.random() > 0.5:
                l2, w2 = int(l/2), int(w/2)
                image = (image.resize((l2, w2), Image.NEAREST)).resize((l,w), Image.NEAREST)
            else:
                l4, w4 = int(l/4), int(w/4)
                image = (image.resize((l4, w4), Image.NEAREST)).resize((l,w), Image.NEAREST)

        # Random brightness and contrast adjustment
        # brightness_factor = random.uniform(0.8, 1.2)
        # contrast_factor = random.uniform(0.8, 1.2)
        # image = TF.adjust_brightness(image, brightness_factor)
        # image = TF.adjust_contrast(image, contrast_factor)
        brightness_factor = random.uniform(0.6, 2.0)
        contrast_factor = random.uniform(0.6, 2.0)
        sharpness_factor = random.uniform(0.3, 2.0)
        kernel_factor = random.choice ([1,3,5])
        image = self.brightness_enhance(image, brightness_factor)
        image = self.contrast_enhance(image,contrast_factor)
        image = self.sharp_enhance(image,sharpness_factor)
        image = self.smooth_enhance(image,kernel_factor)

        return image, label

    def _get_random_crop_params(self, img, crop_size):
        w, h = img.size
        crop_h, crop_w = crop_size
        i = random.randint(0, h - crop_h)
        j = random.randint(0, w - crop_w)
        return i, j, crop_h, crop_w

    def brightness_enhance(self, image, factor):
        # image = Image.fromarray(image)

        brightness = ImageEnhance.Brightness(image)
        image_bright = brightness.enhance(factor)
        return image_bright


    def contrast_enhance(self, image, factor):
        # image = Image.fromarray(image)

        contrast = ImageEnhance.Contrast(image)
        image_contrast = contrast.enhance(factor)
        return image_contrast


    def sharp_enhance(self, image, factor):
        # image = Image.fromarray(image)

        sharpness = ImageEnhance.Sharpness(image)
        image_sharp = sharpness.enhance(factor)
        return image_sharp


    def smooth_enhance(self, image, kernel_size=5):
        image=np.array(image)
        if kernel_size % 2 == 0:
            raise ValueError("Kernel size must be an odd number.")

        if len(image.shape) != 2:
            raise ValueError("The input image must be a grayscale image.")

        # 创建一个大小为 kernel_size x kernel_size 的平均滤波器
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (
            kernel_size * kernel_size
        )

        # 使用 OpenCV 的 filter2D 函数对图像进行卷积操作
        smoothed_image = cv2.filter2D(image, -1, kernel)
        smoothed_image = Image.fromarray(smoothed_image)
        return smoothed_image
