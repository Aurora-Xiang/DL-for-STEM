import os
import shutil
import sys

import imageio
import numpy as np
from cyclegan import DataAug
from ncempy.io import dm

sys.path.append("..")
from os import listdir
from os.path import isfile, join

import numpy as np

from utils import dataUtils, fileUtils
import cv2

from skimage.util import random_noise

# the pixel size of x and y always equal
def selectFile(source_dir, target_dir, pixel_size, jpg_dir = None, png_dir = None ):
    os.makedirs(target_dir, exist_ok=True)
    if jpg_dir is not None:
        os.makedirs(jpg_dir, exist_ok=True)
    if png_dir is not None:
        os.makedirs(png_dir, exist_ok=True)
    cnt = 0
    select = 0
    for file_path in fileUtils.findAllFile(source_dir, ['.dm4', '.dm3']):
        im=dm.dmReader(file_path)
        if im['pixelUnit'][0] == 'nm':
            cnt = cnt + 1
            # skip the exp data in haadf as there are labelled
            if ('HAADF' not in file_path) and abs(im['pixelSize'][0]-pixel_size) <1e-3:
                print(file_path, im['pixelSize'][0])
                select = select + 1
                file_name = fileUtils.getFileName(file_path)
                shutil.copyfile(file_path, target_dir + file_name)
                if jpg_dir is not None:
                    jpg_file = '{}.jpg'.format(fileUtils.removeExtension(file_path))
                    shutil.copyfile(jpg_file, jpg_dir + fileUtils.getFileName(jpg_file))
                if png_dir is not None:
                    png_file = '{}.png'.format(fileUtils.getFileNameWithoutExtension(file_path))
                    data = im['data'].astype(np.float32)
                    data = dataUtils.normalizeAndConvert2uint8(data)
                    imageio.imwrite(png_dir + png_file, data)

    print(cnt, select)

# 添加泊松噪声的函数
def add_poisson_noise(image):
    # 泊松噪声是基于图像本身的值
    vals = len(np.unique(image))
    vals = 2 ** np.ceil(np.log2(vals))
    noisy_image = np.random.poisson(image * vals) / float(vals)
    return noisy_image

def prepare_gan_data(img_dir, file_type, label_dirs, target_img_dir, target_label_dirs, lx, ly, dataset_size, gaussian, rot_degree, data_aug=True, rot90=True, scale=1, more_noise=False):
    # all the image and labels are 2D
    image_files = sorted(fileUtils.findAllFile(img_dir, fileUtils.get_extensions_by_type(file_type)))
    label_files = [sorted(fileUtils.findAllFile(label_dir, fileUtils.get_extensions_by_type('img'))) for label_dir in label_dirs]
    os.makedirs(target_img_dir,exist_ok=True)
    for target_label_dir in target_label_dirs:
        os.makedirs(target_label_dir, exist_ok=True)
    cnt = dataset_size/ len(image_files)
    for i in range(len(image_files)):
        image_file = image_files[i]
        temp_image = dataUtils.flatten_channels(dataUtils.read_file(image_file, file_type))
        x,y = temp_image.shape

        scale_x = int(x*scale)
        scale_y = int(y*scale)
        # normalized to [0,1]
        image_stacks = np.zeros((scale_x,scale_y,len(label_dirs)+1))
        temp_image = cv2.resize(temp_image, (scale_y, scale_x))
        temp_image = (temp_image-temp_image.min())/temp_image.ptp()

        image_stacks[:,:,0] = temp_image
        for j in range(len(label_dirs)):
            try:
                temp_defect_image = cv2.resize(dataUtils.flatten_channels(dataUtils.read_file(label_files[j][i], 'img')), (scale_y, scale_x))
            except:
                temp_defect_image = np.zeros((scale_x,scale_y))
            image_stacks[:,:,j+1] = temp_defect_image

        # data aug
        if data_aug:
            image_stacks = DataAug.rorate90(image_stacks)
            image_stacks = DataAug.add_horizental_shear_on_stack(image_stacks, (0.01,0.01))
            image_stacks = DataAug.add_contraction_on_stack(image_stacks,(0.01,0.01))
            image_stacks = DataAug.add_jitter_on_stack(image_stacks,0.5)
        # if rot_degree > 0:
        #     image_stacks = DataAug.rorate(image_stacks, rot_degree)        
        # image_stacks = DataAug.crop(image_stacks, 2 ** math.floor(math.log2(image_stacks.shape[0])), 2 ** math.floor(math.log2(image_stacks.shape[1])), 10)
        if rot90:
            image_stacks = DataAug.rorate90(image_stacks)

        current_cnt = 0
        while current_cnt < cnt:      
            crop = DataAug.random_crop(DataAug.rorate(image_stacks, rot_degree), lx, ly)
            # if the crop is in the original image, the min value should be 0
            if crop.min() > -1e-4: 
                dataaug_img = crop[:,:,0].copy()
                if gaussian > 0:
                    dataaug_img = DataAug.add_gaussian_noise(dataaug_img,0,gaussian)
                if more_noise:
                    dataaug_img = random_noise(dataaug_img, mode='localvar', clip=False)
                    dataaug_img = random_noise(dataaug_img, mode='poisson', clip=False)
                    # dataaug_img = random_noise(dataaug_img, mode='speckle')
                    # dataaug_img = random_noise(dataaug_img, mode='s&p', amount=0.005, clip=False)
                    # dataaug_img = add_poisson_noise(dataaug_img)

                dataaug_img = dataUtils.normalizeAndConvert2uint8(dataaug_img)
                imageio.imwrite(target_img_dir+'{}_{}.png'.format(fileUtils.getFileNameWithoutExtension(image_file),current_cnt), dataaug_img)
                for j in range(len(label_dirs)):
                    dataaug_label = dataUtils.normalizeAndConvert2uint8(crop[:,:,j+1])
                    imageio.imwrite(target_label_dirs[j]+'{}_{}.png'.format(fileUtils.getFileNameWithoutExtension(label_files[j][i]),current_cnt), dataaug_label)
                current_cnt += 1

def split_datasaet(source_dir, tag): 
    train_target_dir = '{}/train{}'.format(source_dir, tag)
    test_target_dir = '{}/test{}'.format(source_dir, tag)
    os.makedirs(train_target_dir, exist_ok=False)
    os.makedirs(test_target_dir, exist_ok=False)
    images = [file for file in listdir(source_dir) if isfile(join(source_dir, file)) and not file.startswith('.')]

    total_cnt = len(images)
    indexs = np.arange(total_cnt) 
    np.random.shuffle(indexs)

    test_cnt = int(total_cnt*0.1)
    test_index = indexs[:test_cnt]
    for i in test_index:
        shutil.move(join(source_dir, images[i]), join(test_target_dir, images[i]))
    
    train_index = indexs[test_cnt:]
    for i in train_index:
        shutil.move(join(source_dir, images[i]), join(train_target_dir, images[i]))