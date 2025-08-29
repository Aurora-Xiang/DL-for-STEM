import os
from os import listdir

import imageio
import numpy as np
import tifffile
from ncempy.io import dm
from PIL import Image, ImageEnhance

from . import fileUtils


# uint8 0 - 255
def read_img(file_name):
    data = np.asarray(Image.open(file_name).convert('L'))
    return data

def read_tiff(file_name):
    # with tifffile.TiffFile(file_name) as tif:
    #     tags = tif.pages[0].tags
    #     for tag in tags.values():
    #         print(f'{tag.name}: {tag.value}')
    data = tifffile.imread(file_name)
    return data

def read_numpy(file_name):
    data = np.load(file_name)
    return data

def read_dm(file_name):
    im = dm.dmReader(file_name)
    data = im['data']
    return data

def reshape_to_3d(data):
    if len(data.shape)==2:
        lx, ly = data.shape
        data = data.reshape((lx,ly,1))
    return data

def read_file(file_name, file_type) -> np.ndarray:
    """_summary_

    read file as ndarray, and convert to 3d, float32 type

    Args:
        file_name (_type_): the file name

    Returns:
        np.ndarray: _description_
    """

    if file_type == 'tif':
        data = read_tiff(file_name)
    elif file_type == 'npy':
        data = read_numpy(file_name)
    elif file_type == 'img':
        data = read_img(file_name)
    elif file_type == 'dm':
        data = read_dm(file_name)
    else:
        print('fail to read data, unsupported type:', file_type)
    return data

def normalizeAndConvert2uint8(image):
    return (((image - image.min())/image.ptp()) * np.iinfo(np.uint8).max).astype(np.uint8) if image.ptp() != 0 else image.astype(np.uint8)

def flatten_channels(data):
    '''
    Takes an a 3D image array of length x width x num_channels and returns a 2D image
    of length x width. The channels are summed and the overall image is normed.
    '''
    if len(data.shape) == 3:
        # picks out the rgb channels from rgba
        c = min(3, data.shape[-1])
        # get average value of rgb
        data = np.dot(data[...,:c], np.ones(c))/c 
    return data

def convertDM4ToPng(source_dir, target_dir, brightness_enhance=1.0, contrast_factor=1.0):
    os.makedirs(target_dir, exist_ok=True)

    for file_path in listdir(source_dir):
        if file_path.endswith(('.dm3','.dm4')):
            im=dm.dmReader(os.path.join(source_dir,file_path))
            data=im['data'].astype(np.float32)
            data = normalizeAndConvert2uint8(data)
            if brightness_enhance != 1.0:
                image = Image.fromarray(data)
                brightness = ImageEnhance.Brightness(image)
                image_bright = brightness.enhance(brightness_enhance)  # 亮度增加倍数，如2.0表示增加2倍亮度                
                data = np.array(image_bright)
                data = normalizeAndConvert2uint8(data)
            if contrast_factor != 1.0:
                image = Image.fromarray(data)

                enhancer = ImageEnhance.Contrast(image)

                # 对比度因子 (1为原始图像，大于1增加对比度，小于1减少对比度)
                # 更改对比度并显示图像
                image_with_contrast = enhancer.enhance(contrast_factor)
                data = np.array(image_with_contrast)
                data = normalizeAndConvert2uint8(data)

            png_file = '{}.png'.format(fileUtils.getFileNameWithoutExtension(file_path))

            imageio.imwrite(target_dir + png_file,data)