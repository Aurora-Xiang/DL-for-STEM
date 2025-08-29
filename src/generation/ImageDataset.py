
import os
import sys

import cv2
import numpy as np
import tensorflow as tf

basedir = os.path.dirname(os.path.dirname(__file__))

sys.path.append(basedir)

from utils import dataUtils, fileUtils
from cyclegan import DataAug

class ImageDataset(object):
    def __init__(self, name, file_type, path, input_x = 0, input_y = 0, ident = '', dataaug=False):

        # check if path exist
        if not os.path.exists(path):
            print('path {} not found'.format(path))
            return
        self.name = name
        self.path = path
        self.ident = ident if ident != '' else name
        self.file_type = file_type
        self.image_files = []
        self.input_x = input_x
        self.input_y = input_y
        self.dataaug = dataaug
        if os.path.isdir(path):
            self.image_files = fileUtils.findAllFile(path, fileUtils.get_extensions_by_type(file_type))
        elif os.path.isfile(path):
            self.image_files = [path]
        
        print('load dataset `{}` successfully. {} images are loaded from {}.\n.'.format(name, len(self.image_files), path))
    
    def __reshape_to_3d(self, data):
        if len(data.shape)==2:
            lx, ly = data.shape
            data = data.reshape((lx,ly,1))
        return data
  
    def __read_file(self, file_name) -> np.ndarray:
        """_summary_

        read file as ndarray, and convert to 3d, float32 type

        Args:
            file_name (_type_): the file name

        Returns:
            np.ndarray: _description_
        """

        data = dataUtils.read_file(file_name, self.file_type)
        if self.input_x != 0 and self.input_y != 0:
            data = cv2.resize(data, (self.input_x, self.input_y))
        data = data.astype(np.float32)
        data = (data-data.min())/data.ptp()

        if self.dataaug:
            #data = DataAug.add_horizental_shear_on_stack(data, (0.01,0.01))
            #data = DataAug.add_contraction_on_stack(data,(0.01,0.01))
            data = DataAug.add_jitter_on_stack(data,0.5)
            data = DataAug.add_gaussian_noise(data,0,0.05)
        data = dataUtils.normalizeAndConvert2uint8(data)
        data = data.astype(np.float32)
        data = self.__reshape_to_3d(data)
        return data
    
    def data_len(self):
        return len(self.image_files)
    
    def find_min_max_vals(self):
        data = self.__read_file(self.image_files[0])
        np_dtype = data.dtype
        if np.issubdtype(np_dtype, np.integer):
            typeinfo = np.iinfo(np_dtype)
        else:
            typeinfo = np.finfo(np_dtype)
        num_channels = data.shape[2]

        min_v = num_channels*[typeinfo.max]
        max_v = num_channels*[typeinfo.min]
        for image_file in self.image_files:
            data = self.__read_file(image_file)
            for i in range(num_channels):
                min_v[i] = min(min_v[i], data[:,:,i].min())
                max_v[i] = max(max_v[i], data[:,:,i].max())

        return min_v, max_v
    
    def check_normalized(self):
        min_v, max_v = self.find_min_max_vals()
        for image_file in self.image_files:
            data = self.__read_file(image_file)
            for i in range(len(min_v)):
                if data[:,:,i].min() > min_v[i] or data[:,:,i].max() < max_v[i]:
                    return False
        return True
    
    def show_example(self, save_dir, idx = -1, bar=-1):
        idx = np.random.randint(self.data_len()) if idx == -1 else idx

        image_file = self.image_files[idx]
        file_name = fileUtils.getFileNameWithoutExtension(image_file)
        image = self.__read_file(image_file)
        return image

        """ fft_image = get_logf2(image.reshape(1, image.shape[0],image.shape[1]))[0].numpy().reshape(image.shape)
        fft_array = (fft_image - fft_image.min()) / fft_image.ptp() * np.iinfo(np.uint8).max
        fft_array = fft_array.astype(np.uint8)
        imageio.imwrite('{}/sample_fft_image_{}.jpg'.format(save_dir, file_name), fft_array.T)


        #img = image.copy()
        #img[image <= bar ] = 1
        #img[image > bar] = -1
        #imageio.imwrite('{}/image_{}.jpg'.format(save_dir, bar), img)

        im = Image.fromarray(image)
        #plt.imsave('{}/image_{}.png'.format(save_dir, bar),im)
        norm = (image - image.min())/image.ptp()
        im = Image.fromarray(norm)
        plt.imsave('{}/norm.png'.format(save_dir),im)
        std = (image - np.mean(image))/np.std(image)
        im = Image.fromarray(std)
        plt.imsave('{}/std.png'.format(save_dir),im) """
    
    def __load_image(self, file_name, jitter = False):
        arr = self.__read_file(file_name)
        if jitter:
            arr = tf.image.random_flip_left_right(arr)
            arr = np.rot90(arr, np.random.randint(4))
        arr = 2*(( arr - arr.min())/arr.ptp() - .5)

        return arr
    
    def get_data(self) -> list:
        """_summary_
        get the image data as list of ndarray

        Returns:
            list: _description_
        """
        return [self.__read_file(file_name) for file_name in self.image_files]
    
    def get_data_by_name(self, file_name):
        return self.__read_file(file_name)
    
    def load_train_data(self, start, batch_size):
        if start == 0:
            np.random.shuffle(self.image_files)
        file_list = self.image_files[start:start+batch_size]
        loaded_data = [self.__load_image(file_name) for file_name in file_list]
        return loaded_data
    
    def get_sample_data(self, idx=-1):
        idx = np.random.randint(self.data_len()) if idx == -1 else idx

        return self.__load_image(self.image_files[idx])

        
            

# sample
#sim_dataset = ImageDataset('sim', 'tif', '/mnt/vepfs/users/yanhui/code/defect_identification/stem-learning/data/MoS2/sim/dataset_1/tiff_rot/')
#ganned_dataset = ImageDataset('ganned', 'tif','/mnt/vepfs/users/yanhui/code/defect_identification/stem-learning/data/MoS2/sim/dataset_1/ganned_it4_lr_0.0002_random_crop_rot_sim_MODEL_unet_ident_gen_fftshift_10_SIM_pristine_gaussian_0_EXP_MoS2_unify_pixel_size')

#sim_dataset.show_example('./')