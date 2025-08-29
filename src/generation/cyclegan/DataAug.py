
import random

import numpy as np
from skimage import transform


def add_jitter_on_stack(data, jitter_std):

    '''
    Add Gaussian distributed jittering to add streak-like feature to the STEM images
    '''
    x, y = data.shape[0], data.shape[1]
    if np.random.random() > 0.5:
        jitter_arr = np.int8(np.random.normal(0, jitter_std, size=(x)))
        for line_num in range(x):
            if len(data.shape) == 3:
                data[line_num,:,0] = np.roll(data[line_num,:,0], jitter_arr[line_num], axis = 0)
            else:
                data[line_num,:] = np.roll(data[line_num,:], jitter_arr[line_num], axis = 0)
    if np.random.random() > 0.5:
        jitter_arr = np.int8(np.random.normal(0, jitter_std, size=(y)))
        for column_num in range(y):
            if len(data.shape) == 3:
                data[:,column_num,0] = np.roll(data[:,column_num,0], jitter_arr[column_num], axis = 0)
            else:
                data[:,column_num] = np.roll(data[:,column_num], jitter_arr[column_num], axis = 0)
    return data

def add_gaussian_noise(data, mean, std):
    '''
    add gaussian noise in the image
    '''
    data += np.random.normal(mean,std,data.shape)
    return data

def _get_normal_distribution(param):
    '''
    Get positive/negative normal distribution from a tuple
    Imput: tuple: (mean, std)
    return: float: normal_distribution_number
    '''
    num = np.random.normal(param[0],param[1])
    pos = np.random.rand()

    if pos>0.5:
        return num
    else:
        return -num

# 水平方向错切    
def add_horizental_shear_on_stack(data, shear_rate):

    """
    Add horizental shear to simulate horizental sample draft during taking the image in STEM
    shear_rate = (shear_mean,shear_std) in guassian distribution
    single image has a linear shear, while in different images, shear rates are different
    """
    shear = _get_normal_distribution(shear_rate)
    afine_tf = transform.AffineTransform(shear = shear)
    data = transform.warp(data, inverse_map=afine_tf, cval=-2)
    return data

# 垂直方向收缩
def add_contraction_on_stack(data, contraction_rate):
    '''
    Add vertical contraction to simulate vertical sample draft during taking the image in STEM
    contraction_rate = (contraction_mean,contraction_std) in Gaussian distribution
    single image has a constant contraction rate, while in different images, contraction rate are different
    '''

    contraction = _get_normal_distribution(contraction_rate)+1
    if random.random() > 0.5:
        scale = (1,contraction)
    else:
        scale = (contraction, 1)
    afine_tf = transform.AffineTransform(scale = scale)
    data = transform.warp(data, inverse_map=afine_tf, cval=-2)

    return data

def rorate(data, rot_degree):
    defect_cnt = data.shape[2]
    if rot_degree > 0 and np.random.random() > 0.5:
        degree = 2*rot_degree*(np.random.random() - 0.5)
        for j in range(defect_cnt):
            data[:,:,j] = transform.rotate(data[:,:,j],degree,cval=-2)
    return data
  
def rorate90(data):
    defect_cnt = data.shape[2]
    degree = np.random.randint(4)
    rots = []
    for j in range(defect_cnt):
        rots.append(np.rot90(data[:,:,j], degree))
    
    return np.transpose(np.array(rots), (1, 2, 0))

def crop(data, lx, ly, rnd_shift):
    x, y, _ = data.shape
    angle = 2*np.pi*np.random.rand()
    shift_vec = rnd_shift*np.array([np.cos(angle),np.sin(angle)])
    cropped_x = min(x-lx, abs(x-lx)//2 + int(shift_vec[0]))
    cropped_y = min(y-ly, abs(y-ly)//2 + int(shift_vec[1]))
    data = data[cropped_x:cropped_x+lx,cropped_y:cropped_y+ly,:]
    return data

def random_crop(data, lx, ly):
    x = random.randint(0, data.shape[0] - lx)
    y = random.randint(0, data.shape[1] - ly)
    crop = data[x:x+lx, y:y+ly,:]
    return crop