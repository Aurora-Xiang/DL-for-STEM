import math

import cv2
import hyperspy.api as hs
import imageio as io
import numpy as np
import skimage
from atomap.atom_finding_refining import (_remove_too_close_atoms,
                                          do_pca_on_signal)
from skimage.feature import peak_local_max

from . import dataUtils

DEFAULT_RESIZE_MODE = cv2.INTER_LANCZOS4 
DEFAULT_ROTATE_BORDER =  cv2.BORDER_CONSTANT # cv2.BORDER_WRAP 
# [BORDER_CONSTANT, BORDER_REPLICATE, BORDER_REFLECT, BORDER_WRAP, BORDER_REFLECT_101, BORDER_TRANSPARENT, BORDER_REFLECT101, BORDER_DEFAULT, BORDER_ISOLATED]
DEFAULT_PADDING_MODE = 0 #'wrap' 
# int(常数padding) or [edge, linear_ramp, maximum, mean, median, minimum, reflect, symmetric, wrap, empty]

def get_atom_positions_modi(
    signal,
    separation=5,
    threshold_rel=0.02,
    pca=True,
    gauss=True,
    remove_too_close_atoms=True,
):
    """
    modified atom position finding function [atomap.atom_finding_refining.get_atom_positions], to detect edge atom and remove outliers.
    """
    if separation < 1:
        raise ValueError("Separation can not be smaller than 1")
    sig_dims = len(signal.data.shape)
    if sig_dims != 2:
        raise ValueError("signal must have 2 dimensions, not {0}".format(sig_dims))
    if pca:
        signal = do_pca_on_signal(signal, pca_components=25)

    image_data = signal.data
    # 高斯削弱噪声
    if gauss:
        image_data = skimage.filters.gaussian(image_data)
    if image_data.dtype is np.dtype("float16"):
        image_data = image_data.astype("float32")
    if image_data.dtype is np.dtype("int8"):
        image_data = image_data.astype("int32")
    if image_data.dtype is np.dtype("int16"):
        image_data = image_data.astype("int32")

    temp_positions = peak_local_max(
        image=image_data,
        min_distance=int(separation),
        threshold_rel=threshold_rel,
        # 移除边界范围
        exclude_border=separation//4
    )

    # The X- and Y-axes are switched in HyperSpy compared to NumPy
    # so we need to flip them here
    atom_positions = np.fliplr(temp_positions)
    if remove_too_close_atoms:
        atom_positions = _remove_too_close_atoms(atom_positions, int(separation) / 2)
    return atom_positions

def get_mask_mean(img, mask):
    # 将图像和掩模相乘，以得到多边形区域内的像素
    masked_image = cv2.bitwise_and(img, mask)

    # 计算多边形区域内的平均值
    average = cv2.mean(masked_image, mask=mask)
    return average

def load_img_as_hyperspy(file_path, type, scale):
    if type == 'img':
        # Read the PNG image using scikit-image
        image = io.imread(file_path)
        image = dataUtils.flatten_channels(image)

        # Convert the image to a HyperSpy signal
        # image = skimage.filter.gaussian(image, sigma=2)
        img = hs.signals.Signal2D(image)
        img.axes_manager[0].scale = scale
    else:
        img = hs.load(file_path)
    return img

def find_third_vertex(A, B):
    x1, y1 = A.pixel_x, A.pixel_y
    x2, y2 = B.pixel_x, B.pixel_y
    d = math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2)  # 计算AB之间的距离
    h = d * math.sqrt(3) / 2  # 计算等边三角形的高

    # 中点坐标
    mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2

    # 计算向量AB
    vec_x, vec_y = x1 - x2, y1 - y2

    # 计算垂直于AB的单位向量
    unit_vec_x, unit_vec_y = -vec_y / d, vec_x / d

    # 计算C1和C2的坐标
        
    c_up = [mid_x + h * unit_vec_x, mid_y + h * unit_vec_y]
    c_down = [mid_x - h * unit_vec_x, mid_y - h * unit_vec_y]
    return c_up, c_down

def get_feature_separation(scale):
    const_v = 0.13
    return int(const_v/scale)

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def get_match_point(x, y, box):
    selected = 0
    for i in range(1,4):
        if distance((x,y),box[selected]) > distance((x,y),box[i]):
            selected = i
    return box[selected]

def get_rotated_point(point, rotation_matrix):
    # 将点转换为齐次坐标
    homogeneous_point = np.array([point[0], point[1], 1], dtype=np.float32)

    # 将旋转矩阵乘以原始点的齐次坐标
    rotated_point = np.matmul(rotation_matrix, homogeneous_point)

    # 将结果转换回笛卡尔坐标
    rotated_point = (int(rotated_point[0]), int(rotated_point[1]))

    return rotated_point

def get_crop_size(side_len, type='4square'):
    # return h, w
    w = side_len* math.sqrt(3)
    if type == '4square':
        len = int(2*w)
        return len, len
    elif type == 'square':
        len = int(w)
        return len, len
    elif type == 'cell':
        return int(side_len), int(w)
    elif type == 'fixed':
        return 256, 256
    else:
        raise Exception('unsupported')
        return None, None

def plot_atom_pos(img_png_np, atom_positions, metadata_dir, file_name):
    img = cv2.cvtColor(img_png_np, cv2.COLOR_GRAY2BGR)

    for i in range(atom_positions.shape[0]):
        cv2.circle(img, (atom_positions[i,0],atom_positions[i,1]), 1, (255,0,0), -1)

    io.imwrite("{}/atom_pos_raw_{}.png".format(metadata_dir,file_name), img)

def plot_sublattice_directions(zones_axis_average_distances, selected, metadata_dir, file_name):
    base = 100
    zero_np = np.zeros((200,200,3), dtype=np.uint8)
    for i in range(len(zones_axis_average_distances)):
        if i == selected:
            color = (255,0,0)
        else:
            color = (0,255,0)
        cv2.arrowedLine(zero_np, (base, base), (int(zones_axis_average_distances[i][0]+base), int(zones_axis_average_distances[i][1]+base)), color, 1)

    io.imwrite("{}/direction_{}.png".format(metadata_dir, file_name), zero_np)

def rotate_image(img, angle_rad, borderMode=DEFAULT_ROTATE_BORDER):
    angle = np.degrees(angle_rad)
    height, width = img.shape[:2]
    center = (width / 2, height / 2)
    scale = 1.0
    """
    M矩阵
    [
    cosA -sinA (1-cosA)*centerX+sinA*centerY
    sinA cosA  -sinA*centerX+(1-cosA)*centerY
    ]
    """
    rotation_matrix = cv2.getRotationMatrix2D(center, angle, scale)
    # 2.2 新的宽高，radians(angle) 把角度转为弧度 sin(弧度)
    new_H = int(width * math.fabs(math.sin(angle_rad)) + height * math.fabs(math.cos(angle_rad)))
    new_W = int(height * math.fabs(math.sin(angle_rad)) + width * math.fabs(math.cos(angle_rad)))
    # 2.3 平移
    rotation_matrix[0, 2] += (new_W - width) / 2
    rotation_matrix[1, 2] += (new_H - height) / 2
    rotated_img = cv2.warpAffine(img, rotation_matrix, (new_W, new_H), borderMode=borderMode, borderValue=0, flags=DEFAULT_RESIZE_MODE)

    return rotated_img, rotation_matrix

def padding_crop(img, h1, h2, w1, w2, padding_mode=DEFAULT_PADDING_MODE):
    hs, ws = img.shape[0], img.shape[1]
    cropped = img[max(0, h1):min(hs, h2), max(0, w1):min(ws, w2)]
    if isinstance(padding_mode, int):
        cropped = np.pad(cropped,
                        ((max(0, -h1), max(0, h2 - hs)),
                        (max(0, -w1), max(0, w2 - ws))), 'constant', constant_values=padding_mode)
    elif isinstance(padding_mode, str):
        cropped = np.pad(cropped,
                        ((max(0, -h1), max(0, h2 - hs)),
                        (max(0, -w1), max(0, w2 - ws))), padding_mode)
    return cropped

def remove_crop_padding(cut_shape, original_shape, h1, h2, w1, w2):
    hs, ws = original_shape[0], original_shape[1]
    cut_boundary = [max(0, -h1), cut_shape[0]-max(0, h2 - hs), 
                        max(0, -w1), cut_shape[1]-max(0, w2 - ws)]
    original_img_boundary = [max(0, h1), min(hs, h2), max(0, w1), min(ws, w2)]
    return cut_boundary, original_img_boundary

def remove_rotate_padding(img, original_shape):
    x = img.shape[1]/2 - original_shape[1]/2
    y = img.shape[0]/2 - original_shape[0]/2
    img = img[int(y):int(y+original_shape[0]), int(x):int(x+original_shape[1])]
    return img

def is_valid_point(x, y, image_shape):
    if x >= 0 and x <= image_shape[1]-1 and y >=0 and y <= image_shape[0] - 1:
        return True
    return False

def is_missed_subcell(cell, image_shape):
    if is_valid_point(cell.next_x, cell.next_y, image_shape) == False and is_valid_point(cell.next_subcell_x, cell.next_subcell_y, image_shape):
        return True
    return False

