import logging
import math
import os
import shutil
import sys
from os import listdir, makedirs
from os.path import exists, isdir, join

import cv2
import numpy as np
import scipy

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
from utils import dataUtils


def standardize(img):
    return ((img - np.mean(img))/np.std(img)).astype(np.float32)

def create_label(labels, tol=1.e-5):
    '''
    creates a 2 dimensional array of integers ranging from 0 to len(label_files)
    label_files is an array of file names for different labels of the same input image

    normalize the label to [0,1] and set the pixel > tol to 1
    '''
    nx, ny = labels[0].shape
    num_classes = len(labels) + 1
    label_data = np.zeros((nx, ny, num_classes)).astype(int)
    
    for i, img in enumerate(labels):
        img   = (img - np.min(img))/np.ptp(img) if np.ptp(img) != 0 else img
        label_data[:,:,i+1] = ((img > tol).astype(int))

    label_data[:,:,0] = (np.sum(label_data[:,:,1:], axis=2) == 0).astype(int)
    return label_data

def create_label_from_files(label_file_list, tol=1.e-5, default_shape=None):
    '''
    creates a 2 dimensional array of integers ranging from 0 to len(label_files)
    label_files is an array of file names for different labels of the same input image

    normalize the label to [0,1] and set the pixel > tol to 1
    '''
    if exists(label_file_list[0]):
        default_shape = dataUtils.read_img(label_file_list[0]).shape
    labels = [dataUtils.read_img(label_file) if exists(label_file) else np.zeros(default_shape) for label_file in label_file_list ]
    return create_label(labels, tol)

def _list_dirs(base_dir):
    return [f for f in listdir(base_dir) if isdir(join(base_dir,f))]

def split_dataset(source_dir, target_dir):
    sub_dirs = _list_dirs(source_dir)
    images = sorted([item for item in listdir(join(source_dir,sub_dirs[0])) if item.endswith('.png')])
    total_cnt = len(images)
    indexs = np.arange(total_cnt) 
    np.random.shuffle(indexs)

    train_ratio = 0.8
    val_ratio = 0.15
    test_ratio = 0.05


    # 计算训练、测试和验证集的大小
    train_size = int(total_cnt * train_ratio)
    val_size = int(total_cnt * val_ratio)
    test_size = total_cnt - train_size - val_size

    train_index = indexs[:train_size]
    val_index = indexs[train_size:train_size+val_size]
    test_index = indexs[-test_size:]
    for sub_dir in sub_dirs:
        imgs = sorted([item for item in listdir(join(source_dir,sub_dir)) if item.endswith('.png')])
        target_sub_dir = join(target_dir,'train', sub_dir)
        makedirs(target_sub_dir, exist_ok=True)
        for i in train_index:
            shutil.copyfile(join(source_dir,sub_dir, imgs[i]), join(target_sub_dir, imgs[i]))
        target_sub_dir = join(target_dir,'val', sub_dir)
        makedirs(target_sub_dir, exist_ok=True)
        for i in val_index:
            shutil.copyfile(join(source_dir,sub_dir, imgs[i]), join(target_sub_dir, imgs[i]))
        target_sub_dir = join(target_dir,'test', sub_dir)
        makedirs(target_sub_dir, exist_ok=True)
        for i in test_index:
            shutil.copyfile(join(source_dir,sub_dir, imgs[i]), join(target_sub_dir, imgs[i]))


def merge_dataset(source_dirs, prefixs, target_dir, select_cnt):
    for i, source_dir in enumerate(source_dirs):
        sub_dirs = _list_dirs(source_dir)
        total_cnt = len([item for item in listdir(join(source_dir,sub_dirs[0])) if item.endswith('.png')])
        indexs = np.arange(total_cnt) 
        np.random.shuffle(indexs)
        indexs = indexs[:select_cnt]
        for sub_dir in sub_dirs:
            images = sorted([item for item in listdir(join(source_dir,sub_dir)) if item.endswith('.png')])
            if sub_dir.startswith('it'):
                target_sub_dir_name = 'img'
            else:
                target_sub_dir_name = sub_dir
            target_sub_dir = join(target_dir, target_sub_dir_name)
            makedirs(target_sub_dir, exist_ok=True)
            for image_idx in indexs:
                shutil.copyfile(join(source_dir,sub_dir, images[image_idx]), join(target_sub_dir, prefixs[i]+'_'+images[image_idx]))

# return list of connected regions, each connected region is a list of coordinates
def find_connected_regions(image, label_value):  
    img = image == label_value
    img = np.array(img, dtype='uint8')
    retval, labels, stats, centroids = cv2.connectedComponentsWithStats(img)
    # retval 连通区域的数量
    # labels是一个与image一样大小的矩形（labels.shape = image.shape），其中每一个连通区域会有一个唯一标识，标识从0开始。
    bkg_index = scipy.stats.mode(labels.reshape(-1), keepdims=True)[0][0] # 黑色背景也是一个连通区域，用求众数的方法找到其标号
    regions = []
    for i in range(retval):
        if i == bkg_index:
            continue
        coordinates = np.argwhere(labels == i)
        coordinates = list(map(tuple, coordinates))
        regions.append(coordinates)
        
    return regions

# 将识别出的缺陷预测区域拟合为圆
def fit_circle(region):
    points = np.array(region)
    # 圆心为区域内点坐标的均值
    x, y = np.mean(points, axis=0)
    center = np.array([x, y])
    # 半径为各点到圆心距离的最大值
    radius = np.max(np.linalg.norm(points - center, axis=1))+1
    return center, radius

# 判断两个代表缺陷区域的圆是否重合。标准：圆心间距是否小于二倍半径
def circles_overlap(c1, c2, radius):
    distance = math.sqrt((c1[0] - c2[0]) ** 2 + (c1[1] - c2[1]) ** 2)
    return distance <= 2*radius

# 将重合的两个圆合并为一个。将旧数组中的圆转移至新数组中，边转移边判断与合并重合的圆
def merge_overlapping_circles(centers, radius):
    new_centers = []

    # 遍历旧数组中每一个圆，与新数组中的圆判断是否重合
    for i in range(len(centers)):
        changed = False
        for j in range(len(new_centers)):
            # 若有重合，取两圆心连线中点为新圆心覆盖新数组中重叠的圆
            if circles_overlap(centers[i], new_centers[j], radius):
                new_centers[j][0] = (centers[i][0] + new_centers[j][0]) / 2
                new_centers[j][1] = (centers[i][1] + new_centers[j][1]) / 2
                changed = True
                break
            # 若无重合，将旧数组中的圆直接加入新数组中
        if not changed:
            new_centers.append(centers[i])

    return new_centers

#根据标注/模型预测结果图像生成缺陷圆心坐标列表,
def find_center_list_by_maskvalue(image, label_value, probability, specified_radius = 0, sthresh = 0.2):
    # 获取预测结果图像中的缺陷预测区域
    regions = find_connected_regions(image, label_value)

    # 没有给定半径，需要计算。
    if specified_radius == 0:  
        circles = [fit_circle(region) for region in regions if len(region)]
        # 计算识别出来的圆的计算平均半径
        radius_list = []
        for circle in circles:
            radius_list.append(int(circle[1]))
        radius = int(sum(radius_list)/len(radius_list))+1 if len(radius_list) > 0 else 0
    else:
        radius = specified_radius
    # 将小于一定阈值的区域(sthresh*表征缺陷区域圆面积)视为噪声并过滤。
    circles = [fit_circle(region) for region in regions if len(region) > sthresh * math.pi * radius ** 2]

    # 过滤掉小区域后，重新计算半径
    if specified_radius == 0:  
        # 计算识别出来的圆的计算平均半径
        radius_list = []
        for circle in circles:
            radius_list.append(int(circle[1]))
        radius = int(sum(radius_list)/len(radius_list))+1 if len(radius_list) > 0 else 0

    centers = [circle[0] for circle in circles]
    centers = merge_overlapping_circles(centers, radius)

    filtered_centers = []

    for center in centers:
        # cv2.circle(mask, (int(circle[0][1]), int(circle[0][0])), avg_radius, 255, 1)
        if (probability is not None) and np.argmax(get_confidence(center, radius, probability)) == 0:
            pass
        else:
            filtered_centers.append(center)

    # 返回圆心列表与半径
    return filtered_centers, radius

# 计算边界框
def calc_bound(center, radius, lx, ly):
    xmin = int(center[0] - radius)
    ymin = int(center[1] - radius)
    xmax = int(center[0] + radius)
    ymax = int(center[1] + radius)

    xmin = max(0, xmin)
    xmax = min(lx, xmax + 1)
    ymin = max(0, ymin)
    ymax = min(ly, ymax + 1)
    return xmin, ymin, xmax, ymax

def get_confidence(center ,radius, probability):
    lx, ly, cls = probability.shape
    radius = int(radius /3 *2)
    xmin, ymin, xmax, ymax = calc_bound(center, radius, lx, ly)

    confidence = np.mean(probability[xmin:xmax, ymin:ymax, :], axis=(0, 1))
    return confidence

def format_centers(centers):
    new_centers = [(int(center[0]), int(center[1])) for center in centers]
    return new_centers
# 利用以上编写的函数，根据标注/模型预测结果图像生成缺陷圆心坐标列表、缺陷圆半径以及各个缺陷判断结果的置信度
'''
1. 找连通区域, 用圆拟合找到的每个连通区域, 过滤掉小面积的区域
2. 合并圆
3. 对于多种label圆重叠的情况, 认为其属于圆内面积大的label? 面积 or 概率
4. 将与边界距离小于一定阈值(bdy)的缺陷视为噪声进行过滤
5. 计算置信度
'''
def get_center_lists(mask_img, n_classes, imgtype='label', radius = 0, probability = None, sthresh=0.2, bdy_coef=0.8):
    confidence_list = []
    centers_list = []

    if imgtype == 'label':
        for i in range(1, n_classes): 
            centers, radius_n = find_center_list_by_maskvalue(mask_img, i, probability, sthresh = sthresh)
            radius = max(radius_n,radius)
            centers_list.append(format_centers(centers))
        logging.debug('the radius calculated from label: ', radius)
    # eval
    else:
        cal_radius_max = 0
        centers_merged = []
        for i in range(1, n_classes): 
            centers, cal_radius = find_center_list_by_maskvalue(mask_img, i, probability, radius, sthresh)
            centers_merged.extend(centers)

            cal_radius_max = max(cal_radius_max, cal_radius)
            if radius == 0:
                radius = cal_radius_max

        # 针对被识别成两种或多种缺陷的像素同时存在的缺陷区域进行重新分配，认为其属于区域内像素数较多的缺陷类型
        logging.debug("Before reassign: ", len(centers_merged) )
        centers_merged = merge_overlapping_circles(centers_merged, radius)
        logging.debug("After reassign:", len(centers_merged))
    
        # 将与边界距离小于一定阈值(bdy)的缺陷视为噪声进行过滤
        cen_list = []
        lx, ly = np.shape(mask_img)
        bdy = (bdy_coef - 0.5) * radius

        logging.debug("Before remove: ", len(centers_merged) )
        centers_merged = [center for center in centers_merged if (center[0] - bdy >= 0 and center[0] + bdy < lx and center[1] - bdy >= 0 and center[1] + bdy < ly)]
        logging.debug("After remove: ", len(centers_merged) )

        centers_merged = format_centers(centers_merged)
        for i in range(1, n_classes): 
            centers_list.append([])
        # 计算置信度。对缺陷区域内所有值非零的像素，分别计算像素各种识别结果的置信度的平均值，作为缺陷区域的置信度。
        if probability is not None:
            for i in range(1, n_classes): 
                confidence_list.append([])
            for center in centers_merged:
                probs = get_confidence(center, radius, probability)
                center_cls = np.argmax(probs) - 1
                if (center_cls > 0) or (center_cls == 0 and ((probs[1] + sum(probs[2:])*2) > 0.85)):
                    centers_list[center_cls].append(center)
                    confidence_list[center_cls].append(list(probs[1:]))
                else:
                    logging.debug('delete',center, probs)
        else:
            pass
    # 返回圆心列表、半径与置信度
    return centers_list, radius, confidence_list