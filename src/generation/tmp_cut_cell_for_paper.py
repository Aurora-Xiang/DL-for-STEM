
# pip install atomap
import os
import random
import shutil
import sys
from os import listdir
from os.path import isfile, join

import atomap.api as am
import cv2
import hyperspy.api as hs
import imageio
import numpy as np
from skimage import color, io

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
import math

from utils import dataUtils, fileUtils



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

def get_mean(img, mask):
    # 将图像和掩模相乘，以得到多边形区域内的像素
    masked_image = cv2.bitwise_and(img, mask)

    # 计算多边形区域内的平均值
    average = cv2.mean(masked_image, mask=mask)
    return average

def get_feature_separation(scale):
    const_v = 0.13
    return int(const_v/scale)

def plot_atom_pos(img_png_np, atom_positions, metadata_dir, file_name):
    img = cv2.cvtColor(img_png_np, cv2.COLOR_GRAY2BGR)

    for i in range(atom_positions.shape[0]):
        cv2.circle(img, (atom_positions[i,0],atom_positions[i,1]), 1, (255,0,0), -1)

    imageio.imwrite("{}/atom_pos_raw_{}.png".format(metadata_dir,file_name), img)

def plot_sublattice_directions(zones_axis_average_distances, selected, metadata_dir, file_name):
    base = 100
    zero_np = np.zeros((200,200,3), dtype=np.uint8)
    for i in range(len(zones_axis_average_distances)):
        if i == selected:
            color = (255,0,0)
        else:
            color = (0,255,0)
        cv2.arrowedLine(zero_np, (base, base), (int(zones_axis_average_distances[i][0]+base), int(zones_axis_average_distances[i][1]+base)), color, 1)

    imageio.imwrite("{}/direction_{}.png".format(metadata_dir, file_name), zero_np)

def get_triangle_direction(atom_plane_list, img_png_np, vis, metadata_dir, file_name):

    # 创建一个与输入图像相同大小的全零图像
    mask_up = np.zeros(img_png_np.shape, dtype=np.uint8)
    mask_down = np.zeros(img_png_np.shape, dtype=np.uint8)

    for atom_plane in atom_plane_list:
        if (abs(atom_plane.zone_vector[0]) > abs(atom_plane.zone_vector[1])):
            if atom_plane.zone_vector[0] > 0:
                start_v = min(atom_plane.x_position)
            else:
                start_v = max(atom_plane.x_position)
            start_index = atom_plane.x_position.index(start_v)
        else:
            if atom_plane.zone_vector[1] > 0:
                start_v = min(atom_plane.y_position)
            else:
                start_v = max(atom_plane.y_position)
            start_index = atom_plane.y_position.index(start_v)
        atom_plane.sort_atoms_by_distance_to_point(atom_plane.atom_list[start_index].get_pixel_position())

        for i in range(len(atom_plane.atom_list)-1):
            A = atom_plane.atom_list[i]
            B = atom_plane.atom_list[i+1]
            c_up, c_down = find_third_vertex(A,B)
            triangle_up = np.array([[A.pixel_x, A.pixel_y],[B.pixel_x, B.pixel_y], c_up], dtype=np.int32)
            triangle_down = np.array([[A.pixel_x, A.pixel_y],[B.pixel_x, B.pixel_y], c_down], dtype=np.int32)

            cv2.fillPoly(mask_up, [triangle_up], (255, 255, 255))
            cv2.fillPoly(mask_down, [triangle_down], (255, 255, 255))
    if vis:
        imageio.imwrite("{}/triangle_up_{}.png".format(metadata_dir, file_name), mask_up)
        imageio.imwrite("{}/triangle_down_{}.png".format(metadata_dir, file_name), mask_down)

    is_up = get_mean(img_png_np, mask_up) < get_mean(img_png_np, mask_down)
    return is_up

def rotate_image(image, angle_rad, borderValue=0):
    angle = np.degrees(angle_rad)
    height, width = image.shape[:2]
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
    rotated_img  = cv2.warpAffine(image, rotation_matrix, (new_W, new_H), borderValue=borderValue)
    return rotated_img, rotation_matrix

def get_match_point(x,y, box):
    selected = 0
    for i in range(1,4):
        if distance((x,y),box[selected]) > distance((x,y),box[i]):
            selected = i
    return box[selected]

def get_cell_box(xg, yg, a, angle_rad):

    """
     r1    x1   r4
      ___________
      |   / \   |
      |  /   \  |
    x2| /_____\ | x4
      | \     / |
      |  \   /  |
    r2|___\_/___| r3
          x3 

    r1 + r2 = 2 * x2
    r1 - r2 = x1 - x3
    """
    
    # 计算等边三角形的高
    h = a * math.sqrt(3) / 2
    # 计算三个顶点到重心的距离
    d = 2*h / 3
    
    # 计算三个顶点的坐标
    x1 = xg + d * math.cos(angle_rad)
    y1 = yg + d * math.sin(angle_rad)
    
    x3 = xg - 2 * d * math.cos(angle_rad)
    y3 = yg - 2 * d * math.sin(angle_rad)
    angle_rad_2 = angle_rad + math.radians(120)
    x2 = xg + d * math.cos(angle_rad_2)
    y2 = yg + d * math.sin(angle_rad_2)
    
    angle_rad_3 = angle_rad_2 + math.radians(120)
    x4 = xg + d * math.cos(angle_rad_3)
    y4 = yg + d * math.sin(angle_rad_3)

    r_x1 = (2 * x2 + x1 - x3) / 2
    r_y1 = (2 * y2 + y1 - y3) / 2
    r_x2 = 2 * x2 - r_x1
    r_y2 = 2 * y2 - r_y1
    r_x3 = 2 * x3 - r_x2
    r_y3 = 2 * y3 - r_y2
    r_x4 = 2 * x4 - r_x3
    r_y4 = 2 * y4 - r_y3

    rect_points = np.array([(r_x1, r_y1), (r_x2, r_y2), (r_x3, r_y3), (r_x4,r_y4)],dtype=np.int32)
    rect = cv2.minAreaRect(rect_points)
    #print('width', , 'height', int(rect[1][1]))

    # the order of the box points: bottom left, top left, top right, bottom right
    box = cv2.boxPoints(rect)
    box = np.int0(box)
    ordered_box = np.array([get_match_point(r_x1, r_y1, box), get_match_point(r_x2, r_y2, box), get_match_point(r_x3, r_y3, box), get_match_point(r_x4, r_y4, box)])
    return ordered_box, np.array([(x1, y1), (x2, y2), (x3, y3), (x4,y4)],dtype=np.int32),

def distance(p1, p2):
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)

def get_rotated_point(point, rotation_matrix):
    # 将点转换为齐次坐标
    homogeneous_point = np.array([point[0], point[1], 1], dtype=np.float32)

    # 将旋转矩阵乘以原始点的齐次坐标
    rotated_point = np.matmul(rotation_matrix, homogeneous_point)

    # 将结果转换回笛卡尔坐标
    rotated_point = (int(rotated_point[0]), int(rotated_point[1]))

    return rotated_point

def crop_cell(box, rotated_image, rotation_matrix):

    # cal_angle_rad = np.arctan2(box[3][1] - box[2][1], box[3][0] - box[2][0])
    # cal_angle = np.degrees(cal_angle_rad)
    height = int(distance(box[0], box[3]))
    width = int(distance(box[0], box[1]))
    
    # print(cal_angle)

    point_x = int((box[0][0]+box[2][0]) / 2)
    point_y = int((box[0][1]+box[2][1]) / 2)
    rotated_point = get_rotated_point((point_x, point_y), rotation_matrix)
    # single cell
    h1 = rotated_point[1] - height // 2
    h2 = rotated_point[1] + height // 2
    w1 = rotated_point[0] - width // 2
    w2 = rotated_point[0] + width // 2

    # # square cell
    # h1 = rotated_point[1] - width // 2
    # h2 = rotated_point[1] + width // 2
    # w1 = rotated_point[0] - width // 2
    # w2 = rotated_point[0] + width // 2

    # 4 * square cell
    # h1 = rotated_point[1] - width
    # h2 = rotated_point[1] + width
    # w1 = rotated_point[0] - width
    # w2 = rotated_point[0] + width
    
    #print(box)
    #print(rotated_point)
    #print(height,width)
    if (h1 < 0) or (h2 >= rotated_image.shape[0]) or (w1 < 0) or (w2 >= rotated_image.shape[1]):
        return None, None
    
    cropped_image = rotated_image[h1:h2, w1:w2]

    rotated_box = np.array([(w1, h1), (w2, h1), (w2, h2), (w1,h2)],dtype=np.int32)

    return cropped_image, rotated_box

def get_direction_and_length(zone_axis, atom_plane_list, img_png_np, vis=False, metadata_dir='', file_name=''):
    is_up = get_triangle_direction(atom_plane_list, img_png_np, vis, metadata_dir, file_name)

    angle_rad = math.atan2(zone_axis[1], zone_axis[0]) 
    if is_up:
        angle_rad_dark = angle_rad+math.pi/2
    else:
        angle_rad_dark = angle_rad-math.pi/2
    side_len = math.sqrt(zone_axis[0] ** 2 + zone_axis[1] ** 2)  # 计算AB之间的距离
    return angle_rad_dark, side_len

def crop_cell_by_atoms(rotated_img, rotation_matrix, img, atom_plane_list, angle_rad, side_len, cropped_data_dir, vis, metadata_dir, file_name):

    if vis:
        color_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        img_vis = color_img.copy()
        img_atom_pos = color_img.copy()
        img_rect_vis = color_img.copy()
        rotated_img_vis = cv2.cvtColor(rotated_img, cv2.COLOR_GRAY2BGR)

    os.makedirs(cropped_data_dir, exist_ok=True)
    processed_points = set()
    cnt = 0
    for atom_plane in atom_plane_list:
        print('aaaaa')
        for atom in atom_plane.atom_list:
            if ((atom.pixel_x, atom.pixel_y)) in processed_points:
                print('the atom processed', atom.pixel_x, atom.pixel_y)
                continue
            processed_points.add((atom.pixel_x, atom.pixel_y))
            box, cell_vertices = get_cell_box(atom.pixel_x, atom.pixel_y, side_len, angle_rad)
            cropped_cell, rotated_box = crop_cell(box, rotated_img, rotation_matrix)
            if cropped_cell is not None:
                #imageio.imwrite("{}/cell_{}_{}.png".format(cropped_data_dir, file_name, cnt), cropped_cell)
                cnt += 1
            if vis:
                cv2.circle(img_atom_pos, (atom.pixel_x,atom.pixel_y), 1, (255,0,0), -1)

                if cropped_cell is None:
                    cv2.polylines(img_rect_vis,[cell_vertices],True,(255,255,255),1,8,0);#绘制多边形
                    cv2.drawContours(img_rect_vis, [box], 0, (255, 255, 255), 1)
                else : 
                    random_color = (random.randint(0, 255),random.randint(0, 255),random.randint(0, 255))
                    cv2.polylines(img_vis,[cell_vertices],True,random_color,1,8,0);#绘制多边形

                    # 设置文本相关参数
                    text = '{}'.format(cnt)
                    font = cv2.FONT_HERSHEY_TRIPLEX  # 字体类型
                    print(cnt-1, atom.pixel_x, atom.pixel_y)
                    # 在图像上添加文字
                    cv2.putText(img_vis, text, (atom.pixel_x, atom.pixel_y), font, 0.4, (255,255,255), 1)

                    cv2.drawContours(rotated_img_vis, [rotated_box], 0, random_color, 1)

                    angle_rad2 = angle_rad+math.pi/6
                    rotated_img2, rotation_matrix2 = rotate_image(img, angle_rad2)

                    rorated_vertices = []
                    for point in cell_vertices:
                        rorated_point = get_rotated_point(point, rotation_matrix2)
                        rorated_vertices.append(rorated_point)
                    rorated_vertices = np.array(rorated_vertices,dtype=np.int32)
                    min_x = rorated_vertices[:,0].min()
                    max_x = rorated_vertices[:,0].max()
                    min_y = rorated_vertices[:,1].min()
                    max_y = rorated_vertices[:,1].max()

                    cropped_rorated_cell = rotated_img2[min_y:max_y,min_x:max_x]
                    h, w = cropped_rorated_cell.shape
                    mask = np.ones(cropped_rorated_cell.shape, dtype=np.uint8)*255
                    a = np.array([(w-1,0),(rorated_vertices[1,0]-min_x,h-1),(0,h-1),(rorated_vertices[3,0]-min_x,0)],dtype=np.int32)

                    cv2.fillPoly(mask, [a] ,0)
                    masked_image = cv2.bitwise_or(cropped_rorated_cell, mask)

                    imageio.imwrite("{}/rhombus_cell_{}_{}.png".format(cropped_data_dir, file_name, cnt), masked_image)

                    if random.random() >= 0.95:
                        cv2.polylines(img_rect_vis,[cell_vertices],True,random_color,1,8,0);#绘制多边形
                        cv2.drawContours(img_rect_vis, [box], 0, (0, 0, 255), 1)
                        cv2.circle(img_rect_vis, box[0], 3, (255,0,0), 1)
                        cv2.circle(img_rect_vis, box[1], 3, (0,255,0), 1)
    print(cnt)
    if vis:
        imageio.imwrite("{}/single_cell_{}.png".format(metadata_dir, file_name), img_vis)
        imageio.imwrite("{}/rect_sample_cell_{}.png".format(metadata_dir, file_name), img_rect_vis)
        imageio.imwrite("{}/atom_pos_selected_{}.png".format(metadata_dir,file_name), img_atom_pos)
        imageio.imwrite("{}/rorated_{}.png".format(metadata_dir, file_name), rotated_img_vis)

def load_img(file_path, type, scale):
    if type == 'img':
        # Read the PNG image using scikit-image
        image = io.imread(file_path)
        #image = color.rgb2gray(image)
        #image = image[0:200,800:1100]
        # Convert the image to a HyperSpy signal
        img = hs.signals.Signal2D(image)
        img.axes_manager[0].scale = scale
    else:
        img = hs.load(file_path)
    return img

def get_zone_axis_and_atom_plane_list(hyperspy_data, vis=False, metadata_dir='', file_name=''):
    # get atom positions
    feature_separation = get_feature_separation(hyperspy_data.axes_manager[0].scale)
    atom_positions = am.get_atom_positions(hyperspy_data, separation=feature_separation, pca=True)
    # get direction
    sublattice = am.Sublattice(atom_positions, image=hyperspy_data.data)
    #sublattice.find_nearest_neighbors(nearest_neighbors=6)
    #sublattice.refine_atom_positions_using_center_of_mass()
    #sublattice.refine_atom_positions_using_2d_gaussian()
    #sublattice.get_position_history().plot()
    sublattice.construct_zone_axes()

    # select zone axis
    index = 0
    select_dis = distance(sublattice.zones_axis_average_distances[index], (0,0))
    min_dis = min(abs(sublattice.zones_axis_average_distances[0][0]), abs(sublattice.zones_axis_average_distances[0][1]))
    for i in range(1, len(sublattice.zones_axis_average_distances)):
        if distance(sublattice.zones_axis_average_distances[i], (0,0)) <= select_dis * 1.2:
            if min(abs(sublattice.zones_axis_average_distances[i][0]), abs(sublattice.zones_axis_average_distances[i][1])) < min_dis:
                index = i
                select_dis = distance(sublattice.zones_axis_average_distances[index], (0,0))
                min_dis = min(abs(sublattice.zones_axis_average_distances[i][0]), abs(sublattice.zones_axis_average_distances[i][1]))
    zone_axis = sublattice.zones_axis_average_distances[index]
    atom_plane_list = sublattice.atom_planes_by_zone_vector[zone_axis]

    if vis:
        img_png_np = dataUtils.normalizeAndConvert2uint8(hyperspy_data.data)
        plot_atom_pos(img_png_np, atom_positions, metadata_dir, file_name)
        plot_sublattice_directions(sublattice.zones_axis_average_distances, index, metadata_dir, file_name)

    return zone_axis, atom_plane_list

def generate_data(file_path, type='dm', scale=0.0, cropped_data_dir = 'results/generation/cut_cell_noise_o_dopant_vis/crop', vis=False, metadata_dir='results/generation/cut_cell_noise_o_dopant_vis'):
    """
    dm4 format
    """

    # load image
    hyperspy_data = load_img(file_path, type, scale)

    if vis:
        os.makedirs(metadata_dir, exist_ok=True)

    file_name = fileUtils.getFileNameWithoutExtension(file_path)
    img_png_np = dataUtils.normalizeAndConvert2uint8(hyperspy_data.data)
    
    zone_axis, atom_plane_list = get_zone_axis_and_atom_plane_list(hyperspy_data, vis, metadata_dir, file_name)
    angle_rad, side_len = get_direction_and_length(zone_axis, atom_plane_list, img_png_np, vis, metadata_dir, file_name)
    rotated_img, rotation_matrix = rotate_image(img_png_np, angle_rad)

    crop_cell_by_atoms(rotated_img, rotation_matrix, img_png_np, atom_plane_list, angle_rad, side_len, cropped_data_dir, vis, metadata_dir, file_name)


def add_noise(file_path, type='dm', scale=0.0,  vis=False, metadata_dir='results/generation/debug_data_preparation_v2'):
    # load image
    hyperspy_data = load_img(file_path, type, scale)

    file_name = fileUtils.getFileNameWithoutExtension(file_path)
    img_png_np = dataUtils.normalizeAndConvert2uint8(hyperspy_data.data)
    
    zone_axis, atom_plane_list = get_zone_axis_and_atom_plane_list(hyperspy_data, vis, metadata_dir, file_name)
    angle_rad, side_len = get_direction_and_length(zone_axis, atom_plane_list, img_png_np, vis, metadata_dir, file_name)
    
    rotated_img, rotation_matrix = rotate_image(img_png_np, angle_rad)
    color_img = cv2.cvtColor(rotated_img, cv2.COLOR_GRAY2BGR)
    color_img2 = cv2.cvtColor(rotated_img, cv2.COLOR_GRAY2BGR)

    rotated_points = []
    for atom_plane in atom_plane_list:
        for atom in atom_plane.atom_list:
            print(atom.pixel_x, atom.pixel_y)
            rotated_point = get_rotated_point((atom.pixel_x, atom.pixel_y), rotation_matrix)
            start_point = (rotated_point[0] % (side_len*math.sqrt(3)), rotated_point[1] % side_len)
            rotated_points.append((atom.pixel_x, atom.pixel_y, rotated_point[0], rotated_point[1], start_point[0], start_point[1]))
            cv2.circle(color_img, (int(start_point[0]), int(start_point[1])), 1, (255,0,0), 1)
            cv2.circle(color_img2, (int(rotated_point[0]), int(rotated_point[1])), 1, (255,0,0), 1)

    rotated_points = np.array(rotated_points)
    print(rotated_points) 
    print(side_len)
    print(rotated_points[:,4].mean(), rotated_points[5].mean())
    imageio.imwrite("{}/rotated_points_{}.png".format(metadata_dir, file_name), color_img2)
    imageio.imwrite("{}/rotated_normliazed_points_{}.png".format(metadata_dir, file_name), color_img)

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

#file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_7/dataset_7_gauss_0.05_rot_4_images_500/it0_lr_0.0002_bright15_dataset_7_gauss_0.05_rot_4_images_500/002_0.png'
file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/sim/MoS2/dataset_3/ps0065/gauss_0.05_rot_4_images_1000/it1_lr_0.0002_o_dopant_bright15_sim_crop/ps0065_000_6.png'

#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_003_ps0130.dm4' # false -1.57
#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/carbon/dm4/MoS2_carbon_008_ps0130.dm4' # false -0.09
#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/low_SNR/dm4/MoS2_low_SNR_001_ps0244.dm4' # false 0.18
#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/scanning_distortion/dm4/MoS2_scanning_distortion_004_ps0078.dm4' # false, -1.5
#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_046_ps0097.dm4'
#generate_data(file_path, 'dm', vis=True)
#add_noise(file_path, 'dm', vis=False)

#file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/raw/new_dataset_1/abtem_generated_ps081/png/000_ps081.png'
#file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_3/ps0065/png/ps0065_000.png'
#file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_1/MoS2/img/2-HAADF.png'
generate_data(file_path, 'img', 0.0065, vis=True)

#add_noise(file_path, 'img', 0.0081, vis=False)

# vis_file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_3/ps0065/png/ps0065_000.png'
# image = io.imread(vis_file_path)
# h,w = image.shape
# print(image.shape)
# image = image[0:200,800:1100]
# print(image.shape)
# imageio.imwrite("ttttt.png", image)


# vis_file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_3/ps0065/label_vis/ps0065_000.png'
# image = io.imread(vis_file_path)
# h,w,_ = image.shape
# print(image.shape)
# image = image[0:200,800:1100,:]
# print(image.shape)
# imageio.imwrite("ttttt.png", image)
# from PIL import Image
# file = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/img/MoS2_good_034_ps0195.png'
# image= np.asarray(Image.open(file).convert('L'))
# image = image[0:50,0:50]
# imageio.imwrite("z_exp_raw.png", image)

# resized = cv2.resize(image,(256,256))
# imageio.imwrite("z_exp_resize.png", resized)
