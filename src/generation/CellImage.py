# pip install atomap
import math
import os
import random
import sys
import time
from pathlib import Path

import atomap.api as am
import cv2
import imageio
import numpy as np

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
from utils import cellUtils, dataUtils, fileUtils


class CellMetadata(object):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def get_cell_box(self, side_len, angle_rad, crop_height, crop_width, rotation_matrix):

        """
         r1    x1   r4
          ___________
          |   / \   |
          |  / x \  |
        x2| /_____\ | x4
          | \     / |
          |  \   /  |
        r2|___\_/___| r3
              x3 

        r1 + r2 = 2 * x2
        r1 - r2 = x1 - x3
        """
        
        # 计算等边三角形的高
        h = side_len * math.sqrt(3) / 2
        # 计算三个顶点到重心的距离
        d = 2 * h / 3
        
        # 计算三个顶点的坐标
        x1 = self.x + d * math.cos(angle_rad)
        y1 = self.y + d * math.sin(angle_rad)
        self.subcell_x = self.x - d * math.cos(angle_rad)
        self.subcell_y = self.y - d * math.sin(angle_rad)
        self.next_x = self.x + 2 * h * math.cos(angle_rad)
        self.next_y = self.y + 2 * h * math.sin(angle_rad)
        self.next_subcell_x = self.subcell_x + 2 * h * math.cos(angle_rad)
        self.next_subcell_y = self.subcell_y + 2 * h * math.sin(angle_rad)

        x3 = self.x - 2 * d * math.cos(angle_rad)
        y3 = self.y - 2 * d * math.sin(angle_rad)
        angle_rad_2 = angle_rad + math.radians(120)
        x2 = self.x + d * math.cos(angle_rad_2)
        y2 = self.y + d * math.sin(angle_rad_2)
        
        angle_rad_3 = angle_rad_2 + math.radians(120)
        x4 = self.x + d * math.cos(angle_rad_3)
        y4 = self.y + d * math.sin(angle_rad_3)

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

        # the order of the box points: bottom left, top left, top right, bottom right
        box = cv2.boxPoints(rect)
        box = np.intp(box)
        ordered_box = np.array([cellUtils.get_match_point(r_x1, r_y1, box), cellUtils.get_match_point(r_x2, r_y2, box), 
                                cellUtils.get_match_point(r_x3, r_y3, box), cellUtils.get_match_point(r_x4, r_y4, box)])

        point_x = int((ordered_box[0][0]+ordered_box[2][0]) / 2)
        point_y = int((ordered_box[0][1]+ordered_box[2][1]) / 2)
        (self.rotated_x, self.rotated_y) = cellUtils.get_rotated_point((point_x, point_y), rotation_matrix)

        self.h1 = self.rotated_y - crop_height // 2
        self.h2 = self.h1 + crop_height
        self.w1 = self.rotated_x - crop_width // 2
        self.w2 = self.w1 + crop_width
        
        self.invalid = False
        # if (self.h1 < 0) or (self.h2 >= rotated_image.shape[0]) or (self.w1 < 0) or (self.w2 >= rotated_image.shape[1]):
        #     self.invalid = True
        
        # cropped_image = rotated_image[h1:h2, w1:w2]

        self.area_box = ordered_box
        self.cell_vertices = np.array([(x1, y1), (x2, y2), (x3, y3), (x4,y4)],dtype=np.int32)

class CellImage(object):
    def __init__(self, file_path, type='dm', scale=0.0, resized_cropped_h = 0, resized_cropped_w = 0, crop_type='4square'):
        # load image
        self.hyperspy_data = cellUtils.load_img_as_hyperspy(file_path, type, scale)
        self.file_name = fileUtils.getFileNameWithoutExtension(file_path)
        self.img_png_np = dataUtils.normalizeAndConvert2uint8(self.hyperspy_data.data)
        self.img_shape = self.img_png_np.shape
        self.zone_axis, self.atom_plane_list = self._get_zone_axis_and_atom_plane_list()
        self.angle_rad, self.side_len = self._get_direction_and_length()
        self.cropped_height, self.cropped_width = cellUtils.get_crop_size(self.side_len, crop_type)

        self.rotated_img, self.rotation_matrix = cellUtils.rotate_image(self.img_png_np, self.angle_rad)

        self.resize_cropped_height =  self.cropped_height if resized_cropped_h == 0 else resized_cropped_h
        self.resize_cropped_width = self.cropped_width if resized_cropped_w == 0 else resized_cropped_w
        self.scale_rate_height = self.resize_cropped_height/self.cropped_height
        self.scale_rate_width = self.resize_cropped_width/self.cropped_width
        
        self.resize_rotated_img = cv2.resize(self.rotated_img, None, fx=self.scale_rate_height, fy=self.scale_rate_width, interpolation=cellUtils.DEFAULT_RESIZE_MODE)

        processed_points = set()
        cropped_cells = []
        subcell_cnt = 0
        for atom_plane in self.atom_plane_list:
            for atom in atom_plane.atom_list:
                if ('{} {}'.format(atom.pixel_x, atom.pixel_y)) in processed_points:
                    print('the atom processed', atom.pixel_x, atom.pixel_y)
                    continue

                processed_points.add('{} {}'.format(atom.pixel_x, atom.pixel_y))
                
                cell = CellMetadata(atom.pixel_x, atom.pixel_y)
                cell.get_cell_box(self.side_len, self.angle_rad, self.cropped_height, self.cropped_width, self.rotation_matrix)
                cropped_cells.append(cell)

                if cellUtils.is_valid_point(cell.subcell_x, cell.subcell_y, self.img_shape):
                    subcell_cnt += 1
                if cellUtils.is_missed_subcell(cell, self.img_shape):
                    subcell_cnt += 1
        
        self.subcell_cnt = subcell_cnt

        self.cropped_cells = cropped_cells
        self.cell_cnt = len(self.cropped_cells)
        print("cell cnt", self.cell_cnt)
        print("sub cell cnt", self.subcell_cnt)

    def _get_triangle_direction(self):

        # 创建一个与输入图像相同大小的全零图像
        mask_up = np.zeros(self.img_shape, dtype=np.uint8)
        mask_down = np.zeros(self.img_shape, dtype=np.uint8)

        for atom_plane in self.atom_plane_list:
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
                c_up, c_down = cellUtils.find_third_vertex(A,B)
                triangle_up = np.array([[A.pixel_x, A.pixel_y],[B.pixel_x, B.pixel_y], c_up], dtype=np.int32)
                triangle_down = np.array([[A.pixel_x, A.pixel_y],[B.pixel_x, B.pixel_y], c_down], dtype=np.int32)

                cv2.fillPoly(mask_up, [triangle_up], (255, 255, 255))
                cv2.fillPoly(mask_down, [triangle_down], (255, 255, 255))
        
        # for vis only
        self.vis_mask_up = mask_up
        self.vis_mask_down = mask_down

        return cellUtils.get_mask_mean(self.img_png_np, mask_up) < cellUtils.get_mask_mean(self.img_png_np, mask_down)
    
    def _get_zone_axis_and_atom_plane_list(self):
        # get atom positions
        feature_separation = cellUtils.get_feature_separation(self.hyperspy_data.axes_manager[0].scale)
        #atom_positions = am.get_atom_positions(self.hyperspy_data, separation=feature_separation, pca=True)
        atom_positions = cellUtils.get_atom_positions_modi(self.hyperspy_data, separation=feature_separation, pca=True, gauss=True)
        # get direction
        sublattice = am.Sublattice(atom_positions, image=self.hyperspy_data.data)
        #sublattice.find_nearest_neighbors(nearest_neighbors=6)
        #sublattice.refine_atom_positions_using_center_of_mass()
        #sublattice.refine_atom_positions_using_2d_gaussian()
        #sublattice.get_position_history().plot()
        sublattice.construct_zone_axes()

        # select zone axis
        index = 0
        select_dis = cellUtils.distance(sublattice.zones_axis_average_distances[index], (0,0))
        min_dis = min(abs(sublattice.zones_axis_average_distances[0][0]), abs(sublattice.zones_axis_average_distances[0][1]))
        for i in range(1, len(sublattice.zones_axis_average_distances)):
            if cellUtils.distance(sublattice.zones_axis_average_distances[i], (0,0)) <= select_dis * 1.2:
                if min(abs(sublattice.zones_axis_average_distances[i][0]), abs(sublattice.zones_axis_average_distances[i][1])) < min_dis:
                    index = i
                    select_dis = cellUtils.distance(sublattice.zones_axis_average_distances[index], (0,0))
                    min_dis = min(abs(sublattice.zones_axis_average_distances[i][0]), abs(sublattice.zones_axis_average_distances[i][1]))
        zone_axis = sublattice.zones_axis_average_distances[index]
        atom_plane_list = sublattice.atom_planes_by_zone_vector[zone_axis]
        
        # for vis only
        self.vis_selected_zone_axis_index = index
        self.vis_raw_atom_positions = atom_positions
        self.vis_all_zones_axis_average_distances = sublattice.zones_axis_average_distances
        
        return zone_axis, atom_plane_list

    def _get_direction_and_length(self):
        is_up = self._get_triangle_direction()

        angle_rad = math.atan2(self.zone_axis[1], self.zone_axis[0]) 
        if is_up:
            angle_rad_dark = angle_rad+math.pi/2
        else:
            angle_rad_dark = angle_rad-math.pi/2
        side_len = math.sqrt(self.zone_axis[0] ** 2 + self.zone_axis[1] ** 2)  # 计算AB之间的距离
        return angle_rad_dark, side_len

    def add_noise(self, noise_func, save_dir, merge_mode="random"):
        os.makedirs(save_dir, exist_ok=True)

        count = np.zeros(self.resize_rotated_img.shape)
        processed_img = np.zeros(self.resize_rotated_img.shape)

        # with padding
        for cell in self.cropped_cells:
            resized_h1 = int(cell.h1*self.scale_rate_height)
            resized_w1 = int(cell.w1*self.scale_rate_width)
            cut = cellUtils.padding_crop(self.resize_rotated_img, resized_h1, resized_h1+self.resize_cropped_height, resized_w1, resized_w1+self.resize_cropped_width)

            # do something with cut
            noise_cut = noise_func(cut)
            [cut_h1, cut_h2, cut_w1, cut_w2], [img_h1, img_h2, img_w1, img_w2] = \
                cellUtils.remove_crop_padding(noise_cut.shape, self.rotated_img.shape, cell.h1, cell.h2, cell.w1, cell.w2)
            noise_cut = noise_cut[cut_h1:cut_h2, cut_w1:cut_w2]
            count[img_h1:img_h2, img_w1:img_w2] += 1   
            if merge_mode == "mean":
                processed_img[img_h1:img_h2, img_w1:img_w2] += noise_cut 
            elif merge_mode == "random":
                rd = np.random.rand(cut_h2-cut_h1, cut_w2-cut_w1)
                processed_img[img_h1:img_h2, img_w1:img_w2][rd <= 1. / count[img_h1:img_h2, img_w1:img_w2]] = noise_cut[rd <= 1. / count[img_h1:img_h2, img_w1:img_w2]]
            else:
                raise(Exception("undefined merge_mode"))
        if merge_mode == "mean":
            processed_img = processed_img/count        
        
        processed_img = cv2.resize(processed_img, (self.rotated_img.shape[1], self.rotated_img.shape[0]), interpolation=cellUtils.DEFAULT_RESIZE_MODE)

        rotated_back_image, _ = cellUtils.rotate_image(processed_img, -self.angle_rad)

        noise_img = cellUtils.remove_rotate_padding(rotated_back_image, self.img_shape)
        self.noise_img = dataUtils.normalizeAndConvert2uint8(noise_img)
        imageio.imwrite("{}/{}.png".format(save_dir, self.file_name), self.noise_img)

    def dump_cropped_cells_with_labels(self, label_dirs, cropped_dirs, sample_rate=1.0, is_resized = False):
        assert len(label_dirs) + 1 == len(cropped_dirs)
        for cropped_dir in cropped_dirs:
            os.makedirs(cropped_dir, exist_ok=True)
        if is_resized:
            rotate_image_stacks = np.zeros((self.resize_rotated_img.shape[0],self.resize_rotated_img.shape[1],len(cropped_dirs)))
            rotate_image_stacks[:,:,0] = self.resize_rotated_img
        else:
            rotate_image_stacks = np.zeros((self.rotated_img.shape[0],self.rotated_img.shape[1],len(cropped_dirs)))
            rotate_image_stacks[:,:,0] = self.rotated_img

        if len(label_dirs) > 0:
            label_files = [list(Path(label_dir).glob('*'+self.file_name + '*'))[0] for label_dir in label_dirs]

            for i in range(len(label_files)):
                label = dataUtils.read_img(label_files[i])
                rotated_label, _ = cellUtils.rotate_image(label, self.angle_rad)
                if is_resized:
                    rotated_label = cv2.resize(rotated_label, None, fx=self.scale_rate_height, fy=self.scale_rate_width, interpolation=cellUtils.DEFAULT_RESIZE_MODE)

                rotate_image_stacks[:,:,i+1]= rotated_label

        cnt = 0
        for cell in self.cropped_cells:
            if not cell.invalid and random.random() <= sample_rate: #and cell.h1 > self.cropped_height and cell.h2 < self.rotated_img.shape[0]-self.cropped_height and cell.w1 > self.cropped_width and cell.w2 < self.rotated_img.shape[1]- self.cropped_width:         
                for i in range(len(cropped_dirs)):
                    if is_resized:
                        resized_h1 = int(cell.h1*self.scale_rate_height)
                        resized_w1 = int(cell.w1*self.scale_rate_width)
                        data = cellUtils.padding_crop(rotate_image_stacks[:,:,i], resized_h1, resized_h1+self.resize_cropped_height, resized_w1, resized_w1+self.resize_cropped_width)
                    else:
                        data = cellUtils.padding_crop(rotate_image_stacks[:,:,i], cell.h1, cell.h2, cell.w1, cell.w2)
                    data = dataUtils.normalizeAndConvert2uint8(data)
                    imageio.imwrite("{}/{}_{}.png".format(cropped_dirs[i], self.file_name, cnt), data)
                cnt += 1
                
    def get_cropped_cells(self, start, len, is_resized = False):
        cells = []
        pos = []
        for i in range(min(len, self.cell_cnt-start)):
            cell = self.cropped_cells[i+start]
            if is_resized:
                resized_h1 = int(cell.h1*self.scale_rate_height)
                resized_w1 = int(cell.w1*self.scale_rate_width)
                pos.append((resized_h1, resized_h1+self.resize_cropped_height, resized_w1, resized_w1+self.resize_cropped_width))
                data = cellUtils.padding_crop(self.resize_rotated_img, resized_h1, resized_h1+self.resize_cropped_height, resized_w1, resized_w1+self.resize_cropped_width)
            else:
                data = cellUtils.padding_crop(self.rotated_img, cell.h1, cell.h2, cell.w1, cell.w2)
                pos.append((cell.h1, cell.h2, cell.w1, cell.w2))
            
            data = dataUtils.normalizeAndConvert2uint8(data)

            cells.append(data)
        return cells, pos
    
    def vis(self, metadata_dir):
        os.makedirs(metadata_dir, exist_ok=True)

        # zone axis
        cellUtils.plot_atom_pos(self.img_png_np, self.vis_raw_atom_positions, metadata_dir, self.file_name)
        cellUtils.plot_sublattice_directions(self.vis_all_zones_axis_average_distances, self.vis_selected_zone_axis_index, metadata_dir, self.file_name)

        # triangle direction
        imageio.imwrite("{}/triangle_up_{}.png".format(metadata_dir, self.file_name), self.vis_mask_up)
        imageio.imwrite("{}/triangle_down_{}.png".format(metadata_dir, self.file_name), self.vis_mask_down)

        # cell
        color_img = cv2.cvtColor(self.img_png_np, cv2.COLOR_GRAY2BGR)
        img_vis = color_img.copy()
        img_atom_pos = color_img.copy()
        img_rect_vis = color_img.copy()
        rotated_img_vis = cv2.cvtColor(self.rotated_img, cv2.COLOR_GRAY2BGR)
        cnt = 0
        for cell in self.cropped_cells:
            cv2.circle(img_atom_pos, (cell.x,cell.y), 1, (255,0,0), -1)
            cnt += 1
            if cell.invalid:
                cv2.polylines(img_rect_vis,[cell.cell_vertices],True,(255,255,255),1,8,0);#绘制多边形
                cv2.drawContours(img_rect_vis, [cell.area_box], 0, (255, 255, 255), 1)
            else: 
                random_color = (random.randint(0, 255),random.randint(0, 255),random.randint(0, 255))
                cv2.polylines(img_vis,[cell.cell_vertices],True,random_color,1,8,0);#绘制多边形
                rotated_box = np.array([(cell.w1, cell.h1), (cell.w2, cell.h1), (cell.w2, cell.h2), (cell.w1,cell.h2)],dtype=np.int32)

                cv2.drawContours(rotated_img_vis, [rotated_box], 0, random_color, 1)

                # 设置文本相关参数
                text = '{}'.format(cnt-1)
                font = cv2.FONT_HERSHEY_TRIPLEX  # 字体类型
                # 在图像上添加文字
                cv2.putText(img_vis, text, (cell.x, cell.y), font, 0.7, (255,255,255), 1)

                # angle_rad2 = angle_rad+math.pi/6
                # rotated_img2, rotation_matrix2 = rotate_image(img, angle_rad2)

                # rorated_vertices = []
                # for point in cell.cell_vertices:
                #     rorated_point = get_rotated_point(point, rotation_matrix2)
                #     rorated_vertices.append(rorated_point)
                # rorated_vertices = np.array(rorated_vertices,dtype=np.int32)
                # min_x = rorated_vertices[:,0].min()
                # max_x = rorated_vertices[:,0].max()
                # min_y = rorated_vertices[:,1].min()
                # max_y = rorated_vertices[:,1].max()

                # cropped_rorated_cell = rotated_img2[min_y:max_y,min_x:max_x]
                # h, w = cropped_rorated_cell.shape
                # mask = np.ones(cropped_rorated_cell.shape, dtype=np.uint8)*255
                # a = np.array([(w-1,0),(rorated_vertices[1,0]-min_x,h-1),(0,h-1),(rorated_vertices[3,0]-min_x,0)],dtype=np.int32)

                # cv2.fillPoly(mask, [a] ,0)
                # masked_image = cv2.bitwise_or(cropped_rorated_cell, mask)

                # imageio.imwrite("{}/rhombus_cell_{}_{}.png".format(cropped_data_dir, file_name, cnt), masked_image)

                if random.random() >= 0.95:
                    cv2.polylines(img_rect_vis,[cell.cell_vertices],True,random_color,1,8,0);#绘制多边形
                    cv2.drawContours(img_rect_vis, [cell.area_box], 0, (0, 0, 255), 1)
                    cv2.circle(img_rect_vis, cell.area_box[0], 3, (255,0,0), 1)
                    cv2.circle(img_rect_vis, cell.area_box[1], 3, (0,255,0), 1)

        imageio.imwrite("{}/single_cell_{}.png".format(metadata_dir, self.file_name), img_vis)
        imageio.imwrite("{}/rect_sample_cell_{}.png".format(metadata_dir, self.file_name), img_rect_vis)
        imageio.imwrite("{}/atom_pos_selected_{}.png".format(metadata_dir,self.file_name), img_atom_pos)
        imageio.imwrite("{}/rorated_{}.png".format(metadata_dir, self.file_name), rotated_img_vis)
        print('find Mo cnt: ',cnt)


if __name__ == "__main__":
    cropped_data_dir = 'results/generation/debug/crop'
    metadata_dir = 'results/generation/debug'
    # file_path = '/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_003_ps0130.dm4' # false -1.57
    # # # #file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/carbon/dm4/MoS2_carbon_008_ps0130.dm4' # false -0.09
    # # # #file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/low_SNR/dm4/MoS2_low_SNR_001_ps0244.dm4' # false 0.18
    # # # #file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/scanning_distortion/dm4/MoS2_scanning_distortion_004_ps0078.dm4' # false, -1.5
    # # # #file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_046_ps0097.dm4'
    # # # #add_noise(file_path, 'dm', vis=True)

    # cellImage = CellImage(file_path,'dm')
    # # # cellImage.save_cropped_cells(cropped_data_dir, sample_rate=1.0)
    # # # cellImage.vis(metadata_dir)
    # file_path = '/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_3/ps0065/png/ps0065_000.png'
    file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/labels/MoS2/dataset_1/png/3-HAADF.png'
    # # #file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_2/ps0130/png/ps0130_000.png'
    # # #generate_data(file_path, 'img', 0.013, vis=True)

    # # #add_noise(file_path, 'img', 0.0081, vis=True)

    cellImage = CellImage(file_path,'img', 0.0049)
    #cellImage.save_cropped_cells(cropped_data_dir, sample_rate=1.0)
    cellImage.vis(metadata_dir)
    # cellImage.add_noise(lambda x:x)
    # cropped_data_dir = 'results/generation/debug/crop'
    # metadata_dir = 'results/generation/debug'

    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_003_ps0130.dm4' # false -1.57
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/carbon/dm4/MoS2_carbon_008_ps0130.dm4' # false -0.09
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/low_SNR/dm4/MoS2_low_SNR_001_ps0244.dm4' # false 0.18
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/scanning_distortion/dm4/MoS2_scanning_distortion_004_ps0078.dm4' # false, -1.5
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_2/MoS2/good/dm4/MoS2_good_046_ps0097.dm4'

    # cellImage = CellImage(file_path,'dm')


    # file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_3/ps0065/png/ps0065_000.png'
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_1/MoS2/img/1-HAADF.png'

    #file_path = '/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_1/MoS2/img/1-HAADF.png'

    # cellImage.dump_cropped_cells(cropped_data_dir, sample_rate=1.0)



    # data_dir = '/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_2/ps0130/'
    # labels = ['label_1vacancy', 'label_2vacancy']
    # label_dirs = [data_dir+label for label in labels]

    # #cropped_dir = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/gan/dataset_2/ps0130/4_square_cropped/'
    # cropped_dir = '/root/xiazhiyi/stem-learning/src/results/generation/debug/cut/'
    # #cropped_tags = ['png','label_1vacancy', 'label_2vacancy']
    # #cropped_dirs = [cropped_dir+cropped_tag for cropped_tag in cropped_tags]
    # cellImage.dump_cropped_cells(cropped_dir)


    # sample of add noise
    # noise_dir = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_2/ps0065/cyclegan'
    # file_path = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/MoS2/dataset_2/ps0065/png/ps0065_000.png'

    # cellImage = CellImage(file_path,'img', 0.0065,resized_cropped_h=256, resized_cropped_w=256)

    # checkpoint_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/results/cycle_gan/MoS2/checkpoints/it1_cell_lr_0.0002_ps0065_256'

    # from cyclegan.CycleGan import *
    # model = load_model(checkpoint_path)
    # cellImage.add_noise(predict, model, noise_dir)

    # cellImage.vis(metadata_dir)

    # cropped fixed size of 3-haadf for fine tuen
    # file_path = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_1/MoS2/img/1-HAADF.png'
    # cellImage = CellImage(file_path,'img', 0.0049,resized_cropped_h=256, resized_cropped_w=256)
    # labels = ['label_1vacancy', 'label_2vacancy']
    # data_dir = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/exp/dataset_1/MoS2/label_cls2/'
    # label_dirs = [data_dir+label for label in labels]
    # cropped_tags=['png']
    # cropped_dir = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/result/exp/4_square_crop_0pad/'
    # cropped_dir = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/results/detection/unet/it1/outputs/exp/visual_for_paper/cell_cnt/'
    # cropped_tags.extend(labels) 
    # cropped_dirs = [cropped_dir+cropped_tag for cropped_tag in cropped_tags]
    # cellImage.file_name
    # #cellImage.dump_cropped_cells_with_labels(label_dirs, cropped_dirs,is_resized=True)
    # cellImage.vis(cropped_dir+'metadata')


    # labels = ['label_1vacancy', 'label_2vacancy']
    # data_dir = '/mnt/vepfs/fs_projects/materials_stem/repo/stem-learning/data/sim/NbS2/ps0100/'
    # label_dirs = [data_dir+label for label in labels]
    # cropped_tags=['png']
    # cropped_dir = '/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/result/sim/NbS2//4_square_crop_wrap/'
    # cropped_tags.extend(labels) 
    # cropped_dirs = [cropped_dir+cropped_tag for cropped_tag in cropped_tags]
    
    # image_files = fileUtils.findAllFile(data_dir+'png/', 'png')
    # i = 0
    # prev_time = time.time()

    # for file_path in image_files:
    #     cellImage = CellImage(file_path,'img', 0.01,resized_cropped_h=256, resized_cropped_w=256)
    #     #cellImage.vis(cropped_dir+'metadata')

    #     cellImage.dump_cropped_cells_with_labels(label_dirs, cropped_dirs, sample_rate=0.2, is_resized=True)
    #     cellImage.vis(cropped_dir+'metadata')

    #     now_time = time.time()

    #     print('{} time {} s {}'.format( i, now_time - prev_time, file_path))
    #     prev_time = now_time
    #     i += 1

