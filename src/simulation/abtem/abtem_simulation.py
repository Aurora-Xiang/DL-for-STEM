import math
import os
import random
import sys
import time

import cv2
import imageio
import numpy as np
from abtem import *
from abtem import GridScan, Potential, Probe
from abtem.structures import orthogonalize_cell
from ase.build import mx2
from ase.io import read, write

basedir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
sys.path.append(basedir)

from utils import dataUtils

sim_tag = 'sim' # 用于表示模拟的原子结构
single_vacancy_tag = '1vacancy' # 用于表示具有单个空位缺陷的原子结构
double_vacancy_tag = '2vacancy' # 用于表示具有双空位缺陷的原子结构
o_dopant_tag = 'odopant'
# 指定进行模拟计算的硬件设备，这里设置为使用GPU
device = 'gpu' 
# 模拟使用的库，这里是abtem
source = 'abtem' 
# 数据集名称，这里是MoS2
dataset_name = 'MoS2' 
vacuum = 0.8

# 该函数用于生成存储原子信息的 .cif 文件的文件名
def get_atom_name(data_dir, data_idfn, tag):
    # data_dir 是文件的存储目录
    # tag 是用于区分不同原子模型的标签
    # data_idfn 是用于区分不同数据集或模拟运行的标识
    return '{}/metadata/atoms_{}_{}.cif'.format(data_dir, tag, data_idfn)

# 该函数用于生成存储标签信息的 .cif 文件的文件名
def get_label_npy_name(data_dir, data_idfn, tag):
    return '{}/metadata/label_{}_{}.npy'.format(data_dir, tag, data_idfn)

def get_label_name(data_dir, data_idfn, tag):
    return '{}/label_{}/{}.png'.format(data_dir, tag, data_idfn)

# 该函数用于生成存储模拟测量结果的 .hdf5 文件的文件名
def get_measurement_name(data_dir, data_idfn, tag):
    return '{}/metadata/measurement_{}_{}.hdf5'.format(data_dir, tag, data_idfn)

# def get_pic_name(data_dir, data_idfn):
#     return '{}/pic_{}.png'.format(data_dir, data_idfn)
    
def get_ps_name(data_dir, data_idfn):
    return '{}/png/{}.png'.format(data_dir, data_idfn)

def create_atoms(x=15,randomize_std=0.01):
    
    # 定义MoS2的晶格常数
    lattice_constant_a = 3.18

    # 使用ASE的mx2函数创建一个MoS2结构。这个结构是2H型的，晶格常数为3.18，厚度为3.19，并且在x和y方向上都有x个单位的重复。
    atoms = mx2(formula='MoS2', kind='2H', a=lattice_constant_a, thickness=3.19, size=(x, x, 1), vacuum=None)

    # 设置周期性边界条件（PBC）。在x和y方向上，设置了周期性边界条件，这意味着如果一个原子穿过了一侧的边界，它将从另一侧重新进入。在z方向上，没有设置PBC，因为正在模拟一个二维结构。
    atoms.set_pbc([True, True, False])

    # 将原子结构转化为正交晶胞。这是为了方便后续的模拟计算。
    atoms = orthogonalize_cell(atoms)

    # 将原子结构中心化，以便于在模拟中观察。
    atoms.center(vacuum=vacuum, axis=[0, 1, 2])  

    # # 如果指定了randomize_std参数，则对原子的位置进行随机扰动。这是为了模拟原子在真实材料中的位置不确定性。
    # if randomize_std > 0:
    #     for i in range(atoms.arrays['positions'].shape[0]):
    #         perturbed = lattice_constant_a * np.array([np.random.normal(0, randomize_std), np.random.normal(0, randomize_std), 0])
    #         atoms.arrays['positions'][i, :] += perturbed 

    # 返回创建的MoS2原子结构。
    return atoms

def generate_defect(atoms, data_idfn, o_dopant, defect_ratio=0.1, data_dir=''):

    s_2vacancy_ratio = random.random()/50 + 0.01
    s_1vacancy_ratio = random.random()/50 + 0.06
    if o_dopant:
        o_dopant_ratio = random.random()/50 + 0.01
    else:
        o_dopant_ratio = 0

    # 获取每个位置的原子序数
    atoms_ele_num = atoms.arrays['numbers']
    # 获取每个原子的坐标
    atoms_positions = atoms.arrays['positions']
    # print("atoms_positions", atoms_positions)
    # 硫原子的原子序数
    S = 16
    # 找出硫原子的索引
    S_index = np.where(atoms_ele_num == S)[0] 

    # 找出硫原子的所有坐标, [n,3]
    S_positions = atoms_positions[S_index] 

    # 打印硫原子位置的最大值和最小值
    #print('s postions min/max', S_positions[:,0].min(), S_positions[:,0].max(), S_positions[:,1].min(), S_positions[:,1].max())
    
    S_cnt = len(S_index)
    print("S_cnt:",S_cnt)

    s_2vacancy_cnt = int(S_cnt * s_2vacancy_ratio)
    print("s_2vacancy_cnt:",s_2vacancy_cnt)
    s_1vacancy_cnt = int(S_cnt * s_1vacancy_ratio)
    print("s_1vacancy_cnt:",s_1vacancy_cnt)
    o_dopant_cnt = int(S_cnt * o_dopant_ratio)
    print("o_dapan_cnt:",o_dopant_cnt)

    # 创建一个包含0到S_cnt之间所有偶数的列表，代表一对硫原子其中一个的位置
    even_numbers = [i for i in range(S_cnt) if i % 2 == 0]
    # 从列表中随机选择s_2vacancy_cnt+o_dopant_cnt个不同的偶数
    s_2vacancy_o_dopant_index = random.sample(even_numbers, s_2vacancy_cnt+o_dopant_cnt)
    # 分离o_dopant和双缺陷
    o_dopant_index = random.sample(s_2vacancy_o_dopant_index, o_dopant_cnt)
    s_2vacancy_index = [i for i in s_2vacancy_o_dopant_index if i not in o_dopant_index]
    s_2vacancy_o_dopant_index_all = []
    for number in s_2vacancy_o_dopant_index: 
        s_2vacancy_o_dopant_index_all.append(number)
        s_2vacancy_o_dopant_index_all.append(number + 1)
    S_index_modified = np.delete(S_index, s_2vacancy_o_dopant_index_all) # 第二个参数是索引
    # print("s_2vacancy_o_dopant_index",s_2vacancy_o_dopant_index)
    # print("o_dopant_index",o_dopant_index) 
    # print("s_2vacancy_index",s_2vacancy_index)

    # 双缺陷
    # 遍历列表中的每个元素，将每个元素加1后添加到列表中
    for number in s_2vacancy_index.copy():  # 使用.copy()来遍历列表的副本，以避免在遍历时修改列表
        s_2vacancy_index.append(number + 1)
    s_2vacancy_index.sort()
    s_2vacancy_index = [S_index[i] for i in s_2vacancy_index.copy()] # 从S空间转换至全局空间 
    # print("s_2vacancy_index_global",s_2vacancy_index)  
    merged_double_position = atoms_positions[s_2vacancy_index]
    # print("s_2vacancy_index_global", s_2vacancy_index)
    # 打印修改后的原子序数和坐标的形状
    # print("before",atoms_ele_num.shape, atoms_positions.shape)
    
    # 氧掺杂 o_dopant_index是上，o_dopant_index2是下
    o_dopant_index2 = [i+1 for i in o_dopant_index]
    o_dopant_index = [S_index[i] for i in o_dopant_index.copy()] # 从S空间转换至全局空间
    # print("o_dopant_index_global",o_dopant_index) 
    o_dopant_index2 = [S_index[i] for i in o_dopant_index2.copy()] # 从S空间转换至全局空间 
    # print("o_dopant_index2_global",o_dopant_index2) 
    for i in o_dopant_index2:
        # print(atoms_positions[i,2])
        atoms_positions[i,2] += 0.43
        # print(atoms_positions[i,2])
        atoms_ele_num[i] = 8
    O_position = atoms_positions[o_dopant_index2]

    # 单缺陷
    s_1vacancy_index_all = random.sample(list(S_index_modified), s_1vacancy_cnt) # 所有原子空间 
    s_1vacancy_index_all.sort()
    # print("s_1vacancy_index_all", s_1vacancy_index_all)
    #删除双缺陷
    s_1vacancy_index = s_1vacancy_index_all.copy()
    for i in range(len(s_1vacancy_index_all)-1):

        # if s_1vacancy_index_all[i]%2 == 0 and s_1vacancy_index_all[i+1]-s_1vacancy_index_all[i]==1:
        if s_1vacancy_index_all[i+1]-s_1vacancy_index_all[i]==1:
            x0 = atoms_positions[s_1vacancy_index_all[i]][0] 
            y0 = atoms_positions[s_1vacancy_index_all[i]][1]
            x1 = atoms_positions[s_1vacancy_index_all[i+1]][0] 
            y1 = atoms_positions[s_1vacancy_index_all[i+1]][1]
            if x0==x1 and y0==y1:
                s_1vacancy_index.remove(s_1vacancy_index_all[i])
                s_1vacancy_index.remove(s_1vacancy_index_all[i+1])
    
    atoms_ele_num_modified = np.delete(atoms_ele_num,s_1vacancy_index+s_2vacancy_index+o_dopant_index)
    atoms_positions_modified = np.delete(atoms_positions,s_1vacancy_index+s_2vacancy_index+o_dopant_index,axis=0)
    # print("after",atoms_ele_num_modified.shape, atoms_positions_modified.shape)
    positions_single = atoms_positions[s_1vacancy_index]

    # 复制原子模型并更新其原子序数和坐标
    atoms_modified = atoms.copy()
    atoms_modified.arrays['numbers'] = atoms_ele_num_modified 
    atoms_modified.arrays['positions'] = atoms_positions_modified

        
    
    
    # 将经过修改的原子模型、单硫原子缺失的原子模型、双硫原子缺失的原子模型分别写入文件
    write(get_atom_name(data_dir, data_idfn, sim_tag), atoms_modified)
    #write(get_atom_name(data_dir, data_idfn, single_vacancy_tag), atoms_single)
    #write(get_atom_name(data_dir, data_idfn, double_vacancy_tag), atoms_double)

    # 将单硫原子缺失和双硫原子缺失的位置坐标（仅x,y轴）分别保存为numpy数组文件
    np.save(get_label_npy_name(data_dir, data_idfn, single_vacancy_tag), positions_single[:,:2])
    np.save(get_label_npy_name(data_dir, data_idfn, double_vacancy_tag), merged_double_position[:,:2])
    
    if o_dopant:
        np.save(get_label_npy_name(data_dir, data_idfn, o_dopant_tag), O_position[:,:2])



    # 经过修改的原子模型、单硫原子缺失的原子模型、双硫原子缺失的原子模型
    # atoms_modified, atoms_single, atoms_double
"""
#       [10] num_configs 10 vs 1  
        [0.13] sampling_poten 0.13 vs 0.06 : 0.13 会有部分高亮
        C30 0 vs 300000
        sampling 0.065 vs probe.ctf.nyquist_sampling * .9
        the innner angle of integrated area 50 vs 80
"""

def simulation(data_idfn, tag,slice_thickness=2,sampling_poten=0.06,conv_angle=30,energy_EM=80e3,df=0,C30=300000,num_configs=10, data_dir=''):
    
    # 获取原子样品文件名
    atoms_file = get_atom_name(data_dir, data_idfn, tag)
    # 从文件中读取原子样品数据
    atoms = read(atoms_file)

    #vacuum=0
    # 设置电子显微镜的参数
    #slice_thickness=2    # 多层切片方法的每一层的间隔（A）
    #sampling_poten=0.1  # 网格精度
    #conv_angle=30        # 收敛角（mrad）
    #energy_EM=40e3       # 电压（V）
    scan_start=(vacuum,vacuum)  # 扫描的起始点
    scan_start=(0,0)  # 扫描的起始点

    #df=0                 # 调焦（A）
    #C30=0         #球差
    
    # 配置冻结声子模型的参数
    sigmas={'Mo':.1,'S':.1, 'O':.1}
    #num_configs=1
    # 创建冻结声子模型
    frozen_phonon=FrozenPhonons(atoms,num_configs=num_configs,sigmas=sigmas)
    
    # 计算电子和原子核的库仑势，用于定量图像模拟
    potential = Potential(frozen_phonon, 
                    sampling=sampling_poten,
                    projection='infinite', 
                    slice_thickness=slice_thickness, 
                    parametrization='kirkland').build()

    # 获取扫描的结束点
    scan_end = potential.extent
    #scan_end = [10,10]
    print('extent of potential:', potential.extent)
    print('scan_end',scan_end)
    
    # 创建探测器探针
    probe = Probe(energy=energy_EM, semiangle_cutoff=conv_angle,defocus=df,C30=C30, device=device)

    # 将探针的网格与库仑势相匹配
    probe.grid.match(potential)

    # 设置探针步长 
    print('ctf.nyquist_sampling',probe.ctf.nyquist_sampling)
    #gridscan = GridScan(start=scan_start,end=scan_end,sampling=probe.ctf.nyquist_sampling * .45)
    gridscan = GridScan(start=scan_start,end=scan_end,sampling=probe.ctf.nyquist_sampling * .9)
#    print('Intensity:', probe.intensity)  
#    electrons_per_scan = np.product(gridscan.gpts)
#    print('Electrons per scan:', electrons_per_scan)
    # 创建环形探测器
    detector = FlexibleAnnularDetector()
    # 执行扫描并获取测量结果
    measurement = probe.scan(gridscan, detector, potential)
    #image1=haadf_measurement = measurement.integrate(80, 250)
    #image1.show()
    #with open('image00.pkl', 'wb') as f:
    #    pickle.dump(measurement, f)

    # 获取测量结果文件名
    file_name = get_measurement_name(data_dir, data_idfn, tag)

    # 将测量结果写入文件
    measurement.write(file_name)
    return file_name

def draw_pic(data_idfn, pixel_size, radius, o_dopant, inner_angle=80, data_dir=''):
    file_name = get_measurement_name(data_dir, data_idfn, sim_tag)
    measurement = Measurement.read(file_name)
    
    # 清晰度由gridscan的sampling 决定，pixel size 由measurement的interpolate决定，两者配合决定图像的质量。如果sampling比较大（0.96），但是pixel size小，图像就会很模糊
    # 实验上这个基本上是个定值，不会变太多，但有些人拍的时候会改。这个值改了后对图像改变很大
    # 80到250，主要是inner angle比较重要，outer angle那个无所谓
    haadf_measurement = measurement.integrate(inner_angle, 250)
    img_name = get_ps_name(data_dir, data_idfn)

    interp_haadf_measurement = haadf_measurement.tile((1,1)).interpolate(pixel_size)
    img = interp_haadf_measurement.array
    img = dataUtils.normalizeAndConvert2uint8(img)
    imageio.imwrite(img_name, img)
    #interp_haadf_measurement.save_as_image(img_name)

    vis_label_img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

    labels = [single_vacancy_tag, double_vacancy_tag]
    colors = {single_vacancy_tag:(255,255,0),double_vacancy_tag:(255,0,0)}
    if o_dopant:
        labels.append(o_dopant_tag)
        colors[o_dopant_tag] = (0,255,0)
    for label in labels:
        label_npz_file = get_label_npy_name(data_dir, data_idfn, label)
        label_pos = np.load(label_npz_file)
        label_img = np.zeros(vis_label_img.shape[:2]).astype(np.uint8)
        for i in range(label_pos.shape[0]):
            x = int((label_pos[i,0])/pixel_size)
            y = int((label_pos[i,1])/pixel_size)
        
            cv2.circle(label_img, (y,x), radius, 255, -1)
            cv2.circle(vis_label_img, (y,x), radius, colors[label], 1)

        imageio.imwrite(get_label_name(data_dir, data_idfn, label), label_img)

    imageio.imwrite(get_label_name(data_dir, data_idfn, 'vis'), vis_label_img)

    # #全像素
    # dpi = 300
    # fig = plt.figure(figsize=(haadf_measurement.array.shape[1]/dpi, haadf_measurement.array.shape[0]/dpi), dpi=dpi)
    # plt.imshow(haadf_measurement.array, cmap='gray', interpolation='none')
    
    # # 关闭坐标轴
    # plt.axis('off')
    
    # # 设置布局和保存
    # plt.gca().set_position([0, 0, 1, 1])
    # plt.savefig(get_pic_name(data_idfn), dpi=dpi, bbox_inches=0, pad_inches=0)
    
    # # 关闭图像以释放内存
    # plt.close()
    return 

def generate_sim(cnt, pixel_size, o_dopant=False):
    print('processing', pixel_size)
    # 定义项目的根目录
    project_dir = '/mnt/vepfs/fs_users/my/stem-learning/data/sim/dataset15/' 
    # 根据上面的变量定义，构建用于存放模拟生成数据的目录
    data_dir = project_dir + '{}/ps{:04d}/'.format(dataset_name, int(pixel_size*1000))
    # 如果目录不存在，则创建目录
    os.makedirs(data_dir, exist_ok=True)
    os.makedirs(data_dir+'metadata/', exist_ok=True)
    os.makedirs(data_dir+'png/', exist_ok=True)
    os.makedirs(data_dir+'label_vis/', exist_ok=True)
    os.makedirs(data_dir+'label_{}/'.format(single_vacancy_tag), exist_ok=True)
    os.makedirs(data_dir+'label_{}/'.format(double_vacancy_tag), exist_ok=True)
    if o_dopant:
        os.makedirs(data_dir+'label_{}/'.format(o_dopant_tag), exist_ok=True)

    prev_time = time.time()
    for i in range(2,cnt):
        print('start generating image ',i)
        data_idfn="ps{:04d}_{:03d}".format(int(pixel_size*1000),i)
        atoms = create_atoms(15) # 15, 0.01
        generate_defect(atoms, data_idfn, o_dopant, 0.1,data_dir=data_dir) # defect ratio=0.1
        # write(get_atom_name(data_dir, data_idfn, sim_tag), atoms)
        simulation(data_idfn, sim_tag, sampling_poten=0.06, C30=300000, num_configs=1, data_dir=data_dir)
        draw_pic(data_idfn, pixel_size, ps2radius[pixel_size], o_dopant, data_dir=data_dir)
        print('已完成:',i+1,'/',cnt)
        now_time = time.time()

        print('time {} s', now_time - prev_time)
        prev_time = now_time

# 0.049, 
# 0.065, 4 minutes(dataset 1), 72s (dataset 2)
# 0.081, 
# 0.1, 
# 0.13, 
ps2radius = {0.049:11, 0.065:9,0.081:7, 0.1:6, 0.13:4}

generate_sim(20, 0.049, False)

#generate_sim(50, 0.065, True)
#generate_sim(50, 0.049, True)
#generate_sim(50, 0.081, True)
#generate_sim(50, 0.1, True)
#generate_sim(50, 0.13, True)

# ps2radius = {0.049:15, 0.065:11, 0.1:7, 0.081:9, 0.13:6}

# dataset 1: c30 = 300000 sampling_poten = 0.06, vacuum = 1, scan_start= [1,1]
# dataset 2: c30 = 0, sampling_poten = 0.13,vacuum = 1, scan_start= [1,1]
# dataset 3: c30 = 0, sampling_poten = 0.13, defect ratio 0.2, o_dopant=True,vacuum = 1, scan_start= [1,1] 

# ps2radius = {0.049:15, 0.065:9, 0.1:7, 0.081:9, 0.13:6}

# dataset 4: vacuum = 0.8, scan_start=[0,0],c30 = 0, sampling_poten = 0.13,defect ratio 0.2, atoms.set_pbc([True, True, False])
# dataset 5: the same dataset 4, dopant true
# dataset 6: the same as dataset 4, defect ratio 0.1


# test repeat
# from PIL import Image
# img = np.asarray(Image.open('/mnt/vepfs/fs_users/yanhui/code/defect_identification/stem-learning/data/sim/dataset_4/MoS2/ps0065/png/ps0065_003.png'))#.convert('L'))
# repeat = np.zeros((img.shape[0]+30, img.shape[1]+30))
# repeat[:img.shape[0],:img.shape[1]] = img
# imageio.imwrite('3_no_repeat.png',repeat)
# repeat[img.shape[0]:,:img.shape[1]] = img[:30,:]
# repeat[:,img.shape[1]:] = repeat[:,:30]
# imageio.imwrite('3_repeat.png',repeat)