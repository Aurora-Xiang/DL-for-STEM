import logging
import os

import cv2
import imageio
import numpy as np
from DetectUtility import get_confidence, calc_bound
from matplotlib import pyplot as plt

font = cv2.FONT_HERSHEY_SIMPLEX

# moved here from evaluation.py to prevent circular import
# 将标注缺陷与识别缺陷作比较，找出识别结果与标注结果相匹配的缺陷
def detect_diff(label_center, evals_center, radius):
    match_list = []
    label_list = list(label_center)
    evals_list = list(evals_center)

# 遍历标注缺陷与识别缺陷
    for _ in range(len(label_list)):
        (lx, ly) = label_list.pop(0)
        match_found = False
        for k in range(len(evals_list)):
            (ex, ey) = evals_list[k]
            rsq = (lx - ex)*(lx - ex) + (ly - ey)*(ly - ey)
            # 若标注缺陷与识别缺陷圆心间距小于一定阈值则初步认为识别到标注缺陷(标注与识别匹配)
            if rsq <= 1.4*radius*radius:
                # 将匹配的两个圆心坐标分别从标注缺陷圆心数组和识别缺陷圆心数组中取出
                evals_list.pop(k)
                # 将两圆心连线中点作为匹配的缺陷对应圆心，将圆心加入列表中
                # match_coord = ((lx + ex)//2, (ly + ey)//2)
                # 需要还是用eval的位置，不然算出来的confidence会不相同，导致结论不同
                match_list.append((ex, ey))
                match_found = True
                break                   
        
        # 如果没有找到与标注缺陷对应的识别缺陷，则该标注缺陷未识别出，将取出的标注缺陷放回原列表的尾部
        if not match_found:
            label_list.append((lx, ly))
    # 最终返回的列表中，match_list为匹配成功(标注出且识别出)的缺陷圆心列表，label_list为标注出但未识别出的缺陷圆心列表（少识别），evals_list为识别到但未标注的缺陷圆心列表（多识别）
    return match_list, label_list, evals_list

def plot_evaluation_result(input_img, evals_img, label_img, match_list, evals_list, label_list, n_classes, save_dir, probability, radius = 11, plot_cut = False):

    logging.info(f'Visualizing results for image...')

    lx, ly = np.shape(input_img)

    fig, ax = plt.subplots(1,5,sharex=True, sharey=True, figsize=(28,12), dpi=200)
    ax[0].set_title('Input Image')
    ax[0].imshow(input_img, cmap='gray')

    ax[3].set_title('Label')
    ax[3].imshow(label_img, vmin=0, vmax=n_classes)

    ax[4].set_title('Prediction')
    ax[4].imshow(evals_img, vmin=0, vmax=n_classes)

    
    # res_img = input_img
    res_img_1 = cv2.cvtColor(input_img, cv2.COLOR_GRAY2BGR)
    res_img_2 = cv2.cvtColor(input_img, cv2.COLOR_GRAY2BGR)
    res_img_all = cv2.cvtColor(input_img, cv2.COLOR_GRAY2BGR)
    res_img_fill = cv2.cvtColor(input_img, cv2.COLOR_GRAY2BGR)

    for center in match_list:
        predict_probs = get_confidence(center, radius, probability)
        predict_cls = np.argmax(predict_probs)
        # 可能evals的radius比较小，刚好错开一点
        xmin, ymin, xmax, ymax = calc_bound(center,radius*2, lx, ly)
        label_cls = label_img[xmin:xmax, ymin:ymax].max()
        string = ' '.join(list(map(str, np.round(predict_probs[1:], 2))))
        if predict_cls != label_cls: 
            if label_cls == 1:
                color = (255, 0, 255)   # 标注单缺陷预测错误，标紫色圆圈
                fill_coler = (255,0,0)
            elif label_cls == 2:
                color = (255, 255, 255) # 标注双缺陷预测错误，标白色圆圈
                fill_coler = (240,70,70)
            else:
                color = (255, 0, 0) # 标注为其他类型预测错误，标红色圆圈
                fill_coler = (240,70,70)
            cv2.putText(res_img_2, string, (center[1] + 10, center[0]-10), font, 0.4, (255, 255, 255))
            cv2.circle(res_img_2, (center[1], center[0]), radius, color, 1)
        else:
            color = (0, 128, 128)   # 预测正确，标青色圆圈
            if label_cls == 1:
                fill_color = (84,130,53)
            elif label_cls == 2:
                fill_color = (142,194,106)
            else:
                fill_color = (0,255,0) # TODO?
            cv2.putText(res_img_1, string, (center[1] + 10, center[0]-10), font, 0.4, (255, 255, 255))
            cv2.circle(res_img_1, (center[1], center[0]), radius, color, 1)
        cv2.circle(res_img_all, (center[1], center[0]), radius, fill_color, 1)
        cv2.circle(res_img_fill, (center[1], center[0]), radius, fill_color, -1)
    for center in evals_list:
        predict_probs = get_confidence(center, radius, probability)
        predict_cls = np.argmax(predict_probs)
        string = ' '.join(list(map(str, np.round(predict_probs[1:], 2))))
        if predict_cls == 1:
            color = (255,255,0) # 实际没有缺陷的地方预测为单缺陷，标黄色
            fill_color = (240,159,40)
        elif predict_cls == 2:
            color = (255,0,0)   # 实际没有缺陷的地方预测为双缺陷，标红色
            fill_color = (255,202,83)
        else:
            color = (255,0,255)   # 实际没有缺陷的地方预测为氧缺陷，标紫色
            fill_color = (255,202,83)
            
        cv2.putText(res_img_1, string, (center[1] + 10, center[0]-10), font, 0.4, (255, 255, 255))
        cv2.circle(res_img_1, (center[1], center[0]), radius, color, 1)
        cv2.circle(res_img_all, (center[1], center[0]), radius, fill_color, 1)
        cv2.circle(res_img_fill, (center[1], center[0]), radius, fill_color, -1)

    for center in label_list:
        label_cls = label_img[center[0], center[1]]
        predict_probs = get_confidence(center, radius, probability)
        string = ' '.join(list(map(str, np.round(predict_probs[1:], 2))))
        if label_cls == 1:
            fill_color = (47,85,151)
        elif label_cls == 2:
            fill_color = (0,112,192)
        else:
            fill_color = (0,112,192)

        cv2.putText(res_img_1, string, (center[1] + 10, center[0]-10), font, 0.4, (255, 255, 255))
        cv2.circle(res_img_1, (center[1], center[0]), radius, (0,255,0), 1)   # 没有预测出来的缺陷标绿色
        cv2.circle(res_img_all, (center[1], center[0]), radius, fill_color, 1)
        cv2.circle(res_img_fill, (center[1], center[0]), radius, fill_color, -1)

    ax[1].set_title('Accuracy1')
    ax[1].imshow(res_img_1)
    ax[2].set_title('Accuracy2')
    ax[2].imshow(res_img_2)
    plt.xlim([0,ly])
    plt.ylim([lx,0])

    os.makedirs(save_dir, exist_ok=True)

    plt.savefig("{}/detail_r{}.png".format(save_dir, radius))
    plt.close(fig)

    imageio.imwrite("{}/result_r{}_1.png".format(save_dir, radius), res_img_1)
    imageio.imwrite("{}/result_r{}_2.png".format(save_dir, radius), res_img_2)
    imageio.imwrite("{}/result_r{}_all.png".format(save_dir, radius), res_img_all)
    imageio.imwrite("{}/result_r{}_fill.png".format(save_dir, radius), res_img_fill)
    if plot_cut:
        cut_id = 0
        size = 256
        fig, ax = plt.subplots(1,5, sharex=True, sharey=True, figsize=(12, 4), dpi=100)
        plt.xlim([0,size])
        plt.ylim([size,0])
        ax[0].title.set_text("Input Image")
        ax[1].title.set_text("Accuracy1")
        ax[2].title.set_text("Accuracy2")
        ax[3].title.set_text("Label")
        ax[4].title.set_text("Prediction")

        for x in range(0, lx-size, size):
            for y in range(0, ly-size, size):
                ax[0].imshow(input_img[x:x+size,y:y+size], cmap='gray')
                ax[1].imshow(res_img_1[x:x+size,y:y+size], vmin=0, vmax=n_classes)
                ax[2].imshow(res_img_2[x:x+size,y:y+size], vmin=0, vmax=n_classes)
                ax[3].imshow(label_img[x:x+size,y:y+size], vmin=0, vmax=n_classes)
                ax[4].imshow(evals_img[x:x+size,y:y+size], vmin=0, vmax=n_classes)
                plt.savefig("{}/detail_r{}_cut_{}.png".format(save_dir, radius, cut_id))
                cut_id += 1
            if ly%size:
                ax[0].imshow(input_img[x:x+size,ly-size:ly], cmap='gray')
                ax[1].imshow(res_img_1[x:x+size,ly-size:ly], vmin=0, vmax=n_classes)
                ax[2].imshow(res_img_2[x:x+size,ly-size:ly], vmin=0, vmax=n_classes)
                ax[3].imshow(label_img[x:x+size,ly-size:ly], vmin=0, vmax=n_classes)
                ax[4].imshow(evals_img[x:x+size,ly-size:ly], vmin=0, vmax=n_classes)
                plt.savefig("{}/detail_r{}_cut_{}.png".format(save_dir, radius, cut_id))
                cut_id += 1

        if lx%size:
            for y in range(0, ly-size, size):
                ax[0].imshow(input_img[lx-size:lx,y:y+size], cmap='gray')
                ax[1].imshow(res_img_1[lx-size:lx,y:y+size], vmin=0, vmax=n_classes)
                ax[2].imshow(res_img_2[lx-size:lx,y:y+size], vmin=0, vmax=n_classes)
                ax[3].imshow(label_img[lx-size:lx,y:y+size], vmin=0, vmax=n_classes)
                ax[4].imshow(evals_img[lx-size:lx,y:y+size], vmin=0, vmax=n_classes)
                plt.savefig("{}/detail_r{}_cut_{}.png".format(save_dir, radius, cut_id))
                cut_id += 1
            if ly%size:
                ax[0].imshow(input_img[lx-size:lx,ly-size:ly], cmap='gray')
                ax[1].imshow(res_img_1[lx-size:lx,ly-size:ly], vmin=0, vmax=n_classes)
                ax[2].imshow(res_img_2[lx-size:lx,ly-size:ly], vmin=0, vmax=n_classes)
                ax[3].imshow(label_img[lx-size:lx,ly-size:ly], vmin=0, vmax=n_classes)
                ax[4].imshow(evals_img[lx-size:lx,ly-size:ly], vmin=0, vmax=n_classes)
                plt.savefig("{}/detail_r{}_cut_{}.png".format(save_dir, radius, cut_id))
                cut_id += 1            
        plt.close(fig)

def plot_mask(prediction, n_classes, save_file_name):
    predicion = (prediction/n_classes * np.iinfo(np.uint8).max).astype(np.uint8)
    imageio.imwrite(save_file_name, predicion)


def plot_circles_on_img(img, circles_list, radius, n_classes, save_dir, confidence, filename='prediction_on_img.png'):
    res_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colorbar = [(255,255,0), (255,0,0), (0,255,0)]
    for v in range(n_classes):
        for i in range(len(circles_list[v])):
            cv2.circle(res_img, (int(circles_list[v][i][1]), int(circles_list[v][i][0])), int(radius*1.4), colorbar[v], 2)
            # for paper
            # cv2.circle(res_img, (int(circles_list[v][i][1]), int(circles_list[v][i][0])), int(radius*1.5), colorbar[v], -1)

                        # cv2.circle(mask, (int(circle[0][1]), int(circle[0][0])), avg_radius, 255, 1)
            if len(confidence) > 0:
                string = ' '.join(list(map(str, np.round(confidence[v][i], 2))))
                cv2.putText(res_img, string, (int(circles_list[v][i][1] + 10), int(circles_list[v][i][0] - 10)), font, 0.4, (255, 255, 255))

    imageio.imwrite(os.path.join(save_dir, filename), res_img)


def plot_compare_img(img, evals_list, radius, lable_list, n_classes, save_dir, confidence, filename='compare_img.png'):
    res_img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    colorbar = [(255,255,0), (255,0,0), (0,255,255)] #亮青色表示氧掺杂
    # 圆圈画预测
    for v in range(n_classes):
        for i in range(len(evals_list[v])):
            cv2.circle(res_img, (int(evals_list[v][i][1]), int(evals_list[v][i][0])), int(radius*1.4), colorbar[v], 2)
            if len(confidence) > 0:
                string = ' '.join(list(map(str, np.round(confidence[v][i], 2))))
                cv2.putText(res_img, string, (int(evals_list[v][i][1] + 10), int(evals_list[v][i][0] - 10)), font, 0.4, (255, 255, 255))
    # 十字画label
    size = int(radius*1.4/2)
    for v in range(n_classes):
        for i in range(len(lable_list[v])):
            x = int(lable_list[v][i][1])
            y = int(lable_list[v][i][0])
            cv2.line(res_img, (x - size, y), (x + size, y), colorbar[v], 2)
            cv2.line(res_img, (x, y - size), (x, y + size), colorbar[v], 2)
            

    imageio.imwrite(os.path.join(save_dir, filename), res_img)

def plot_soft_prediction(probability, n_classes, save_dir):
    for i in range(1,n_classes):
        fig=plt.figure()
        ax = plt.axes()
        im = ax.imshow(probability[:, :, i], vmin=0, vmax=1, cmap='bwr')
        ax.set_xticks([])
        ax.set_yticks([])
        # 将colorbar的高度与图像对齐
        cax = fig.add_axes([ax.get_position().x1+0.01,ax.get_position().y0,0.02,ax.get_position().height])
        cbar = plt.colorbar(im, cax=cax) 
        # 设置colorbar的刻度位置和标签
        cbar.set_ticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        cbar.set_ticklabels(['0.0', '0.2', '0.4', '0.6', '0.8', '1.0'])
        file_name = f'class_{i}_probability.png'
        plt.savefig(os.path.join(save_dir,file_name))