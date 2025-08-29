import logging
import os
import sys

import DetectUtility
import plotUtils

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)


# 计算各项评价参数
def cal_metrics(TP, TN, FP, FN):
    TNR = -1 if (TN + FP) == 0 else TN/(TN + FP)
    TPR = -1 if (TP + FN) == 0 else TP/(TP + FN)

    recall    = -1 if (TP + FN)            == 0 else TP/(TP + FN)
    precision = -1 if (TP + FP)            == 0 else TP/(TP + FP)
    F1        = -1 if (recall + precision) <= 0 else 2*recall*precision/(recall + precision)
    bal_acc   = -1 if (TNR + TPR)          <= 0 else 0.5*(TNR + TPR)

    return TP, FP, FN, TN, recall, precision, F1, bal_acc

# 评价函数。根据标注结果与模型识别结果图像，在原图上绘制缺陷识别情况(少识别、多识别、识别正确、识别类别错误等)，并输出对识别结果的各项评价指标(准确率、召回率、F1等等)
def evaluate(input_img, evals_img, label_img, n_classes, probability = None, classtype = 0, sthresh=0.2, TN=0, bdy_coef=0.8, plot=False, save_dir="./"):
    # 获取人工标注与机器识别出的缺陷圆心列表

    conv_label_cen_list, radius, _ = DetectUtility.get_center_lists(label_img, n_classes, imgtype='label', sthresh=sthresh, bdy_coef=bdy_coef)
    conv_evals_cen_list, eval_radius, confidence = DetectUtility.get_center_lists(evals_img, n_classes, imgtype='evals', probability = probability, sthresh=sthresh, bdy_coef=bdy_coef)

    # label 没有缺陷
    # if radius == 0:
    radius = eval_radius
    # 将标注缺陷与识别缺陷作比较，找出识别结果与标注结果相匹配的缺陷
    # match_all_list为匹配成功(标注出且识别出)的缺陷圆心列表，label_all_list为标注出但未识别出的缺陷圆心列表（少识别），evals_all_list为识别到但未标注的缺陷圆心列表（多识别）

    label_cen_list = []
    evals_cen_list = []
    # classtype的值代表关注的缺陷类别，若为零则关注在所有缺陷类别上的识别效果

    cls_list = range(n_classes - 1) if classtype == 0 else [classtype-1]
    for i in cls_list:
        label_cen_list.extend(conv_label_cen_list[i])
        evals_cen_list.extend(conv_evals_cen_list[i])

    match_list, label_list, evals_list = plotUtils.detect_diff(label_cen_list, evals_cen_list, radius*2)

    TP = len(match_list)
    FP = len(evals_list)
    FN = len(label_list)
    
    # 在原图上绘制缺陷识别情况(少识别、多识别、识别正确、识别类别错误等)
    if plot:
        plotUtils.plot_evaluation_result(input_img, evals_img, label_img, match_list, evals_list, label_list, n_classes, save_dir, probability, radius=radius, plot_cut=False)

    # 返回对识别结果的各项评价指标(准确率、召回率、F1等等)
    return cal_metrics(TP, TN, FP, FN)

# 将评价指标信息记录在日志中
def log_evaluation_message(tag, TP, FP, FN, TN, recall, precision, F1, bal_acc):
    logging.info("{}:".format(tag))

    logging.info("TP: {}".format(TP))
    logging.info("FP: {}".format(FP))
    logging.info("FN: {}".format(FN))
    logging.info("TN: {}".format(TN))
    logging.info("")
    logging.info("precision: {}".format(precision))

    logging.info("recall:    {}".format(recall))
    logging.info("F1:        {}".format(F1))
    logging.info("bal_acc:   {}".format(bal_acc))
    logging.info('TP FP FN precision recall F1 bal_acc: {} {} {} {} {} {} {}'.format(TP, FP, FN, round(precision,2),  round(recall,2), round(F1,2), round(bal_acc,2)))
