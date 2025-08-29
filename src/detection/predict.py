import argparse
import json
import logging
import os
import sys

import imageio

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)

import cv2
import DetectionDataset
import DetectUtility
import evaluation
import numpy as np
import plotUtils
import torch
import torch.nn.functional as F
from detection_model import DetectionModel
from PIL import Image, ImageEnhance

from utils import commonUtility, dataUtils, fileUtils

#from generation.ucatit.UGATIT import *

# gan_ident = 'ucatit_it2'
# checkpoint_path = '/mnt/vepfs/fs_users/xiazhiyi/stem-learning/results/ucatit/square_cell/exp_65_sim_d4_65_padding/params_latest.pt'
# noise_func = ucatit_predict
# ucatit_model = load_ucatit_model(checkpoint_path,'sim')

def contrast_enhance(image, factor):
    image = dataUtils.normalizeAndConvert2uint8(image)
    image = Image.fromarray(image, 'L')

    contrast = ImageEnhance.Contrast(image)
    image_contrast = contrast.enhance(factor)
    return np.array(image_contrast)

label_list = ['label_cls2/label_1vacancy', 'label_cls2/label_2vacancy']
#label_list = ['label_1vacancy', 'label_2vacancy']

def predict_img(model,
                filename,
                file_type,
                device,
                pixel_size=0.0065,
                out_threshold=0.5,
                use_cell=False, 
                speed_up=False):
    
    if use_cell:
        print(filename, pixel_size)
        from generation.CellImage import CellImage
        from utils.cellUtils import (remove_crop_padding,
                                     remove_rotate_padding, rotate_image)

        step = 120
        if file_type == 'img':
            cellImage = CellImage(filename,'img', pixel_size, resized_cropped_h=256, resized_cropped_w=256)
        else:
            cellImage = CellImage(filename,'dm', resized_cropped_h=256, resized_cropped_w=256)
        #cellImage.vis()
        #cellImage.add_noise(ucatit_predict, ucatit_model,'./denoise')
        cnt = np.zeros((cellImage.resize_rotated_img.shape[0], cellImage.resize_rotated_img.shape[1],model.n_classes))
        cal_preds_img = np.zeros(cnt.shape)
        cal_prob_img = np.zeros(cnt.shape)
        for i in range(0,cellImage.cell_cnt, step):
            input_cuts, pos = cellImage.get_cropped_cells(i,step, True)
            #imageio.imwrite('cut.png',input_cuts[0])

            #input_cuts = [ucatit_predict(input_cut, ucatit_model) for input_cut in input_cuts]
            #imageio.imwrite('denoise_cut.png',input_cuts[0])
            if speed_up:
                input_cuts_processed = []
                pos_processed = []
                flag = 0

                for k in range(len(input_cuts)):
                    # if abs(np.degrees(cellImage.angle_rad)) % 180 > 45 and abs(np.degrees(cellImage.angle_rad)) % 180 < 135:
                    #     if k != 0 and abs(pos[k][2] - pos[k-1][2]) >= 0.1 * abs(pos[k][2] - pos[k][3]):
                    #         flag += 1
                    # elif abs(np.degrees(cellImage.angle_rad)) % 180 <= 45 and abs(np.degrees(cellImage.angle_rad)) % 180 >= 135:
                    #     if k != 0 and abs(pos[k][0] - pos[k-1][0]) >= 0.1 * abs(pos[k][0] - pos[k][1]):
                    #         flag += 1
                    
                    if k != 0 and abs(pos[k][2] - pos[k-1][2]) >= 0.1 * abs(pos[k][2] - pos[k][3]):
                        flag += 1

                    if k % 3 == 0 and flag % 4 == 0:
                        input_cuts_processed.append(DetectionDataset.preprocess(input_cuts[k]))
                        pos_processed.append(pos[k])

                input_cuts = input_cuts_processed
                pos = pos_processed        
            
            else:
                input_cuts = [DetectionDataset.preprocess(input_cut) for input_cut in input_cuts] 

            input_cuts = [input_cut[np.newaxis, ...] for input_cut in input_cuts] # list of (classes, n ,n)

            data = np.stack(tuple(input_cuts), axis=0)
            with torch.no_grad():
                data = torch.as_tensor(data.copy()).float().contiguous().to(device)
                out = model(data)   #(batch, class, n, n)
                out = out.softmax(dim=1)
                preds = F.one_hot(out.argmax(dim=1), model.n_classes).float().detach().cpu().numpy() # (batch, n, n, class)
                #preds = np.transpose(input_cuts, (0, 2, 3, 1))
                # a = np.argmax(preds[0,:,:,:], axis=2)
                # imageio.imwrite('predict.png',a)
                # imageio.imwrite('input.png',input_cuts[0][0,:,:])

                prob = out.permute(0, 2, 3, 1).float().detach().cpu().numpy()   # (batch, n, n, class)
                for j in range(len(input_cuts)):
                    cut_boundary, original_img_boundary = remove_crop_padding((256,256), cellImage.resize_rotated_img.shape, pos[j][0], pos[j][1],pos[j][2], pos[j][3])
                    cut_pred = preds[j, cut_boundary[0]:cut_boundary[1],cut_boundary[2]:cut_boundary[3],:]

                    cal_preds_img[original_img_boundary[0]:original_img_boundary[1], original_img_boundary[2]:original_img_boundary[3],:] += cut_pred   
                    cut_prob = prob[j, cut_boundary[0]:cut_boundary[1],cut_boundary[2]:cut_boundary[3],:]
                    cal_prob_img[original_img_boundary[0]:original_img_boundary[1], original_img_boundary[2]:original_img_boundary[3],:] += cut_prob   

                    cnt[original_img_boundary[0]:original_img_boundary[1], original_img_boundary[2]:original_img_boundary[3],:] += 1   

        if np.min(cnt) == 0:
            cnt[cnt==0] += 1
        cal_preds_img = cal_preds_img/cnt  
        cal_prob_img = cal_prob_img/cnt                              

        prediction = cv2.resize(cal_preds_img, (cellImage.rotated_img.shape[1], cellImage.rotated_img.shape[0]))
        probability = cv2.resize(cal_prob_img, (cellImage.rotated_img.shape[1], cellImage.rotated_img.shape[0]))

        prediction, _ = rotate_image(prediction, -cellImage.angle_rad)
        probability, _ = rotate_image(probability, -cellImage.angle_rad)

        prediction = remove_rotate_padding(prediction, cellImage.img_shape)
        probability = remove_rotate_padding(probability, cellImage.img_shape)

        prediction = np.argmax(probability, axis=2)

    else:
        input_img = dataUtils.read_file(filename, type)

        (size_x, size_y) = input_img.shape

        (lx, ly) = (256, 256)
        (sx, sy) = (256, 256) # stride 

        input_cuts = commonUtility.cut_data(input_img, lx, ly, (sx, sy), standardize=False, cover_all=True)

        input_cuts = [DetectionDataset.preprocess(input_cut) for input_cut in input_cuts] 

        # avg
        # outputs = []
        # for k in range(4):
        #     print(k)
        #     rot_images = [np.rot90(input_cut, k) for input_cut in input_cuts] 
        #     rot_images = [rot_image[np.newaxis, ...] for rot_image in rot_images] # list of (classes, n ,n)
        #     data = np.stack(tuple(rot_images), axis=0)
        #     data = torch.as_tensor(data.copy()).float().contiguous().to(device)

        #     with torch.no_grad():
        #         output_rotateds = model(data)
        #         output_rotateds = output_rotateds.float().detach().cpu().numpy()
        #     output_batch = np.array([np.rot90(output_rotated,-k,axes=(1,2)) for output_rotated in output_rotateds])
        #     outputs.append(output_batch)
        # averaged_outputs = sum(outputs) / 4.0
        # preds = np.argmax(averaged_outputs, axis=1)

        # preds = F.one_hot(torch.from_numpy(preds),model.n_classes).numpy()

        # prediction = commonUtility.stitch(size_x, size_y, sx, sy, preds) #(n,n,class)
        # prediction = np.argmax(prediction, axis=2)

        input_cuts = [input_cut[np.newaxis, ...] for input_cut in input_cuts] # list of (classes, n ,n)
        
        data = np.stack(tuple(input_cuts), axis=0)
        with torch.no_grad():
            data = torch.as_tensor(data.copy()).float().contiguous().to(device)
            out = model(data)   #(batch, class, n, n)
            out = out.softmax(dim=1)
            preds = F.one_hot(out.argmax(dim=1), model.n_classes).float().detach().cpu().numpy() # (batch, n, n, class)
            prob = out.permute(0, 2, 3, 1).float().detach().cpu().numpy()   # (batch, n, n, class)
            prediction = commonUtility.stitch(size_x, size_y, sx, sy, preds) #(n,n,class)
            probability = commonUtility.stitch(size_x, size_y, sx, sy, prob) #(n, n, class)

        prediction = np.argmax(prediction, axis=2)

    return prediction, probability


def get_args():
    parser = argparse.ArgumentParser(description='Predict masks from input images')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the file in which the model is stored')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+', help='Filenames of input images', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', help='Output folder')
    parser.add_argument('--viz', '-v', action='store_true', default=False,
                        help='Visualize the images as they are processed')
    parser.add_argument('--no-save', '-n', action='store_true', help='Do not save the output masks')
    parser.add_argument('--mask-threshold', '-t', dest='mask_threshold', type=float, default=0.5,
                        help='Minimum probability value to consider a mask pixel white')
    parser.add_argument('--scale', '-s', type=float, default=0.5,
                        help='Scale factor for the input images')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--eval', '-e', action='store_true', default=False, help='Run evaluate based on labels')
    parser.add_argument('--classes', '-c', type=int, default=3, help='Number of classes')
    parser.add_argument('--model-type', dest='model_type', type=str, default='unet', help='Model type, unet and fcn are supported now')
    parser.add_argument('--average', '-a', action='store_true', default=False, help='Average')
    parser.add_argument('--use-cell', '-u', action='store_true', default=False, help='Use cell or not, default is False')
    parser.add_argument('--speed-up', '-sp', action='store_true', default=False, help='Speed up or not, default is False')
    parser.add_argument('--pixel-size', '-p', type=float, default=0.0065,
                        help='Pixel size for the input images')

    return parser.parse_args()
img2pixel_size = {'1-HAADF': 0.0065, '2-HAADF': 0.0065, '3-HAADF': 0.0049, 'Bad-13-HAADF-ps0130':0.013, 'Bad-14-HAADF-1-ps0130':0.013, 'Bad-14-HAADF-2-ps0130':0.013}
if __name__ == '__main__':

    args = get_args()
    os.makedirs(args.output, exist_ok=True)

    logging.basicConfig(level=logging.INFO, 
                        filename=os.path.join(args.output, 'result.log'),
                        filemode='a',
                        format='%(levelname)s: %(message)s')
    logging.info("")
    logging.info('***** Starting predict *****')
    #logging.info(f'***** Configuration: normalized on whole image *****')
    logging.info(f'***** Configuration: normalized for each patch *****')

    in_files = args.input

    model = DetectionModel(args.model_type, args.classes)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Loading model {args.model}')
    logging.info(f'Using device {device}')

    model.to(device=device)
    state_dict = torch.load(args.model, map_location=device)
    mask_values = state_dict.pop('mask_values', [0, 1, 2])
    model.load_state_dict(state_dict)
    model.eval()

    logging.info('Model loaded!')
    
    TP_stat, FP_stat, FN_stat, TN_stat = 0,0,0,0

    for i, filename in enumerate(in_files):
        logging.info(f'Predicting image {filename} ...')
        if 'dm' in filename:
            type ='dm'
        else:
            type = 'img'
        img = dataUtils.read_file(filename, type)

        prediction, probability = predict_img(model=model,
                           filename=filename,
                           file_type = type,
                           pixel_size=1,
                           out_threshold=args.mask_threshold,
                           device=device,
                           use_cell=args.use_cell, 
                           speed_up=args.speed_up)
        
        save_dir = os.path.join(args.output, fileUtils.getFileNameWithoutExtension(filename))
        
        conv_evals_list, radius, confidence_list = DetectUtility.get_center_lists(prediction, model.n_classes, imgtype='evals', probability=probability)

        if args.viz:
            os.makedirs(save_dir, exist_ok=True)

            plotUtils.plot_mask(prediction, model.n_classes, os.path.join(save_dir, 'prediction_raw.png'))
            plotUtils.plot_soft_prediction(probability, model.n_classes, save_dir)
            plotUtils.plot_circles_on_img(img, conv_evals_list, radius, model.n_classes-1, save_dir, [])

        result = {'center': conv_evals_list, 'radius': radius, 'confidence': confidence_list}
        with open("{}/result.json".format(save_dir), "w") as file:
            json.dump(result, file)

        if args.eval:
            label_files = [os.path.join(fileUtils.getDirName(fileUtils.getDirName(filename)), label, fileUtils.getFileName(filename)) for label in label_list]
            label_img = np.argmax(DetectUtility.create_label_from_files(label_files, tol=args.mask_threshold), axis=2)


            # 参考SAC论文在一张图片中绘制两种图案
            conv_evals_list, radius, confidence_list = DetectUtility.get_center_lists(prediction, model.n_classes, imgtype='evals', probability=probability)
            conv_label_list, _, _ = DetectUtility.get_center_lists(label_img, model.n_classes, imgtype='label')
            plotUtils.plot_compare_img(img, conv_evals_list, radius, conv_label_list, model.n_classes-1, save_dir, [], filename='compare_img.png')
            plotUtils.plot_compare_img(img, conv_evals_list, radius, conv_label_list, model.n_classes-1, save_dir, confidence_list, filename='compare_img_confidence.png')

            for classtype in range(1, args.classes):
                TP, FP, FN, TN, recall, precision, F1, bal_acc = evaluation.evaluate(img, prediction, label_img, model.n_classes, probability, classtype=classtype, 
                                                            TN=0, plot=False, save_dir=save_dir)
                evaluation.log_evaluation_message('class type {}'.format(classtype), TP, FP, FN, TN, recall, precision, F1, bal_acc)


            TP, FP, FN, TN, recall, precision, F1, bal_acc = evaluation.evaluate(img, prediction, label_img, model.n_classes, probability, 
                                                        TN=0, plot=args.viz, save_dir=save_dir)
            evaluation.log_evaluation_message('ALL', TP, FP, FN, TN, recall, precision, F1, bal_acc)

            TP_stat += TP
            FP_stat += FP
            FN_stat += FN
            TN_stat += TN 

    TP, FP, FN, TN, recall, precision, F1, bal_acc = evaluation.cal_metrics(TP_stat, TN_stat, FP_stat, FN_stat)
    evaluation.log_evaluation_message('####  summary ####', TP, FP, FN, TN, recall, precision, F1, bal_acc)