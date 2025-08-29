

import numpy as np

type2extensions = {
    'tif':['tif','tiff'],
    'img':['png','jpeg','jpg'],
    'npy':['npy'],
    'dm':['dm4', 'dm3']
}

def get_extensions_by_type(file_type):
    return type2extensions[file_type]


    
def stitch(nx, ny, sx, sy, cuts):
    """_summary_
    Modified stitch function for better performance while processing larger image

    Args:
        nx (_type_): images size
        ny (_type_): image size
        sx (_type_): stride size
        sy (_type_): stride size
        cuts (_type_): cuts of image

    Returns:
        _type_: _description_
    """

    # lx, ly: the cut size
    (_, lx, ly, num_class) = np.shape(cuts)

    x_list = np.arange(0, nx - lx + 1, sx)
    y_list = np.arange(0, ny - ly + 1, sy)
    if x_list[-1]+lx < nx:
        x_list = np.append(x_list, nx-lx)
    if y_list[-1]+ly < ny:
        y_list = np.append(y_list, ny-ly)

    Nx = len(x_list)
    final_img = np.zeros((nx, ny, num_class))
    cnt = np.zeros((nx, ny, num_class))
    for idx, img in enumerate(cuts):
        i = idx % Nx
        j = idx //Nx
        final_img[x_list[i]:x_list[i] + lx,  y_list[j]:y_list[j] + ly, :] += img   
        cnt[x_list[i]:x_list[i] + lx,  y_list[j]:y_list[j] + ly,:] += 1   
    return final_img/cnt

def get_avg_pred(model, image):
    (lx, ly, _) = image.shape
    rot_images  = np.array([ np.rot90(image, k) for k in range(4) ])
    flip_images = np.array([ np.fliplr(r_image) for r_image in rot_images ])

    pred_rots  = model(rot_images)
    pred_flips = model(flip_images)

    pred_rots  = np.reshape(pred_rots , [4, lx, ly, pred_rots.shape[-1]])
    pred_flips = np.reshape(pred_flips, [4, lx, ly, pred_flips.shape[-1]])

    pred_1 = [ np.rot90(pred_rots[k], -k)             for k in range(4) ]
    pred_2 = [ np.rot90(np.fliplr(pred_flips[k]), -k) for k in range(4) ]

    preds = pred_1 + pred_2

    return sum(preds)/8.0

def cut_data(data, lx, ly, stride=(1, 1), standardize=False, cover_all = False):
    """
    cuts up the data into pieces with dimension lx-by-ly
    data = 2-dimensional array with integer elements ranging from 0 to num_classes-1
    """
    data_shape = np.shape(data)
    (nx, ny) = (data_shape[0], data_shape[1])
    (sx, sy) = stride

    if lx > nx or ly > ny or sx > nx or sy > ny:
        print("Error: cut dimensions are bigger than the image")
        print(lx, ly)
        exit()

    x_list = np.arange(0, nx - lx + 1, sx)
    y_list = np.arange(0, ny - ly + 1, sy)
    if cover_all:
        if x_list[-1]+lx < nx:
            x_list = np.append(x_list, nx-lx)
        if y_list[-1]+ly < ny:
            y_list = np.append(y_list, ny-ly)
            
    cut_data = [ data[i:i+lx,j:j+ly] for j in y_list for i in x_list]

    if standardize:
        cut_data = [(x - np.mean(x))/np.std(x) for x in cut_data]

    return np.array(cut_data)




# def save_as_png(data, save_dir, file_name):
#     data = flatten_channels(data)
#     array = (data - data.min()) / data.ptp() * np.iinfo(np.uint8).max
#     array = array.astype(np.uint8)
#     array = np.rot90(array, k=-1)
#     array = np.fliplr(array)
#     os.makedirs(save_dir, exist_ok=True)
#     file_path = '{}/{}.png'.format(save_dir, file_name)
#     imageio.imwrite(file_path, array.T)
#     return file_path


# def show_label(image, label, save_dir):
    
#     plt.figure(figsize=(15, 5),dpi=200) #显示图像
#     plt.subplot(1,3,1)
#     plt.imshow(image, cmap='gray')
#     edges = cv2.Canny(label, 10, 300)
#     plt.subplot(1,3,2)
#     plt.imshow(label)

#     #circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, 1, minDist=5)

#     circles = cv2.HoughCircles(edges, cv2.HOUGH_GRADIENT, 1, minDist=10, param1=100, param2=5, minRadius=1, maxRadius=10)
#     print(circles.shape)
#     bgr_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

#     radius_list = []
#     if circles is not None:
#         for circle in circles[0, :]:
#             radius = int(circle[2])
#             radius_list.append(radius)
#         print(sum(radius_list)/len(radius_list))
#         print(int(sum(radius_list)/len(radius_list)))
#         avg_radius = int(sum(radius_list)/len(radius_list))+1
#         print('radius', avg_radius)
#         for circle in circles[0, :]:
#             center = (int(circle[0]), int(circle[1]))
#             cv2.circle(bgr_image, center, avg_radius, (0,255,0), 1)
#     plt.subplot(1,3,3)
#     plt.imshow(bgr_image)

#     os.makedirs(save_dir, exist_ok=True)
#     imageio.imwrite('{}/image_label.png'.format(save_dir), bgr_image)
#     plt.savefig('{}/image_label_all.png'.format(save_dir))
#     imageio.imwrite('{}/image_label_cut.png'.format(save_dir), bgr_image[0:255,0:255])
#     imageio.imwrite('{}/image_cut.png'.format(save_dir), image[0:255,0:255])



