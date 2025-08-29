import argparse
import logging
import os
import sys
from pathlib import Path

import imageio
import plotUtils
import torch
import torch.nn.functional as F
import torch.optim as optim
from detection_model import DetectionModel
# from evaluate import evaluate
from DetectionDataset import DetectionDataset
from loss import *
from loss import dice_coeff, multiclass_dice_coeff
from torch import optim
from torch.optim.lr_scheduler import StepLR
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm
from PIL import Image
import wandb

basedir = os.path.dirname(os.path.dirname(__file__))
sys.path.append(basedir)
from utils import dataUtils

label_list = ['label_z0', 'label_z1', 'label_z2', 'label_z3', 'label_z4', 'label_z5', 'label_z6']


detect_dir = Path('/vepfs/fs_users/chenxiang/atoms-detection/data/gan/ADC05')
gan_name = 'gan_result/simcrop600_gauss0.05/image/'
sim_name = 'gan_prep/simcrop600/image/'
label_name = 'gan_prep/simcrop600/'
gan_images_path = os.path.join(detect_dir, gan_name)
sim_images_path = os.path.join(detect_dir, sim_name)
labels_paths = [os.path.join(detect_dir, label_name, label) for label in label_list]

@torch.inference_mode()
def validate(model, dataloader, device, amp):
    model.eval()
    num_val_batches = len(dataloader)
    dice_score = 0

    # iterate over the validation set
    with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
        for batch in tqdm(dataloader, total=num_val_batches, desc='Validation round', unit='batch', leave=False):
            image, mask_true = batch['image'], batch['mask']

            # move images and labels to correct device and type
            image = image.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
            mask_true = mask_true.to(device=device, dtype=torch.long)

            # predict the mask
            mask_pred = model(image)

            if model.n_classes == 1:
                assert mask_true.min() >= 0 and mask_true.max() <= 1, 'True mask indices should be in [0, 1]'
                mask_pred = (F.sigmoid(mask_pred) > 0.5).float()
                # compute the Dice score
                dice_score += dice_coeff(mask_pred, mask_true, reduce_batch_first=False)
            else:
                assert mask_true.min() >= 0 and mask_true.max() < model.n_classes, 'True mask indices should be in [0, n_classes)'
                # convert to one-hot format
                mask_true = F.one_hot(mask_true, model.n_classes).permute(0, 3, 1, 2).float() # (batch, n, n) -> (batch, n, n, classes) -> (batch, classes, n, n)
                mask_pred = F.one_hot(mask_pred.argmax(dim=1), model.n_classes).permute(0, 3, 1, 2).float() # （batch, classes, n ,n) -> (batch, n, n) -> 
                # compute the Dice score, ignoring background
                dice_score += multiclass_dice_coeff(mask_pred[:, 1:], mask_true[:, 1:], reduce_batch_first=False)

    model.train()
    return dice_score / max(num_val_batches, 1)

def train_model(
        model,
        device,
        class_weight,
        source_weight,
        augment,        
        epochs: int = 25,
        batch_size: int = 30,
        learning_rate: float = 0.01,
        val_percent: float = 0.1,
        save_checkpoint: bool = True,
        img_scale: float = 1,
        amp: bool = False,
        weight_decay: float = 1e-8,
        momentum: float = 0.999,
        gradient_clipping: float = 1.0,
):
    # 1. Create dataset
    logging.info({'gan image path:', gan_images_path})
    logging.info({'sim image path:', sim_images_path})
    dataset = DetectionDataset(gan_images_path, sim_images_path, labels_paths, source_weight, augment)

    # 2. Split into train / validation partitions
    n_val = int(len(dataset) * val_percent)
    n_train = len(dataset) - n_val
    train_set, val_set = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(0))

    # 3. Create data loaders
    loader_args = dict(batch_size=batch_size, num_workers=os.cpu_count(), pin_memory=True)
    train_loader = DataLoader(train_set, shuffle=True, **loader_args)
    val_loader = DataLoader(val_set, shuffle=False, drop_last=True, **loader_args)

    # (Initialize logging)
    experiment = wandb.init(project='Detection', resume='allow', anonymous='must')
    experiment.config.update(
        dict(epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
             val_percent=val_percent, save_checkpoint=save_checkpoint, img_scale=img_scale, amp=amp)
    )
    scheduler_step = 100
    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {learning_rate}
        Training size:   {n_train}
        Validation size: {n_val}
        Checkpoints:     {save_checkpoint}
        Device:          {device.type}
        Images scaling:  {img_scale}
        Mixed Precision: {amp}
        optimizer:       Adam
        scheduler:       StepLR
        scheduler step:  {scheduler_step}
    ''')

    # 4. Set up the optimizer, the loss, the learning rate scheduler and the loss scaling for AMP

    optimizer = optim.Adam(model.parameters(), lr=learning_rate) # lr 0.01

    # optimizer = optim.RMSprop(model.parameters(),
    #                          lr=learning_rate, weight_decay=weight_decay, momentum=momentum, foreach=True) # lr 1e-5
    # scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'max', patience=5, verbose=True)  # goal: maximize Dice score, 如果5个周期dice score 没有明显变化则改变学习率
    scheduler = StepLR(optimizer, step_size=scheduler_step, gamma=0.1) # 基于固定步长的学习率调整策略

    grad_scaler = torch.cuda.amp.GradScaler(enabled=amp)
    criterion = mixed_loss
    class_weight=torch.tensor(class_weight).to(device=device, dtype=torch.float32)
    global_step = 0

    # criterion = my_loss
    
    # 选择一个固定的图像进行可视化
    batch = val_set[0]  # 假设dataset是你的数据集，这里取第一张图像作为固定图像
    fixed_image = batch['image']
    fixed_label = batch['mask']
    fixed_label = fixed_label.numpy()
    fixed_image_np = dataUtils.normalizeAndConvert2uint8(fixed_image.numpy()[0,:,:])

    plotUtils.plot_mask(fixed_label, model.n_classes, os.path.join(dir_checkpoint, 'validate_label.png'))
    imageio.imwrite(os.path.join(dir_checkpoint, 'validate_img.png'), fixed_image_np)
    fixed_image = fixed_image.unsqueeze(0).to(device)  # 添加batch维度并将图像移动到设备上
    
    # 5. Begin training
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0
        with tqdm(total=n_train, desc=f'Epoch {epoch}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                images, true_masks = batch['image'], batch['mask']

                assert images.shape[1] == model.n_channels, \
                    f'Network has been defined with {model.n_channels} input channels, ' \
                    f'but loaded images have {images.shape[1]} channels. Please check that ' \
                    'the images are loaded correctly.'

                images = images.to(device=device, dtype=torch.float32, memory_format=torch.channels_last)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                # 使用autocast上下文管理器执行前向传播，自动选择合适的精度
                with torch.autocast(device.type if device.type != 'mps' else 'cpu', enabled=amp):
                    masks_pred = model(images)
                    if model.n_classes == 1:
                        masks_pred = masks_pred.squeeze(1) #（batch, 1, n, n）
                        loss, criterion_loss_value, dice_loss_value, focal_loss_value = criterion(masks_pred, true_masks.float(),true_masks.float(), class_weight, multiclass=False)
                    else:
                        loss, criterion_loss_value, dice_loss_value, focal_loss_value = criterion(masks_pred, 
                                         true_masks, 
                                         F.one_hot(true_masks, model.n_classes).permute(0, 3, 1, 2).float(),
                                         class_weight,
                                         multiclass=True)

                optimizer.zero_grad(set_to_none=True) # 清空之前计算的梯度
                grad_scaler.scale(loss).backward() # 使用GradScaler进行梯度缩放，计算梯度
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                grad_scaler.step(optimizer) # 更新模型参数，根据缩放后的梯度更新权重
                grad_scaler.update() # 更新缩放器状态

                pbar.update(images.shape[0])
                global_step += 1
                epoch_loss += loss.item()
                experiment.log({
                    'train loss': loss.item(),
                    'criterion_loss': criterion_loss_value.item(),
                    'dice_loss': dice_loss_value.item(),
                    'focal_loss': focal_loss_value.item(),
                    'step': global_step,
                    'epoch': epoch
                })
                pbar.set_postfix(**{'loss (batch)': loss.item()})
                logging.info({
                    'train loss': loss.item(),
                    'step': global_step,
                    'epoch': epoch
                })

                # Evaluation round
                division_step = (n_train // (5 * batch_size)) # 945 // 150 = 6
                if division_step > 0:
                    if global_step % division_step == 0:
                        histograms = {}
                        for tag, value in model.named_parameters():
                            tag = tag.replace('/', '.')
                            if not (torch.isinf(value) | torch.isnan(value)).any():
                                histograms['Weights/' + tag] = wandb.Histogram(value.data.cpu())
                            if  not (torch.isinf(value.grad) | torch.isnan(value.grad)).any():
                                histograms['Gradients/' + tag] = wandb.Histogram(value.grad.data.cpu())

                        val_score = validate(model, val_loader, device, amp)
                        scheduler.step()   # optimizer的学习率 变为scheduler计算出来的学习率
                        #scheduler.step(val_score)

                        logging.info({
                            'epoch': epoch,
                            'step': global_step,
                            'learning rate': optimizer.param_groups[0]['lr']

                        })
                        logging.info('Validation Dice score: {}'.format(val_score))
                        try:
                            experiment.log({
                                'learning rate': optimizer.param_groups[0]['lr'],
                                'validation Dice': val_score,
                                'images': wandb.Image(images[0].cpu()),
                                'masks': {
                                    'true': wandb.Image(true_masks[0].float().cpu()),
                                    'pred': wandb.Image(masks_pred.argmax(dim=1)[0].float().cpu()),
                                },
                                'step': global_step,
                                'epoch': epoch,
                                **histograms
                            })
                        except:
                            pass

        if save_checkpoint:
            Path(dir_checkpoint).mkdir(parents=True, exist_ok=True)
            state_dict = model.state_dict()
            state_dict['mask_values'] = dataset.mask_values
            torch.save(state_dict, str(dir_checkpoint / 'checkpoint_epoch_{}.pth'.format(epoch)))
            logging.info(f'Checkpoint {epoch} saved!')

            # 每个epoch结束时，显示结果
            with torch.no_grad():
                output = model(fixed_image)
                prediction = output.argmax(dim=1).float().detach().cpu().numpy()
            plotUtils.plot_mask(prediction[0], model.n_classes, os.path.join(dir_checkpoint, 'validate_prediction_epoch_{}.png'.format(epoch)))


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks')
    parser.add_argument('--epochs', '-e', metavar='E', type=int, default=25, help='Number of epochs')
    parser.add_argument('--batch-size', '-b', dest='batch_size', metavar='B', type=int, default=30, help='Batch size')
    parser.add_argument('--learning-rate', '-l', metavar='LR', type=float, default=0.01,
                        help='Learning rate', dest='lr')
    parser.add_argument('--load', '-f', type=str, default=False, help='Load model from a .pth file')
    parser.add_argument('--scale', '-s', type=float, default=1, help='Downscaling factor of the images')
    parser.add_argument('--validation', '-v', dest='val', type=float, default=10.0,
                        help='Percent of the data that is used as validation (0-100)')
    parser.add_argument('--amp', action='store_true', default=False, help='Use mixed precision')
    parser.add_argument('--bilinear', action='store_true', default=False, help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=3, help='Number of classes')
    parser.add_argument('--model-type', dest='model_type', type=str, default='unet', help='Model type, unet and fcn are supported now')
    parser.add_argument('--run-name', dest='run_name', type=str, default='it5_new_dataset_1_it2', help='Run name')
    parser.add_argument('--class-weight', '-w', dest='class_weight', type=float, nargs='+', help='Weight of classes: [background, 1vacancy, 2vacancy]')
    parser.add_argument('--source-weight', '-sw', dest='source_weight', type=float, default=0.5, help='Weight of training sources: sim/(sim+gan)')
    parser.add_argument('--augment', action='store_true', default=False, help='Use data augment')

    return parser.parse_args()


if __name__ == '__main__':
    args = get_args()

    dir_checkpoint = Path('/vepfs/fs_users/chenxiang/atoms-detection/result/{}/{}/checkpoints'.format(args.model_type,args.run_name))
    # dir_checkpoint = Path('./results/detection/{}/train/{}/checkpoints'.format(args.model_type,args.run_name))
    os.makedirs(dir_checkpoint, exist_ok=True)

    logging.basicConfig(level=logging.INFO, 
                        filename=os.path.join(dir_checkpoint, 'training.log'),
                        filemode='a',
                        format='%(levelname)s: %(message)s')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')
    logging.info(f'Normalized data to [0,1]')
    # Change here to adapt to your data
    # n_channels=3 for RGB images
    # n_classes is the number of probabilities you want to get per pixel
    
    model = DetectionModel(args.model_type, args.classes)
    model = model.to(memory_format=torch.channels_last)

    logging.info(f'Network:\n'
                 f'\tModel type: {model.model_type}\n'
                 f'\t{model.n_channels} input channels\n'
                 f'\t{model.n_classes} output channels (classes)\n')

    if args.load:
        state_dict = torch.load(args.load, map_location=device)
        del state_dict['mask_values']
        model.load_state_dict(state_dict)
        logging.info(f'Model loaded from {args.load}')

    model.to(device=device)

    train_model(
            model=model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            device=device,
            img_scale=args.scale,
            val_percent=args.val / 100,
            amp=args.amp,
            class_weight=args.class_weight,
            source_weight=args.source_weight,
            augment=args.augment
        )