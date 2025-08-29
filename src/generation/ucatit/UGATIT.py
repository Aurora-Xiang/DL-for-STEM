import itertools
import time
import os
import random
from glob import glob
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
import torch.utils.tensorboard as tensorboardX
from torch.utils.data import DataLoader
from torchvision import transforms
from dataset import ImageFolder
from networks import ResnetGenerator, Discriminator, PatchGANDiscriminator, RhoClipper
from utils import RGB2BGR, tensor2numpy, denorm, normalize

class AddGaussianNoise:
    def __init__(self, mean=0., std=1., p=0.5):
        self.mean = mean
        self.std = std
        self.p = p

    def __call__(self, tensor):
        # Apply the noise with probability p
        if random.random() < self.p:
            return tensor + torch.randn(tensor.size()) * self.std + self.mean
        return tensor

    def __repr__(self):
        return self.__class__.__name__ + '(mean={0}, std={1}, p={2})'.format(self.mean, self.std, self.p)
    
class InstanceNormalize(object):
    def __init__(self):
        pass

    def __call__(self, img):
        min_value = torch.min(img)
        max_value = torch.max(img)
        normalized_image = (img - min_value) / (max_value - min_value)
        return normalized_image

def getfft(img_arr):
    w, h = img_arr.size()[2], img_arr.size()[3]
    reshaped = img_arr.view(-1, w, h)
    # Apply 2D FFT and shift the low-frequency components to the center
    fft_list = torch.fft.fftshift(torch.fft.fft2(reshaped))  

    # Get the real and imaginary parts of the FFT result
    re_list, im_list = fft_list.real, fft_list.imag

    # Compute the squared magnitudes
    f2_list = re_list * re_list + im_list * im_list

    # Clip the values to prevent overflow or underflow before taking the logarithm
    f2_list = torch.clamp(f2_list, 1e-36, 1e36)

    # Compute the log-magnitude squared and scale to log base 10
    result = torch.log(f2_list) / torch.log(torch.tensor(10.))
    result = result.view(img_arr.size())
    return result

class UGATIT(object) :
    def __init__(self, args):
        self.light = args.light

        if self.light :
            self.model_name = 'UGATIT_light'
        else :
            self.model_name = 'UGATIT'

        self.result_dir = Path(args.result_dir)
        for sub_data_dir in ['data_dir', 'trainA_dir', 'trainB_dir', 'testA_dir', 'testB_dir', 'inferA_dir', 'inferB_dir']:
            arg_dir = getattr(args, sub_data_dir)
            if arg_dir != '':
                setattr(self, sub_data_dir, Path(arg_dir))
            else:
                setattr(self, sub_data_dir, None)
        self.iteration = args.iteration
        self.decay_flag = args.decay_flag

        self.batch_size = args.batch_size
        self.print_freq = args.print_freq
        self.save_freq = args.save_freq

        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.ch = args.ch
        self.fft = True

        self.run_name = args.run_name

        """ Weight """
        self.adv_weight = args.adv_weight
        self.cycle_weight = args.cycle_weight
        self.identity_weight = args.identity_weight
        self.cam_weight = args.cam_weight

        """ Generator """
        self.n_res = args.n_res

        """ Discriminator """
        self.n_dis = args.n_dis
        self.img_size_x = args.img_size_x
        self.img_size_y = args.img_size_y
        self.img_ch = args.img_ch

        self.device = args.device
        self.benchmark_flag = args.benchmark_flag
        self.resume = args.resume

        """ Finetune """
        self.finetune_model_dir = args.finetune_model_dir

        if torch.backends.cudnn.enabled and self.benchmark_flag:
            print('set benchmark !')
            torch.backends.cudnn.benchmark = True

        print()

        print("##### Information #####")
        print("# light : ", self.light)
        print("# data_dir : ", self.data_dir)
        print("# batch_size : ", self.batch_size)
        print("# iteration per epoch : ", self.iteration)

        print()

        print("##### Generator #####")
        print("# residual blocks : ", self.n_res)

        print()

        print("##### Discriminator #####")
        print("# discriminator layer : ", self.n_dis)

        print()

        print("##### Weight #####")
        print("# adv_weight : ", self.adv_weight)
        print("# cycle_weight : ", self.cycle_weight)
        print("# identity_weight : ", self.identity_weight)
        print("# cam_weight : ", self.cam_weight)

    ##################################################################################
    # Model
    ##################################################################################

    def build_model(self):
        """ DataLoader """
        train_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            #transforms.RandomHorizontalFlip(),
            transforms.Resize((self.img_size_x, self.img_size_y)),
            #transforms.RandomCrop((self.img_size_x, self.img_size_y)),
            transforms.ToTensor(), # [0，255] to [0.0,1.0]
            InstanceNormalize(),
            transforms.Normalize(mean=0.5, std=0.5)
        ])

        train_sim_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            #transforms.RandomHorizontalFlip(),
            transforms.Resize((self.img_size_x, self.img_size_y)),
            #transforms.RandomCrop((self.img_size_x, self.img_size_y)),
            transforms.ToTensor(), # [0，255] to [0.0,1.0]
            AddGaussianNoise(0., 0.05, 1.0),  # Add Gaussian noise with mean=0, std=0.1, and probability=0.5
            InstanceNormalize(),
            transforms.Normalize(mean=0.5, std=0.5)
        ])
        test_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((self.img_size_x, self.img_size_y)),
            transforms.ToTensor(), 
            InstanceNormalize(),
            transforms.Normalize(mean=0.5, std=0.5)
        ])
        test_sim_transform = transforms.Compose([
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((self.img_size_x, self.img_size_y)),
            transforms.ToTensor(), 
            AddGaussianNoise(0., 0.05, 1.0),  # Add Gaussian noise with mean=0, std=0.1, and probability=0.5
            InstanceNormalize(),
            transforms.Normalize(mean=0.5, std=0.5)
        ])
        
        self.trainA = ImageFolder(os.path.join(self.data_dir, 'trainA*'), train_transform) if self.trainA_dir is None else \
                      ImageFolder(self.trainA_dir, train_transform)
        self.trainB = ImageFolder(os.path.join(self.data_dir, 'trainB*'), train_transform) if self.trainB_dir is None else \
                      ImageFolder(self.trainB_dir, train_transform)
        self.testA = ImageFolder(os.path.join(self.data_dir, 'testA*'), test_transform) if self.testA_dir is None else \
                      ImageFolder(self.testA_dir, train_transform)
        self.testB = ImageFolder(os.path.join(self.data_dir, 'testB*'), test_transform) if self.testB_dir is None else \
                      ImageFolder(self.testB_dir, train_transform)
        self.inferA = ImageFolder(os.path.join(self.data_dir, 'inferA*'), test_transform, ignore_no_data=True) if self.inferA_dir is None else \
                      ImageFolder(self.inferA_dir, train_transform)
        self.inferB = ImageFolder(os.path.join(self.data_dir, 'inferB*'), test_transform, ignore_no_data=True) if self.inferB_dir is None else \
                      ImageFolder(self.inferB_dir, train_transform)
        print('image cnt of train A sim', len(self.trainA.samples))
        print('image cnt of train B exp', len(self.trainB.samples))

        self.trainA_loader = DataLoader(self.trainA, batch_size=self.batch_size, shuffle=True)
        self.trainB_loader = DataLoader(self.trainB, batch_size=self.batch_size, shuffle=True)
        self.testA_loader = DataLoader(self.testA, batch_size=1, shuffle=False)
        self.testB_loader = DataLoader(self.testB, batch_size=1, shuffle=False)
        self.inferA_loader = DataLoader(self.inferA, batch_size=1, shuffle=False)
        self.inferB_loader = DataLoader(self.inferB, batch_size=1, shuffle=False)

        """ Define Generator, Discriminator """
        self.genA2B = ResnetGenerator(input_nc=self.img_ch, output_nc=self.img_ch, ngf=self.ch, n_blocks=self.n_res, img_size_x=self.img_size_x, img_size_y=self.img_size_y, light=self.light).to(self.device)
        self.genB2A = ResnetGenerator(input_nc=self.img_ch, output_nc=self.img_ch, ngf=self.ch, n_blocks=self.n_res, img_size_x=self.img_size_x, img_size_y=self.img_size_y, light=self.light).to(self.device)
        self.disGA = Discriminator(input_nc=self.img_ch, ndf=self.ch, n_layers=self.n_dis).to(self.device)
        self.disGB = Discriminator(input_nc=self.img_ch, ndf=self.ch, n_layers=self.n_dis).to(self.device)
        self.disLA = Discriminator(input_nc=self.img_ch, ndf=self.ch, n_layers=self.n_dis-2).to(self.device)
        self.disLB = Discriminator(input_nc=self.img_ch, ndf=self.ch, n_layers=self.n_dis-2).to(self.device)
        if self.fft:
            self.disfftA = PatchGANDiscriminator(input_nc=self.img_ch, ndf=self.ch, norm_layer=nn.InstanceNorm2d).to(self.device)
            self.disfftB = PatchGANDiscriminator(input_nc=self.img_ch, ndf=self.ch, norm_layer=nn.InstanceNorm2d).to(self.device)

        """ Define Loss """
        self.L1_loss = nn.L1Loss().to(self.device)
        self.MSE_loss = nn.MSELoss().to(self.device)
        self.BCE_loss = nn.BCEWithLogitsLoss().to(self.device)

        """ Trainer """
        if self.fft:
            self.G_optim = torch.optim.Adam(itertools.chain(
                                                self.genA2B.parameters(), 
                                                self.genB2A.parameters()
                                            ), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
            self.D_optim = torch.optim.Adam(itertools.chain(
                                                self.disGA.parameters(), self.disGB.parameters(), 
                                                self.disLA.parameters(), self.disLB.parameters(),
                                                self.disfftA.parameters(), self.disfftB.parameters()
                                            ), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
        else:
            self.G_optim = torch.optim.Adam(itertools.chain(
                                                self.genA2B.parameters(), 
                                                self.genB2A.parameters()
                                            ), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
            self.D_optim = torch.optim.Adam(itertools.chain(
                                                self.disGA.parameters(), self.disGB.parameters(), 
                                                self.disLA.parameters(), self.disLB.parameters()
                                            ), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)

        """ Define Rho clipper to constraint the value of rho in AdaILN and ILN"""
        self.Rho_clipper = RhoClipper(0, 1)

    def set_train(self):
        self.genA2B.train(), self.genB2A.train()
        self.disGA.train(), self.disGB.train()
        self.disLA.train(), self.disLB.train()
        if self.fft:
            self.disfftA.train(), self.disfftB.train()

    def set_eval(self):
        self.genA2B.eval(), self.genB2A.eval(), self.disGA.eval(), self.disGB.eval(), self.disLA.eval(), self.disLB.eval()
        if self.fft:
            self.disfftA.eval(), self.disfftB.eval()

    def train(self):
        writer = tensorboardX.SummaryWriter(os.path.join(self.result_dir, 'runs', self.run_name))
        self.set_train()

        start_iter = 1
        if self.resume:
            model_list = glob(os.path.join(self.result_dir, self.run_name, 'model', '*.pt'))
            if not len(model_list) == 0:
                model_list.sort()
                start_iter = int(model_list[-1].split('_')[-1].split('.')[0])
                self.load(self.result_dir / self.run_name /'model', start_iter)
                print(" [*] Load SUCCESS")
                if self.decay_flag and start_iter > (self.iteration // 2):
                    self.G_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2)) * (start_iter - self.iteration // 2)
                    self.D_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2)) * (start_iter - self.iteration // 2)

        # training loop
        print('training start !')
        start_time = time.time()
        for step in range(start_iter, self.iteration + 1):
            if self.decay_flag and step > (self.iteration // 2):
                self.G_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2))
                self.D_optim.param_groups[0]['lr'] -= (self.lr / (self.iteration // 2))

            try:
                real_A, _ = trainA_iter.next()
            except:
                trainA_iter = iter(self.trainA_loader)
                real_A, _ = trainA_iter.next()

            try:
                real_B, _ = trainB_iter.next()
            except:
                trainB_iter = iter(self.trainB_loader)
                real_B, _ = trainB_iter.next()

            real_A, real_B = real_A.to(self.device), real_B.to(self.device)

            # Update D
            self.D_optim.zero_grad()

            fake_A2B, _, _ = self.genA2B(real_A)
            fake_B2A, _, _ = self.genB2A(real_B)

            real_GA_logit, real_GA_cam_logit, _ = self.disGA(real_A)
            real_LA_logit, real_LA_cam_logit, _ = self.disLA(real_A)
            real_GB_logit, real_GB_cam_logit, _ = self.disGB(real_B)
            real_LB_logit, real_LB_cam_logit, _ = self.disLB(real_B)

            fake_GA_logit, fake_GA_cam_logit, _ = self.disGA(fake_B2A)
            fake_LA_logit, fake_LA_cam_logit, _ = self.disLA(fake_B2A)
            fake_GB_logit, fake_GB_cam_logit, _ = self.disGB(fake_A2B)
            fake_LB_logit, fake_LB_cam_logit, _ = self.disLB(fake_A2B)

            D_loss_A_fft, D_loss_B_fft = 0,0
            if self.fft:
                real_A_fft = getfft(real_A)
                real_B_fft = getfft(real_B)
                disc_real_A_fft = self.disfftA(real_A_fft)
                disc_real_B_fft = self.disfftB(real_B_fft)

                fake_B2A_fft = getfft(fake_B2A)
                fake_A2B_fft = getfft(fake_A2B)
                disc_fake_B2A_fft= self.disfftA(fake_B2A_fft)
                disc_fake_A2B_fft = self.disfftB(fake_A2B_fft)

                D_loss_A_fft = self.MSE_loss(disc_real_A_fft, torch.ones_like(disc_real_A_fft).to(self.device)) + self.MSE_loss(disc_fake_B2A_fft, torch.zeros_like(disc_fake_B2A_fft).to(self.device))
                D_loss_B_fft = self.MSE_loss(disc_real_B_fft, torch.ones_like(disc_real_B_fft).to(self.device)) + self.MSE_loss(disc_fake_A2B_fft, torch.zeros_like(disc_fake_A2B_fft).to(self.device))
            

            D_ad_loss_GA = self.MSE_loss(real_GA_logit, torch.ones_like(real_GA_logit).to(self.device)) + self.MSE_loss(fake_GA_logit, torch.zeros_like(fake_GA_logit).to(self.device))
            D_ad_cam_loss_GA = self.MSE_loss(real_GA_cam_logit, torch.ones_like(real_GA_cam_logit).to(self.device)) + self.MSE_loss(fake_GA_cam_logit, torch.zeros_like(fake_GA_cam_logit).to(self.device))
            D_ad_loss_LA = self.MSE_loss(real_LA_logit, torch.ones_like(real_LA_logit).to(self.device)) + self.MSE_loss(fake_LA_logit, torch.zeros_like(fake_LA_logit).to(self.device))
            D_ad_cam_loss_LA = self.MSE_loss(real_LA_cam_logit, torch.ones_like(real_LA_cam_logit).to(self.device)) + self.MSE_loss(fake_LA_cam_logit, torch.zeros_like(fake_LA_cam_logit).to(self.device))
            D_ad_loss_GB = self.MSE_loss(real_GB_logit, torch.ones_like(real_GB_logit).to(self.device)) + self.MSE_loss(fake_GB_logit, torch.zeros_like(fake_GB_logit).to(self.device))
            D_ad_cam_loss_GB = self.MSE_loss(real_GB_cam_logit, torch.ones_like(real_GB_cam_logit).to(self.device)) + self.MSE_loss(fake_GB_cam_logit, torch.zeros_like(fake_GB_cam_logit).to(self.device))
            D_ad_loss_LB = self.MSE_loss(real_LB_logit, torch.ones_like(real_LB_logit).to(self.device)) + self.MSE_loss(fake_LB_logit, torch.zeros_like(fake_LB_logit).to(self.device))
            D_ad_cam_loss_LB = self.MSE_loss(real_LB_cam_logit, torch.ones_like(real_LB_cam_logit).to(self.device)) + self.MSE_loss(fake_LB_cam_logit, torch.zeros_like(fake_LB_cam_logit).to(self.device))

            D_loss_A = self.adv_weight * (D_ad_loss_GA + D_ad_cam_loss_GA + D_ad_loss_LA + D_ad_cam_loss_LA + D_loss_A_fft) / 10.0
            D_loss_B = self.adv_weight * (D_ad_loss_GB + D_ad_cam_loss_GB + D_ad_loss_LB + D_ad_cam_loss_LB + D_loss_B_fft) / 10.0

            Discriminator_loss = D_loss_A + D_loss_B
            Discriminator_loss.backward()
            self.D_optim.step()

            writer.add_scalar('D/%s' % 'loss_A', D_loss_A.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'loss_B', D_loss_B.data.cpu().numpy(), global_step=step)  
            
            writer.add_scalar('D/%s' % 'D_ad_loss_GA', D_ad_loss_GA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_cam_loss_GA', D_ad_cam_loss_GA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_loss_LA', D_ad_loss_LA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_cam_loss_LA', D_ad_cam_loss_LA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_loss_A_fft', D_loss_A_fft.data.cpu().numpy(), global_step=step)  

            writer.add_scalar('D/%s' % 'D_ad_loss_GB', D_ad_loss_GB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_cam_loss_GB', D_ad_cam_loss_GB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_loss_LB', D_ad_loss_LB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_ad_cam_loss_LB', D_ad_cam_loss_LB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('D/%s' % 'D_loss_B_fft', D_loss_B_fft.data.cpu().numpy(), global_step=step)  

            # Update G
            self.G_optim.zero_grad()

            fake_A2B, fake_A2B_cam_logit, _ = self.genA2B(real_A)
            fake_B2A, fake_B2A_cam_logit, _ = self.genB2A(real_B)

            fake_A2B2A, _, _ = self.genB2A(fake_A2B)
            fake_B2A2B, _, _ = self.genA2B(fake_B2A)

            fake_A2A, fake_A2A_cam_logit, _ = self.genB2A(real_A)
            fake_B2B, fake_B2B_cam_logit, _ = self.genA2B(real_B)

            fake_GA_logit, fake_GA_cam_logit, _ = self.disGA(fake_B2A)
            fake_LA_logit, fake_LA_cam_logit, _ = self.disLA(fake_B2A)
            fake_GB_logit, fake_GB_cam_logit, _ = self.disGB(fake_A2B)
            fake_LB_logit, fake_LB_cam_logit, _ = self.disLB(fake_A2B)

            G_ad_loss_A_fft, G_ad_loss_B_fft = 0.0, 0.0
            if self.fft:
                fake_B2A_fft = getfft(fake_B2A)
                fake_A2B_fft = getfft(fake_A2B)
                disc_fake_B2A_fft= self.disfftA(fake_B2A_fft)
                disc_fake_A2B_fft = self.disfftB(fake_A2B_fft)

                G_ad_loss_A_fft = self.MSE_loss(disc_fake_B2A_fft, torch.ones_like(disc_fake_B2A_fft).to(self.device))
                G_ad_loss_B_fft = self.MSE_loss(disc_fake_A2B_fft, torch.ones_like(disc_fake_A2B_fft).to(self.device))


            G_ad_loss_GA = self.MSE_loss(fake_GA_logit, torch.ones_like(fake_GA_logit).to(self.device))
            G_ad_cam_loss_GA = self.MSE_loss(fake_GA_cam_logit, torch.ones_like(fake_GA_cam_logit).to(self.device))
            G_ad_loss_LA = self.MSE_loss(fake_LA_logit, torch.ones_like(fake_LA_logit).to(self.device))
            G_ad_cam_loss_LA = self.MSE_loss(fake_LA_cam_logit, torch.ones_like(fake_LA_cam_logit).to(self.device))
            G_ad_loss_GB = self.MSE_loss(fake_GB_logit, torch.ones_like(fake_GB_logit).to(self.device))
            G_ad_cam_loss_GB = self.MSE_loss(fake_GB_cam_logit, torch.ones_like(fake_GB_cam_logit).to(self.device))
            G_ad_loss_LB = self.MSE_loss(fake_LB_logit, torch.ones_like(fake_LB_logit).to(self.device))
            G_ad_cam_loss_LB = self.MSE_loss(fake_LB_cam_logit, torch.ones_like(fake_LB_cam_logit).to(self.device))

            G_recon_loss_A = self.L1_loss(fake_A2B2A, real_A)
            G_recon_loss_B = self.L1_loss(fake_B2A2B, real_B) * 0.
            G_recon_loss = (G_recon_loss_A + G_recon_loss_B)/2

            G_identity_loss_A = self.MSE_loss(fake_A2A, real_A)
            G_identity_loss_B = self.MSE_loss(fake_B2B, real_B)

            G_cam_loss_A = self.BCE_loss(fake_B2A_cam_logit, torch.ones_like(fake_B2A_cam_logit).to(self.device)) + self.BCE_loss(fake_A2A_cam_logit, torch.zeros_like(fake_A2A_cam_logit).to(self.device))
            G_cam_loss_B = self.BCE_loss(fake_A2B_cam_logit, torch.ones_like(fake_A2B_cam_logit).to(self.device)) + self.BCE_loss(fake_B2B_cam_logit, torch.zeros_like(fake_B2B_cam_logit).to(self.device))

            G_loss_A =  (self.adv_weight * (G_ad_loss_GA + G_ad_cam_loss_GA + G_ad_loss_LA + G_ad_cam_loss_LA + 4 * G_ad_loss_A_fft) / 8.0 + self.cycle_weight * G_recon_loss + self.identity_weight * G_identity_loss_A + self.cam_weight * G_cam_loss_A) / (self.adv_weight + self.cycle_weight + self.identity_weight + self.cam_weight)
            G_loss_B = (self.adv_weight * (G_ad_loss_GB + G_ad_cam_loss_GB + G_ad_loss_LB + G_ad_cam_loss_LB + 4 * G_ad_loss_B_fft) / 8.0 + self.cycle_weight * G_recon_loss + self.identity_weight * G_identity_loss_B + self.cam_weight * G_cam_loss_B) / (self.adv_weight + self.cycle_weight + self.identity_weight + self.cam_weight)

            Generator_loss = G_loss_A + G_loss_B
            Generator_loss.backward()
            self.G_optim.step()

            # clip parameter of AdaILN and ILN, applied after optimizer step
            self.genA2B.apply(self.Rho_clipper)
            self.genB2A.apply(self.Rho_clipper)

            writer.add_scalar('G/%s' % 'loss_A', G_loss_A.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'loss_B', G_loss_B.data.cpu().numpy(), global_step=step)  

            writer.add_scalar('G/%s' % 'G_ad_loss_GA', G_ad_loss_GA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_cam_loss_GA', G_ad_cam_loss_GA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_loss_LA', G_ad_loss_LA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_cam_loss_LA', G_ad_cam_loss_LA.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_loss_A_fft', G_ad_loss_A_fft.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_recon_loss_A', G_recon_loss_A.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_identity_loss_A', G_identity_loss_A.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_cam_loss_A', G_cam_loss_A.data.cpu().numpy(), global_step=step) 

            writer.add_scalar('G/%s' % 'G_ad_loss_GB', G_ad_loss_GB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_cam_loss_GB', G_ad_cam_loss_GB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_loss_LB', G_ad_loss_LB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_cam_loss_LB', G_ad_cam_loss_LB.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_ad_loss_B_fft', G_ad_loss_B_fft.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_recon_loss_B', G_recon_loss_B.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_identity_loss_B', G_identity_loss_B.data.cpu().numpy(), global_step=step)  
            writer.add_scalar('G/%s' % 'G_cam_loss_B', G_cam_loss_B.data.cpu().numpy(), global_step=step) 

            # for name, param in self.genA2B.named_parameters():
            #     writer.add_histogram(name + "_genA2B", param.data.cpu().numpy(), global_step=step)

            # for name, param in self.genB2A.named_parameters():
            #     writer.add_histogram(name + "_genB2A", param.data.cpu().numpy(), global_step=step)

            # for name, param in self.disGA.named_parameters():
            #     writer.add_histogram(name + "_disGA", param.data.cpu().numpy(), global_step=step)

            # for name, param in self.disGB.named_parameters():
            #     writer.add_histogram(name + "_disGB", param.data.cpu().numpy(), global_step=step)

            print("[%5d/%5d] time: %4.4f d_loss: %.8f, g_loss: %.8f G_lr: %.8f" % (step, self.iteration, time.time() - start_time, Discriminator_loss, Generator_loss, self.G_optim.param_groups[0]['lr']))
            writer.add_hparams({'light': self.light, \
                    'residual blocks': self.n_res, \
                    'global discriminator layer': self.n_dis, \
                    'loabl discriminator layer': self.n_dis-2, \
                    'use fft': self.fft, \
                    'batch_size': self.batch_size, \
                    'iteration per epoch': self.iteration, \
                    'lr': self.lr, \
                    'adv weight': self.adv_weight, \
                    'cycle weight': self.cycle_weight, \
                    'identity weight': self.identity_weight, \
                    'cam weight': self.cam_weight, \
                    'image height': self.img_size_x, \
                    'image width': self.img_size_y, \
                    'image channel': self.img_ch, \
                    'data dir': str(self.data_dir), \
                    'result dir': str(self.result_dir)
                    },
                    {'hparam/Discriminator_loss': Discriminator_loss, \
                    'hparam/Generator_loss': Generator_loss}, 
                    run_name=self.run_name)

            if step % self.print_freq == 0:
                train_sample_num = 3
                test_sample_num = 3
                real_A_list = []
                real_B_list = []

                self.set_eval()
                for _ in range(train_sample_num):
                    try:
                        real_A, _ = trainA_iter.next()
                    except:
                        trainA_iter = iter(self.trainA_loader)
                        real_A, _ = trainA_iter.next()
                    try:
                        real_B, _ = trainB_iter.next()
                    except:
                        trainB_iter = iter(self.trainB_loader)
                        real_B, _ = trainB_iter.next()
                    real_A, real_B = real_A.to(self.device), real_B.to(self.device)
                    real_A_list.append(real_A)
                    real_B_list.append(real_B)

                for _ in range(test_sample_num):
                    try:
                        real_A, _ = testA_iter.next()
                    except:
                        testA_iter = iter(self.testA_loader)
                        real_A, _ = testA_iter.next()
                    try:
                        real_B, _ = testB_iter.next()
                    except:
                        testB_iter = iter(self.testB_loader)
                        real_B, _ = testB_iter.next()
                    real_A, real_B = real_A.to(self.device), real_B.to(self.device)
                    real_A_list.append(real_A)
                    real_B_list.append(real_B)

                self.test_one_epoch(real_A_list, real_B_list, writer, savedir=self.result_dir/self.run_name/'img', step=step)
                self.set_train()
            if step % self.save_freq == 0:
                self.save(self.result_dir / self.run_name/ 'model', step)

            writer.flush()
        writer.close()

    def save(self, dir, step):
        params = {}
        params['genA2B'] = self.genA2B.state_dict()
        params['genB2A'] = self.genB2A.state_dict()
        params['disGA'] = self.disGA.state_dict()
        params['disGB'] = self.disGB.state_dict()
        params['disLA'] = self.disLA.state_dict()
        params['disLB'] = self.disLB.state_dict()
        if self.fft:
            params['disfftA'] = self.disfftA.state_dict()
            params['disfftB'] = self.disfftB.state_dict()
        torch.save(params, dir/ ('params_%07d.pt' % step))
        torch.save(params, dir/ 'params_latest.pt')

    def load(self, dir, step=None):
        if step is None:
            params = torch.load(dir)
        else:
            params = torch.load(dir / ('params_%07d.pt' % step))
        self.genA2B.load_state_dict(params['genA2B'])
        self.genB2A.load_state_dict(params['genB2A'])
        self.disGA.load_state_dict(params['disGA'])
        self.disGB.load_state_dict(params['disGB'])
        self.disLA.load_state_dict(params['disLA'])
        self.disLB.load_state_dict(params['disLB'])
        if self.fft:
            self.disfftA.load_state_dict(params['disfftA'])
            self.disfftB.load_state_dict(params['disfftB'])
        
    def test(self):
        model_list = glob(os.path.join(self.result_dir, self.run_name, 'model', '*.pt'))
        if not len(model_list) == 0:
            model_list.sort()
            iter = int(model_list[-1].split('_')[-1].split('.')[0])
            self.load(self.result_dir / self.run_name / 'model', iter)
            print(" [*] Load SUCCESS")
        else:
            print(" [*] Load FAILURE")
            return

        self.genA2B.eval(), self.genB2A.eval()
        for n, (real_A, _) in enumerate(self.testA_loader):
            real_A = real_A.to(self.device)
            self.test_one_epoch([real_A], None, None, savedir=self.result_dir/self.run_name/'test', step=n+1)

        for n, (real_B, _) in enumerate(self.testB_loader):
            real_B = real_B.to(self.device)
            self.test_one_epoch(None, [real_B], None, savedir=self.result_dir/self.run_name/'test', step=n+1)

    @torch.no_grad()
    def test_one_epoch(self, real_A_list=None, real_B_list=None, writer=None, savedir='', step=0):
        if savedir == '':
            savedir = self.result_dir/self.run_name/'test'
        if real_A_list is not None:
            A2B = np.zeros((self.img_size_x * 4, 0, 3))
            for real_A in real_A_list:
                fake_A2B, _, fake_A2B_heatmap = self.genA2B(real_A)
                fake_A2B2A, _, fake_A2B2A_heatmap = self.genB2A(fake_A2B)
                fake_A2A, _, fake_A2A_heatmap = self.genB2A(real_A)
                A2B = np.concatenate((A2B, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_A[0]))),
                                                            RGB2BGR(tensor2numpy(denorm(fake_A2B[0]))),
                                                            #cam(tensor2numpy(fake_A2A_heatmap[0]), self.img_size),
                                                            RGB2BGR(tensor2numpy(denorm(fake_A2A[0]))),
                                                            #cam(tensor2numpy(fake_A2B_heatmap[0]), self.img_size),
                                                            #cam(tensor2numpy(fake_A2B2A_heatmap[0]), self.img_size),
                                                            RGB2BGR(tensor2numpy(denorm(fake_A2B2A[0])))), 0)), 1)
                A2B = np.concatenate((A2B, np.concatenate((RGB2BGR(normalize(tensor2numpy(getfft(real_A)[0]))),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_A2B)[0]))),
                                                            #cam(tensor2numpy(fake_A2A_heatmap[0]), self.img_size),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_A2A)[0]))),
                                                            #cam(tensor2numpy(fake_A2B_heatmap[0]), self.img_size),
                                                            #cam(tensor2numpy(fake_A2B2A_heatmap[0]), self.img_size),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_A2B2A)[0])))), 0)), 1)      
            cv2.imwrite(str(savedir / ('A2B_%07d.png'%step)), A2B * 255.0)
            if writer is not None:
                writer.add_image('A, A2B, A2A, A2B2A',  A2B, dataformats='HWC',global_step=step)
        if real_B_list is not None:
            B2A = np.zeros((self.img_size_x * 4, 0, 3))
            for real_B in real_B_list:
                fake_B2A, _, fake_B2A_heatmap = self.genB2A(real_B)
                fake_B2A2B, _, fake_B2A2B_heatmap = self.genA2B(fake_B2A)
                fake_B2B, _, fake_B2B_heatmap = self.genA2B(real_B)
                B2A = np.concatenate((B2A, np.concatenate((RGB2BGR(tensor2numpy(denorm(real_B[0]))),
                                                            RGB2BGR(tensor2numpy(denorm(fake_B2A[0]))),
                                                            #cam(tensor2numpy(fake_B2B_heatmap[0]), self.img_size),
                                                            RGB2BGR(tensor2numpy(denorm(fake_B2B[0]))),
                                                            #cam(tensor2numpy(fake_B2A_heatmap[0]), self.img_size),
                                                            #cam(tensor2numpy(fake_B2A2B_heatmap[0]), self.img_size),
                                                            RGB2BGR(tensor2numpy(denorm(fake_B2A2B[0])))), 0)), 1)
                B2A = np.concatenate((B2A, np.concatenate((RGB2BGR(normalize(tensor2numpy(getfft(real_B)[0]))),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_B2A)[0]))),
                                                            #cam(tensor2numpy(fake_B2B_heatmap[0]), self.img_size),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_B2B)[0]))),
                                                            #cam(tensor2numpy(fake_B2A_heatmap[0]), self.img_size),
                                                            #cam(tensor2numpy(fake_B2A2B_heatmap[0]), self.img_size),
                                                            RGB2BGR(normalize(tensor2numpy(getfft(fake_B2A2B)[0])))), 0)), 1)
            cv2.imwrite(str(savedir / ('B2A_%07d.png'%step)), B2A * 255.0)
            if writer is not None:
                writer.add_image('B, B2A, B2B, B2A2B',  B2A, dataformats='HWC',global_step=step)

    @torch.no_grad()
    def infer(self):
        model_list = glob(os.path.join(self.result_dir, self.run_name, 'model', '*.pt'))
        if not len(model_list) == 0:
            model_list.sort()
            iter = int(model_list[-1].split('_')[-1].split('.')[0])
            self.load(self.result_dir / self.run_name / 'model', iter)
            print(f" [*] Load iter:{iter} SUCCESS")
        else:
            print(" [*] Load FAILURE")
            return

        self.genA2B.eval(), self.genB2A.eval()
        for n, (real_A, fname) in enumerate(self.inferA_loader):
            real_A = real_A.to(self.device)
            fake_A2B, _, fake_A2B_heatmap = self.genA2B(real_A)
            A2B = RGB2BGR(tensor2numpy(denorm(fake_A2B[0])))
            cv2.imwrite(os.path.join(self.result_dir, self.run_name, 'infer', 'A2B', fname[0]), A2B * 255.0)

        for n, (real_B, fname) in enumerate(self.inferB_loader):
            real_B = real_B.to(self.device)
            fake_B2A, _, fake_B2A_heatmap = self.genB2A(real_B)
            B2A = RGB2BGR(tensor2numpy(denorm(fake_B2A[0])))
            cv2.imwrite(os.path.join(self.result_dir, self.run_name, 'infer', 'B2A', fname[0]), B2A * 255.0)

    def finetune(self):
        # 在训练集上微调：先load，再train
        self.load(self.finetune_model_dir)
        if self.fft:
            self.G_optim = torch.optim.Adam(itertools.chain(self.genA2B.parameters(), self.genB2A.parameters()), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
            self.D_optim = torch.optim.Adam(itertools.chain(self.disGA.parameters(), self.disGB.parameters(), 
                                                            self.disLA.parameters(), self.disLB.parameters(),
                                                            self.disfftA.parameters(), self.disfftB.parameters()), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
        else:
            self.G_optim = torch.optim.Adam(itertools.chain(self.genA2B.parameters(), self.genB2A.parameters()), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
            self.D_optim = torch.optim.Adam(itertools.chain(self.disGA.parameters(), self.disGB.parameters(), 
                                                            self.disLA.parameters(), self.disLB.parameters()), 
                                            lr=self.lr, betas=(0.5, 0.999), weight_decay=self.weight_decay)
        '''
        gap_fc.weight                                                                                                                                                                                                         
        gmp_fc.weight                                                                                                                                                                                                         
        conv1x1.weight                                                                                                                                                                                                        
        conv1x1.bias                                                                                                                                                                                                          
        gamma.weight                                                                                                                                                                                                          
        beta.weight                                                                                                                                                                                                           
        UpBlock1_1.conv1.weight                                                                                                                                                                                               
        UpBlock1_1.norm1.rho                                                                                                                                                                                                  
        UpBlock1_1.conv2.weight                                                                                                                                                                                               
        UpBlock1_1.norm2.rho                                                                                                                                                                                                  
        UpBlock1_2.conv1.weight                                                                                                                                                                                               
        UpBlock1_2.norm1.rho                                                                                                                                                                                                  
        UpBlock1_2.conv2.weight                                                                                                                                                                                               
        UpBlock1_2.norm2.rho                                                                                                                                                                                                  
        UpBlock1_3.conv1.weight                                                                                                                                                                                               
        UpBlock1_3.norm1.rho                                                                                                                                                                                                  
        UpBlock1_3.conv2.weight                                                                                                                                                                                               
        UpBlock1_3.norm2.rho
        UpBlock1_4.conv1.weight                                                                                                                                                                                               
        UpBlock1_4.norm1.rho                                                                                                                                                                                                  
        UpBlock1_4.conv2.weight
        UpBlock1_4.norm2.rho
        DownBlock.1.weight
        DownBlock.5.weight
        DownBlock.9.weight
        DownBlock.12.conv_block.1.weight
        DownBlock.12.conv_block.5.weight
        DownBlock.13.conv_block.1.weight
        DownBlock.13.conv_block.5.weight
        DownBlock.14.conv_block.1.weight
        DownBlock.14.conv_block.5.weight
        DownBlock.15.conv_block.1.weight
        DownBlock.15.conv_block.5.weight
        FC.0.weight
        FC.2.weight
        UpBlock2.2.weight
        UpBlock2.3.rho
        UpBlock2.3.gamma
        UpBlock2.3.beta
        UpBlock2.7.weight
        UpBlock2.8.rho
        UpBlock2.8.gamma
        UpBlock2.8.beta
        UpBlock2.11.weight
        '''
        for model in [self.genA2B, self.genB2A]:
            for name, param in model.named_parameters():
                if 'DownBlock' in name:
                    print(f"Freeze {name}.")
                    param.requires_grad = False
        '''
        
        ------------------
        gap_fc.weight_orig
        gmp_fc.weight_orig
        conv1x1.weight
        conv1x1.bias
        conv.weight_orig
        model.1.bias
        model.1.weight_orig
        model.4.bias
        model.4.weight_orig
        model.7.bias
        model.7.weight_orig
        model.10.bias
        model.10.weight_orig
        model.13.bias
        model.13.weight_orig
        model.16.bias
        model.16.weight_orig
        '''
        for model in [self.disGA, self.disGB, self.disLA, self.disLB]:
            for name, param in model.named_parameters():
                pass
                # if 'DownBlock' in name:
                #     param.requires_grad = False
        '''
        model.0.weight
        model.0.bias
        model.2.weight
        model.2.bias
        model.5.weight
        model.5.bias
        model.8.weight
        model.8.bias
        model.11.weight
        model.11.bias
        '''
        for model in [self.disfftA, self.disfftB]:
            for name, param in model.named_parameters():
                pass
        self.train()
        

def load_ucatit_model(checkpoint_path, model_type = "exp"):
    n_res = 4 # args.n_res
    img_size_x = 256 # args.img_size_x
    img_size_y = 256 # args.img_size_y
    img_ch = 1 # args.img_ch
    device = "cuda" #args.device
    light = False #args.light
    ch = 64 #args.ch
    genA2B = ResnetGenerator(input_nc=img_ch, output_nc=img_ch, ngf=ch, n_blocks=n_res, img_size_x=img_size_x, img_size_y=img_size_y, light=light).to(device)
    genB2A = ResnetGenerator(input_nc=img_ch, output_nc=img_ch, ngf=ch, n_blocks=n_res, img_size_x=img_size_x, img_size_y=img_size_y, light=light).to(device)
    params = torch.load(checkpoint_path)
    genA2B.load_state_dict(params['genA2B'])
    genB2A.load_state_dict(params['genB2A'])
    model = genA2B if model_type == "exp" else genB2A
    print(f"loaded {checkpoint_path}")
    return model

def ucatit_predict(data, model):
    # data:pillow image
    data = Image.fromarray(data, mode='L')
    raw_shape = data.size
    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((256, 256)),
        transforms.ToTensor(), 
        InstanceNormalize(),
        transforms.Normalize(mean=0.5, std=0.5)
    ])
    data = test_transform(data).unsqueeze(0).to("cuda")
    model.eval()
    result, _, _ = model(data)
    result = RGB2BGR(tensor2numpy(denorm(result[0])))
    result = cv2.resize(result[:, :, 0], raw_shape)
    result = result*255
    return result
