import matplotlib.pyplot as plt
import numpy as np

from .GanHelper import *


def get_discriminator_acc(discriminator, real_img, fake_img, threshold=0.5, with_logits=False, save=False, result_dir="", identifier="", epoch=0):
    
    # real img: batch * 256 * 256 * 1
    # the output of discriminator is batch * 30 * 30* 1
    p_real = discriminator(real_img, training=False).numpy()
    p_fake = discriminator(fake_img, training=False).numpy()

    if with_logits:
      p_real = 1/(1+np.exp(-p_real))
      p_fake = 1/(1+np.exp(-p_fake))

    plt.figure()
    plt.subplot(1,2,1)
    plt.title("real")
    plt.imshow(np.mean(p_real, axis=0)[:,:,0], cmap='bwr', vmin=0, vmax=1)
    plt.colorbar()

    plt.subplot(1,2,2)
    plt.title("fake")
    plt.imshow(np.mean(p_fake, axis=0)[:,:,0], cmap='bwr', vmin=0, vmax=1)
    plt.colorbar()
    if save:
      plt.savefig('{}/discriminator_acc_{}_{}.png'.format(result_dir,identifier,epoch))
    plt.show()

    disc_real = p_real > threshold
    disc_fake = p_fake > threshold

    TP = np.sum(disc_real)
    FP = np.size(disc_real) - TP
    FN = np.sum(disc_fake)
    TN = np.size(disc_fake) - FN

    acc = float(TP + TN)/float(TP + TN + FP + FN)
    info = 'disc_fake: {} \ndisc_real: {} \nTP: {} \nFP: {} \nFN: {} \nTN: {} \nrecall: {} \nprecision: {} \naccuracy: {}'.format(np.size(disc_fake), np.size(disc_real), TP, FP, FN, TN, TP/(TP+FN), TP/(TP+FP), (TP + TN)/(TP + TN + FP + FN))
    return acc, info


def generate_images(model_x, model_y, test_input, save=False, result_dir="",  epoch = 0, identifier=""):
  prediction = model_x(np.expand_dims(test_input, axis=0), training=True)
  same       = model_y(prediction, training=True)
    
  plt.figure(figsize=(12, 10))

  display_list = [test_input, prediction[0], same[0]]
  display_list_fft = [get_logf2(x)[0] for x in display_list]
  title = ['Input Image', 'Predicted Image', 'Cycle Image']

  for i in range(3):
    plt.subplot(2, 3, i+1)
    plt.title(title[i])
    plt.imshow(display_list[i][:,:,0], cmap='gray')
    plt.axis('off')

    plt.subplot(2, 3, i+4)
    plt.imshow(display_list_fft[i][:,:,0], cmap='gray')
    plt.axis('off')
  if save:
    plt.savefig('{}/sample_images_{}_{}.png'.format(result_dir, identifier, epoch))
  plt.show()


def generate_losses(gen_exp_losses,   gen_sim_losses,  \
                    cycle_exp_losses, cycle_sim_losses,\
                    ident_exp_losses, ident_sim_losses,\
                    disc_sim_losses,  disc_exp_losses, \
                    # disc_sim_fft_losses,  disc_exp_fft_losses, \
                    epoch, last=None, save=False, result_dir=""):
    x = list(range(epoch))
    N = len(x) if last is None or last > len(x) else last
    fig = plt.figure(figsize=(12,6))
   
    plt.subplot(1,2,1)
    plt.semilogy(x[-N:], disc_sim_losses[-N:], label='disc sim')
    plt.semilogy(x[-N:], disc_exp_losses[-N:], label='disc exp')
    # plt.semilogy(x[-N:], disc_sim_fft_losses[-N:], label='disc sim_fft')
    # plt.semilogy(x[-N:], disc_exp_fft_losses[-N:], label='disc exp_fft')
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend(loc='best')

    plt.subplot(1,2,2)
    plt.semilogy(x[-N:], gen_exp_losses[-N:], label='gen_exp')
    plt.semilogy(x[-N:], gen_sim_losses[-N:], label='gen_sim')
    plt.semilogy(x[-N:], cycle_exp_losses[-N:], label='cycle_exp')
    plt.semilogy(x[-N:], cycle_sim_losses[-N:], label='cycle_sim')
    plt.semilogy(x[-N:], ident_exp_losses[-N:], label='ident_exp')
    plt.semilogy(x[-N:], ident_sim_losses[-N:], label='ident_sim')
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend(loc="best")

    if save:
      plt.savefig('{}/loss.png'.format(result_dir))
    
    # plt.show() should come after plt.savefig()
    # plt.show() clears the whole thing, so anything afterwards will happen on a new empty figure
    plt.show()

def generate_accuracies(disc_g_acc, disc_f_acc, epoch, last=None, save=False, result_dir=""):
    x = list(range(epoch))
    N = len(x) if last is None else last
    plt.figure(figsize=(12,6))
    plt.plot(x[-N:], disc_g_acc[-N:], label="disc sim")
    plt.plot(x[-N:], disc_f_acc[-N:], label="disc_exp")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.ylim(0,1)
    plt.legend(loc='best')
    if save:
      plt.savefig('{}/accuracy.png'.format(result_dir))
    plt.show()


