import os

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3' 
import pickle
import sys
import time

import imageio
import tensorflow as tf
from IPython.display import clear_output

sys.path.append("..")
from utils import commonUtility, dataUtils, fileUtils
import cv2

from . import DataAug
from .models import discriminator, unet_generator
from .plotting_tools import *


def discriminator_loss(loss_obj, real, fake):
    real_loss = loss_obj( tf.ones_like(real), real)
    fake_loss = loss_obj(tf.zeros_like(fake), fake)
    total_disc_loss = (real_loss*real.shape[0] + fake_loss*fake.shape[0])/(real.shape[0] + fake.shape[0])
    return total_disc_loss

def generator_loss(loss_obj, fake):
    return loss_obj(tf.ones_like(fake), fake)

def L1_loss(img_A, img_B):
    return tf.reduce_mean(tf.abs(img_A - img_B))

def L2_loss(img_A, img_B):
    diff = tf.abs(img_A - img_B)
    return tf.reduce_mean(diff*diff)

fine_size = 256

def run_train(sim_dataset, exp_dataset, result_dir, identifier, logger, fine_size, num_channels = 1, lr0 = 2e-4):
    # parameters
    lam_cycle = 10
    lam_ident = 0.5*lam_cycle
    epoch = 0
    batch_size = 42
    train_size = 8000 # 100000 # the max size of each epoch, actually epoch size is the min of train_size and training data size

    total_size = 1e5 # 5e5

    if sim_dataset.data_len() == 0:
        logger.info("ERROR : the dataset {} contains 0 images.".format(sim_dataset.name))
        return

    if exp_dataset.data_len() == 0:
        logger.info("ERROR : the dataset {} contains 0 images.".format(exp_dataset.name))
        return

    logger.info("sim dataset path {}.".format(sim_dataset.path))
    logger.info("exp dataset path {}.".format(exp_dataset.path))

    ## Construct Generator and Discriminator
    # Here, we can choose between a unet generator or a resnet generator.
    generator_exp = unet_generator(num_channels, 1, "instancenorm")
    generator_sim = unet_generator(1, num_channels, "instancenorm")

    discriminator_sim = discriminator("instancenorm", num_channels)
    discriminator_exp = discriminator("instancenorm", 1)

    # discriminator_sim_fft = discriminator("instancenorm", num_channels)
    # discriminator_exp_fft = discriminator("instancenorm", 1)


    generator_exp_optimizer = tf.keras.optimizers.Adam(lr0)
    generator_sim_optimizer = tf.keras.optimizers.Adam(lr0)

    discriminator_sim_optimizer = tf.keras.optimizers.Adam(lr0)
    discriminator_exp_optimizer = tf.keras.optimizers.Adam(lr0)

    # discriminator_sim_fft_optimizer = tf.keras.optimizers.Adam(lr0)
    # discriminator_exp_fft_optimizer = tf.keras.optimizers.Adam(lr0)


    ## Loss Functions and Accuracies

    #loss_obj = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    loss_obj = tf.keras.losses.MeanSquaredError()


    ## Checkpoints
    log_data_fn = "{}/data_{}.p".format(result_dir, identifier)

    ckpt = tf.train.Checkpoint(generator_exp=generator_exp,
                            generator_sim=generator_sim,
                            discriminator_sim=discriminator_sim,
                            discriminator_exp=discriminator_exp,
                            # discriminator_sim_fft=discriminator_sim_fft,
                            # discriminator_exp_fft=discriminator_exp_fft,
                            generator_exp_optimizer=generator_exp_optimizer,
                            generator_sim_optimizer=generator_sim_optimizer,
                            discriminator_sim_optimizer=discriminator_sim_optimizer,
                            discriminator_exp_optimizer=discriminator_exp_optimizer,
                            # discriminator_sim_fft_optimizer=discriminator_sim_fft_optimizer,
                            # discriminator_exp_fft_optimizer=discriminator_exp_fft_optimizer
                            )

    ckpt_manager = tf.train.CheckpointManager(ckpt, result_dir, max_to_keep=20)

    # if a checkpoint exists, restore the latest checkpoint.
    if ckpt_manager.latest_checkpoint:
        #cpath = ckpt_manager.checkpoints[-2]
        cpath = ckpt_manager.latest_checkpoint
        logger.info("loading checkpoint " + cpath)
        status = ckpt.restore(cpath)
        status.expect_partial()
        logger.info ('Latest checkpoint restored!')

    # ## Training Functions
    @tf.function
    def get_logf2(img_arr):
        #fft_list = tf.signal.fft2d(tf.cast(tf.reshape(img_arr, [-1, fine_size, fine_size]), tf.complex64))
        # update after it4
        fft_list = tf.signal.fftshift(tf.signal.fft2d(tf.cast(tf.reshape(img_arr, [-1, fine_size, fine_size]), tf.complex64)))
        re_list, im_list = tf.math.real(fft_list), tf.math.imag(fft_list)
        f2_list = tf.math.multiply(re_list, re_list) + tf.math.multiply(im_list, im_list)
        return tf.reshape(tf.math.log(tf.clip_by_value(f2_list, 1e-36, 1e36))/tf.math.log(10.), [-1, fine_size, fine_size, 1])
    
    @tf.function
    def train_generators(real_sim, real_exp, train=True):
        # persistent is set to True because the tape is used more than
        # once to calculate the gradients.
        with tf.GradientTape(persistent=True) as tape:
        # Generator G translates X -> Y
        # Generator F translates Y -> X.

            #Generate fake and cycled images
            fake_exp   = generator_exp(real_sim, training=train)
            cycled_sim = generator_sim(fake_exp, training=train)

            fake_sim   = generator_sim(real_exp, training=train)
            cycled_exp = generator_exp(fake_sim, training=train)

            same_sim   = generator_sim(real_sim, training=train)
            same_exp   = generator_exp(real_exp, training=train)

            #discriminate images
            disc_fake_sim = discriminator_sim(fake_sim, training=False)
            disc_fake_exp = discriminator_exp(fake_exp, training=False)

            #create fft of images
            # fake_sim_fft = get_logf2(fake_sim)
            # fake_exp_fft = get_logf2(fake_exp)

            #discriminate ffts
            # disc_fake_sim_fft = discriminator_sim_fft(fake_sim_fft, training=False)
            # disc_fake_exp_fft = discriminator_exp_fft(fake_exp_fft, training=False)

            # calculate the loss
            gen_exp_loss = (generator_loss(loss_obj, disc_fake_exp)) #+ generator_loss(loss_obj, disc_fake_exp_fft))/2
            gen_sim_loss = (generator_loss(loss_obj, disc_fake_sim)) #+ generator_loss(loss_obj, disc_fake_sim_fft))/2

            cycle_exp_loss = L1_loss(real_exp, cycled_exp)
            cycle_sim_loss = L1_loss(real_sim, cycled_sim)
            total_cycle_loss = (cycle_exp_loss + cycle_sim_loss)/2

            # identity loss
            ident_exp_loss = L2_loss(real_exp, same_exp)
            ident_sim_loss = L2_loss(real_sim, same_sim)

            # Total generator loss = adversarial loss + cycle loss
            total_gen_exp_loss = (gen_exp_loss + lam_cycle*total_cycle_loss + lam_ident*ident_exp_loss)/(1 + lam_cycle + lam_ident)
            total_gen_sim_loss = (gen_sim_loss + lam_cycle*total_cycle_loss + lam_ident*ident_sim_loss)/(1 + lam_cycle + lam_ident)

        if train:
            # Calculate the gradients for generator and discriminator
            generator_exp_gradients = tape.gradient(total_gen_exp_loss, generator_exp.trainable_variables)
            generator_sim_gradients = tape.gradient(total_gen_sim_loss, generator_sim.trainable_variables)

            # Apply the gradients to the optimizer
            generator_exp_optimizer.apply_gradients(zip(generator_exp_gradients, generator_exp.trainable_variables))
            generator_sim_optimizer.apply_gradients(zip(generator_sim_gradients, generator_sim.trainable_variables))

        return cycle_exp_loss, cycle_sim_loss, gen_exp_loss, gen_sim_loss, ident_exp_loss, ident_sim_loss



    @tf.function
    def train_discriminators(real_sim, real_exp, train=True):
        # persistent is set to True because the tape is used more than
        # once to calculate the gradients.
        with tf.GradientTape(persistent=True) as tape:
            # Generator G translates X -> Y
            # Generator F translates Y -> X.

            #generate fake images
            fake_exp   = generator_exp(real_sim, training=False)
            fake_sim   = generator_sim(real_exp, training=False)

            #create ffts
            # fake_exp_fft = get_logf2(fake_exp)
            # fake_sim_fft = get_logf2(fake_sim)
            # real_exp_fft = get_logf2(real_exp)
            # real_sim_fft = get_logf2(real_sim)

            #discriminate images
            disc_real_sim = discriminator_sim(real_sim, training=train)
            disc_fake_sim = discriminator_sim(fake_sim, training=train)

            disc_real_exp = discriminator_exp(real_exp, training=train)
            disc_fake_exp = discriminator_exp(fake_exp, training=train)

            #discriminate ffts
            # disc_real_sim_fft = discriminator_sim_fft(real_sim_fft, training=train)
            # disc_fake_sim_fft = discriminator_sim_fft(fake_sim_fft, training=train)

            # disc_real_exp_fft = discriminator_exp_fft(real_exp_fft, training=train)
            # disc_fake_exp_fft = discriminator_exp_fft(fake_exp_fft, training=train)

            # Calculate loss
            disc_sim_loss = discriminator_loss(loss_obj, disc_real_sim, disc_fake_sim)
            disc_exp_loss = discriminator_loss(loss_obj, disc_real_exp, disc_fake_exp)

            # disc_sim_loss_fft = discriminator_loss(loss_obj, disc_real_sim_fft, disc_fake_sim_fft)
            # disc_exp_loss_fft = discriminator_loss(loss_obj, disc_real_exp_fft, disc_fake_exp_fft)

        if train:
            # Calculate the gradients for generator and discriminator
            discriminator_sim_gradients = tape.gradient(disc_sim_loss, discriminator_sim.trainable_variables)
            discriminator_exp_gradients = tape.gradient(disc_exp_loss, discriminator_exp.trainable_variables)

            # discriminator_sim_gradients_fft = tape.gradient(disc_sim_loss_fft, discriminator_sim_fft.trainable_variables)
            # discriminator_exp_gradients_fft = tape.gradient(disc_exp_loss_fft, discriminator_exp_fft.trainable_variables)

            # Apply the gradients to the optimizer
            discriminator_sim_optimizer.apply_gradients(zip(discriminator_sim_gradients,
                                                            discriminator_sim.trainable_variables))
            discriminator_exp_optimizer.apply_gradients(zip(discriminator_exp_gradients,
                                                            discriminator_exp.trainable_variables))

            # discriminator_sim_fft_optimizer.apply_gradients(zip(discriminator_sim_gradients_fft,
            #                                                     discriminator_sim_fft.trainable_variables))
            # discriminator_exp_fft_optimizer.apply_gradients(zip(discriminator_exp_gradients_fft,
                                                                # discriminator_exp_fft.trainable_variables))

        return disc_sim_loss, disc_exp_loss #, disc_sim_loss_fft, disc_exp_loss_fft


    gen_exp_losses,   gen_sim_losses   = [], []
    disc_exp_losses,  disc_sim_losses  = [], []
    # disc_exp_fft_losses,  disc_sim_fft_losses  = [], []
    cycle_exp_losses, cycle_sim_losses = [], []
    dist_gen_exp_losses, dist_gen_sim_losses = [], []
    disc_exp_accs,    disc_sim_accs    = [], []

    batch_idxs = min(min(sim_dataset.data_len(), exp_dataset.data_len()), train_size) // batch_size

    total_epochs = total_size//(batch_idxs*batch_size)
    epoch_step = total_epochs//2

    logger.info("sim data size = " + str(sim_dataset.data_len()))
    logger.info("exp data size = " + str(exp_dataset.data_len()))


    logger.info("batch_idxs = " + str(batch_idxs))
    logger.info("total epochs = "+ str(total_epochs))


    try:
        ( gen_exp_losses,   gen_sim_losses,
        disc_exp_losses,  disc_sim_losses,
        # disc_exp_fft_losses,  disc_sim_fft_losses,
        cycle_exp_losses, cycle_sim_losses,
        dist_gen_exp_losses, dist_gen_sim_losses,
        disc_exp_accs,    disc_sim_accs,
        epoch) = pickle.load(open(log_data_fn, "rb" ))
        logger.info("loading at epoch "+ str(epoch))
    except Exception as e:
        logger.info(e)
        pass
    last=None

    sample_sim = sim_dataset.get_sample_data()
    sample_exp = exp_dataset.get_sample_data()

    while epoch < total_epochs:
        start = time.time()
        lr = lr0*(1 - (epoch - epoch_step)/(total_epochs-1 - epoch_step)) if epoch >= epoch_step else lr0
        logger.info('epoch {} lr {}'.format(epoch, lr))
        generator_exp_optimizer.lr.assign(lr)
        generator_sim_optimizer.lr.assign(lr)
        discriminator_sim_optimizer.lr.assign(lr)
        discriminator_exp_optimizer.lr.assign(lr)
        # discriminator_sim_fft_optimizer.lr.assign(lr)
        # discriminator_exp_fft_optimizer.lr.assign(lr)

        dis_losses, gen_losses = np.zeros(2), np.zeros(6)
        for idx in range(0, batch_idxs):
            #batch_start =  time.time()
            real_sim = np.array(sim_dataset.load_train_data(idx*batch_size, batch_size))
            real_exp = np.array(exp_dataset.load_train_data(idx*batch_size, batch_size))

            dis_losses += train_discriminators(real_sim, real_exp, train=True)
            gen_losses += train_generators(real_sim, real_exp, train=True)

            #logger.info("[{}/{}]: {}".format(idx, batch_idxs, (time.time()-batch_start)/batch_size))

        clear_output(wait=True)
        epoch += 1

        cycle_exp_loss, cycle_sim_loss, gen_exp_loss, gen_sim_loss, dist_gen_exp_loss, dist_gen_sim_loss= gen_losses/batch_idxs
        disc_sim_loss, disc_exp_loss = dis_losses/batch_idxs

        save = True if epoch % 2 == 0 else False

        # Calculate accuracy
        fake_sim = generator_sim(real_exp, training=False)
        fake_exp = generator_exp(real_sim, training=False)

        disc_sim_acc, info = get_discriminator_acc(discriminator_sim, real_sim, fake_sim, threshold=0.5, save=save, result_dir=result_dir, identifier="sim", epoch=epoch)
        logger.info("sim result")
        logger.info(info)
        disc_exp_acc, info = get_discriminator_acc(discriminator_exp, real_exp, fake_exp, threshold=0.5, save=save, result_dir=result_dir, identifier="exp",epoch=epoch)
        logger.info("exp result")
        logger.info(info)

        gen_exp_losses.append(gen_exp_loss)
        gen_sim_losses.append(gen_sim_loss)
        cycle_exp_losses.append(cycle_exp_loss)
        cycle_sim_losses.append(cycle_sim_loss)
        dist_gen_exp_losses.append(dist_gen_exp_loss)
        dist_gen_sim_losses.append(dist_gen_sim_loss)
        disc_sim_losses.append(disc_sim_loss)
        disc_exp_losses.append(disc_exp_loss)
        # disc_sim_fft_losses.append(disc_sim_loss_fft)
        # disc_exp_fft_losses.append(disc_exp_loss_fft)
        disc_sim_accs.append(disc_sim_acc)
        disc_exp_accs.append(disc_exp_acc)


        # 使用一致的图像（sample_sim, sample_exp），以便模型的进度清晰可见。
        generate_images(generator_exp, generator_sim, sample_sim, save, result_dir, epoch, "sim")
        generate_images(generator_sim, generator_exp, sample_exp, save, result_dir, epoch, "exp")

        #generate_losses(gen_exp_losses,   gen_sim_losses,
        #                cycle_exp_losses, cycle_sim_losses,
        #                dist_gen_exp_losses, dist_gen_sim_losses,
        #                disc_sim_losses,  disc_exp_losses,   epoch, last=last)
        generate_losses(gen_exp_losses,   gen_sim_losses,
                    cycle_exp_losses, cycle_sim_losses,
                    dist_gen_exp_losses, dist_gen_sim_losses,
                    disc_sim_losses,  disc_exp_losses,   
                    # disc_sim_fft_losses,  disc_exp_fft_losses, 
                    epoch, last=last, save=save, result_dir=result_dir)
        generate_accuracies(disc_sim_accs, disc_exp_accs, epoch, last=last, save=save, result_dir=result_dir)

        if save:
            ckpt_save_path = ckpt_manager.save()
            logger.info ('Saving checkpoint for epoch {} at {}'.format(epoch, ckpt_save_path))
            pickle.dump( (    gen_exp_losses,   gen_sim_losses,
                                disc_exp_losses,  disc_sim_losses,
                            # disc_exp_fft_losses,  disc_sim_fft_losses,
                            cycle_exp_losses, cycle_sim_losses,
                            dist_gen_exp_losses, dist_gen_sim_losses,
                                disc_exp_accs,    disc_sim_accs,
                            epoch-1),
                            open( log_data_fn, "wb" ) )

        logger.info ('Time taken for epoch {} is {} sec\n'.format(epoch, time.time()-start)) 

def load_cyclegan_model(checkpoint_path, model_type = "exp"):
    num_channels = 1
    generator_exp = unet_generator(num_channels, 1, "instancenorm")
    generator_sim = unet_generator(1, num_channels, "instancenorm")

    def cycle(x):
        return generator_sim(generator_exp(x))

    model = generator_exp if model_type == "exp" else cycle
    try:
        ckpt = tf.train.Checkpoint(generator_exp=generator_exp, generator_sim=generator_sim)
        ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=3)
        print(ckpt_manager.latest_checkpoint)
        if ckpt_manager.latest_checkpoint:
            cpath = ckpt_manager.latest_checkpoint
            status = ckpt.restore(cpath)
            status.expect_partial()
    except Exception as e:
        print("loading checkpoint failed", e)
        return
    return model

def cyclegan_predict(data, model):
    raw_shape = data.shape
    data = dataUtils.normalizeAndConvert2uint8(data)
    data = cv2.resize(data, (256, 256))
    data = data.reshape((256,256,1))
    data = data.astype(np.float32)
    data = 2*((data - data.min())/data.ptp() - 0.5)
    data = np.array([data])
    result = model(data)
    result = np.array(result)
    result = cv2.resize(result[0,:,:,0], raw_shape)
    return result

def test(checkpoint_path, dataset, fine_size, stride, out_dir, gaussian = 0, avg=False, plot=False, standardize=False, model_type = "exp"):
    num_channels = 1
    generator_exp = unet_generator(num_channels, 1, "instancenorm")
    generator_sim = unet_generator(1, num_channels, "instancenorm")

    def cycle(x):
        return generator_sim(generator_exp(x))

    model = generator_exp if model_type == "exp" else generator_sim
    # 如果是一个目录，则调用最新的checkpoint
    if os.path.isdir(checkpoint_path): 
        try:
            ckpt = tf.train.Checkpoint(generator_exp=generator_exp, generator_sim=generator_sim)
            ckpt_manager = tf.train.CheckpointManager(ckpt, checkpoint_path, max_to_keep=3)
            print("Trying to load checkpoint from:", ckpt_manager.latest_checkpoint)
            if ckpt_manager.latest_checkpoint:
                cpath = ckpt_manager.latest_checkpoint
                status = ckpt.restore(cpath)
                status.expect_partial()
        except Exception as e:
            print("loading checkpoint failed", e)
            return
    # 如果是一个文件，则调用指定的checkpoint
    else:
        try:
            ckpt = tf.train.Checkpoint(generator_exp=generator_exp, generator_sim=generator_sim)
            # ckpt_manager = tf.train.CheckpointManager(ckpt, os.path.dirname(checkpoint_path), max_to_keep=3)

            # 指定特定checkpoint的路径，假设是'ckpt-100'
            specific_checkpoint = checkpoint_path
            print("Trying to load checkpoint from:", specific_checkpoint)

            # 检查该checkpoint是否存在
            if tf.io.gfile.exists(specific_checkpoint+'.index'):  # 确认checkpoint文件存在
                status = ckpt.restore(specific_checkpoint)
                status.expect_partial()  # 如果不需要所有变量都被恢复，可以调用此方法
            else:
                print("Checkpoint does not exist at", specific_checkpoint)
        except Exception as e:
            print("Loading checkpoint failed:", e)
            
    i = 0
    os.makedirs(out_dir, exist_ok=True)
    for i in range(dataset.data_len()):
        file_name = dataset.image_files[i]
        data = dataset.get_data_by_name(file_name)
        if gaussian > 0:
            for i in range(num_channels):
                x = data[:,:,i]
                data[:,:,i] = 2*( (x - np.min(x))/(np.max(x) - np.min(x)) - .5)
                data[:,:,i] = DataAug.add_jitter(data[:,:,i], 1)
                data[:,:,i] = DataAug.add_gaussian_noise(data[:,:,i], 0, gaussian)
                data[:,:,i] = 2*( (x - np.min(x))/(np.max(x) - np.min(x)) - .5)
        data = 2*((data - data.min())/data.ptp() - 0.5)
        cuts = commonUtility.cut_data(data, fine_size, fine_size, (stride, stride), standardize=False, cover_all=True)

        cut_predictions = np.array([commonUtility.get_avg_pred(model,cut) for cut in cuts] if avg else model(cuts))
        prediction = commonUtility.stitch(data.shape[0], data.shape[1], stride, stride, cut_predictions)[:,:,0]
        #imwrite(out_dir + os.path.basename(file_name), prediction.astype(np.float32), metadata={"source": "Generated STEM image using the stem-learning repo https://github.com/ClarkResearchGroup/stem-learning"})

        array = (prediction - prediction.min()) / prediction.ptp() * np.iinfo(np.uint8).max
        array = array.astype(np.uint8)

        array = np.rot90(array, k=-1)
        array = np.fliplr(array)

        imageio.imwrite('{}/{}.png'.format(out_dir, os.path.basename(file_name).split('.')[0]), array.T)

        if plot and i < 3:
            plt.figure(figsize=(10,10))
            plt.subplot(1,2,1)
            plt.imshow(cuts[0], cmap='gray')
            plt.subplot(1,2,2)
            plt.imshow(cut_predictions[0], cmap='gray')
            plt.axis('off')
            plt.show()


