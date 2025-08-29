import logging
import sys

import tensorflow as tf

"""
该函数的主要目的是计算输入图像数组的二维快速傅里叶变换(2D FFT)的 log-power spectrum(对数功率谱)
"""
def get_logf2(img_arr):
  fine_size = img_arr.shape[1]
  # `tf.signal.fft2d` 函数计算 2D FFT
  # `tf.signal.fftshift` 函数对 FFT 结果进行移位，以便将零频率分量移到频谱中心
  fft_list = tf.signal.fftshift(tf.signal.fft2d(tf.cast(tf.reshape(img_arr, [-1, fine_size, fine_size]), tf.complex64)))

  # `tf.math.real` 和 `tf.math.imag` 函数分别获取 `fft_list` 中的实部和虚部
  re_list, im_list = tf.math.real(fft_list), tf.math.imag(fft_list)
  f2_list = tf.math.multiply(re_list, re_list) + tf.math.multiply(im_list, im_list)
  return tf.reshape(tf.math.log(tf.clip_by_value(f2_list, 1e-36, 1e36))/tf.math.log(10.), [-1, fine_size, fine_size, 1])

def get_logger(log_file):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO) # or any other level
    logger.addHandler(ch)

    fh = logging.FileHandler(log_file)
    fh.setLevel(logging.INFO) # or any level you want
    logger.addHandler(fh)

    logger.info(sys.version)
    logger.info("Num GPUs Available: " + str(len(tf.config.list_physical_devices('GPU'))))
    return logger
