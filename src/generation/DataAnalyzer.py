import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import rel_entr

import numpy as np
from numpy import cov
from numpy import trace
from numpy import iscomplexobj
from scipy.linalg import sqrtm
from keras.applications.inception_v3 import InceptionV3
from keras.applications.inception_v3 import preprocess_input
import json

class DataAnalyzer(object):
    def __init__(self, datasets):
        self.datasets = datasets
        lx, ly = 256, 256
        if len(datasets) > 0 and datasets[0].data_len() > 0:
            lx, ly, _ = datasets[0].get_data()[0].shape
        self.inception_model = InceptionV3(include_top=False, pooling='avg', input_shape=(lx,ly,3))
        self.fid_feature = {}
        self.name2datasets = { dataset.name: dataset for dataset in datasets }
        self.name2histogram = {}
        self.name2stat = {}
    
    def __normalize_data(self, data, range):
        return (data - data.min())/data.ptp()*(range[1] - range[0]) + range[0]
    
    def __normalize_histogram(self, histogram):
        #histogram = self.__smooth_histogram(histogram)
        return histogram / np.sum(histogram)

    def __smooth_histogram(self, hist, eps=1e-10):
        return hist + eps
        
    def stat_info(self, data, hist):
        stat_info = {}
        percentages = [10, 50, 90, 95, 100]
        for percentage in percentages:
            d = np.percentile(data, percentage)
            stat_info['D{}'.format(percentage)] = round(d, 4)
        
        k = 10
        # 使用argpartition找到前K大的数的索引
        k_largest_indices = np.argpartition(hist, -k)[-k:]

        # 按顺序获取前K大的数及其索引
        k_largest_values = hist[k_largest_indices]
        k_largest_indices_sorted = k_largest_indices[np.argsort(-k_largest_values)]
        for i in range(k):
            stat_info['histogram[{}]'.format(k_largest_indices_sorted[i])] = round(hist[k_largest_indices_sorted[i]], 4)
        return stat_info


    def histogram(self, bins=100, range=(0, 1), save_path=None):
        for dataset in self.datasets:
            if dataset.name not in self.name2histogram:
                histogram_sum = np.zeros(bins)
                data_sum = []
                for data in dataset.get_data():
                    data = self.__normalize_data(data, range)
                    data_sum.append(data.flatten())
                    histogram, bin_edges = np.histogram(data, bins=bins, range=range)
                    histogram_sum += histogram
                # normalize to 1
                histogram_sum = self.__normalize_histogram(histogram_sum)
                print(sum(histogram_sum))
                print(histogram_sum[0:10])
                self.name2histogram[dataset.name] = histogram_sum
                self.name2stat[dataset.name] = self.stat_info(np.concatenate(tuple(data_sum)), histogram_sum)
        if save_path is not None:
            plt.figure(figsize=(20,10))
            plt.subplot(1,2,1)
            plt.title("Distribution Histogram", fontsize='xx-large')
            plt.xlabel("Normalized Pixel Intensity", fontsize='xx-large')
            plt.ylabel("Percentage", fontsize='xx-large')
            plt.xlim([range[0], range[1]])
            plt.xticks(np.arange(range[0], range[1], 0.2), size = 15)
            plt.yticks(size = 15)
            for name, histogram in self.name2histogram.items():
                plt.plot(bin_edges[0:-1], histogram, label=name)
            plt.subplot(1,2,2)
            plt.title("Cumulative Distribution Histogram",fontsize='xx-large')
            plt.xlabel("Normalized Pixel Intensity",fontsize='xx-large')
            plt.ylabel("Percentage",fontsize='xx-large')
            plt.xlim([range[0], range[1]])
            plt.xticks(np.arange(range[0], range[1], 0.2), size = 15)
            plt.yticks(size = 15)
            for name, histogram in self.name2histogram.items():
                cum_counts = np.cumsum(histogram)
                plt.step(bin_edges[1:], cum_counts, label=name)
            plt.legend(loc = 0, prop = {'size':30})
             
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path) 
            plt.show()
            print(json.dumps(self.name2stat, indent=2))

        return self.name2histogram, bin_edges
    
    def kl_divergence(self, base, compare):
        if base not in self.name2histogram or compare not in self.name2histogram:
            self.histogram()
        res = sum(rel_entr(self.name2histogram[base], self.name2histogram[compare]))#
        print('Kullback-Leibler divergence of {} and {}: '.format(base, compare), res)
        return res
    
    def __expand_channels(self, data_list):
        lx, ly, _ = data_list[0].shape
        new_data = []
        for data in data_list:
            expanded_data = np.zeros((lx, ly, 3))
            expanded_data[:,:,0] = data[:,:,0]
            data_fft = np.fft.fftshift(np.fft.fft2(data[:,:,0]))
            rfft = data_fft.real 
            ifft = data_fft.imag
            power = rfft*rfft + ifft*ifft
            expanded_data[:,:,1] = np.log10(power)
            new_data.append(expanded_data)
        return np.array(new_data)
    
    # calculate frechet inception distance
    def __calculate_fid(self, model, images1, images2):
        # calculate activations
        act1 = model.predict(images1)
        act2 = model.predict(images2)
        
        # calculate mean and covariance statistics
        mu1, sigma1 = act1.mean(axis=0), cov(act1, rowvar=False)
        mu2, sigma2 = act2.mean(axis=0), cov(act2, rowvar=False)

        # calculate sum squared difference between means
        ssdiff  = np.sum((mu1 - mu2)**2.0)
        # calculate sqrt of product between cov
        covmean  = sqrtm(sigma1.dot(sigma2))

        # check and correct imaginary numbers from sqrt
        if iscomplexobj(covmean):
            covmean = covmean.real
            
        # calculate score
        fid = ssdiff + trace(sigma1 + sigma2 - 2.0 * covmean)

        return fid

    def fid_score(self, dataset_name1, dataset_name2):
        if dataset_name1 not in self.fid_feature:
            self.fid_feature[dataset_name1] = preprocess_input(self.__expand_channels(self.name2datasets[dataset_name1].get_data()))
        if dataset_name2 not in self.fid_feature:
            self.fid_feature[dataset_name2] = preprocess_input(self.__expand_channels(self.name2datasets[dataset_name2].get_data()))

        fid = self.__calculate_fid(self.inception_model, self.fid_feature[dataset_name1], self.fid_feature[dataset_name2])
        print('FID Score of {} and {}: '.format(dataset_name1, dataset_name2), fid)
        return fid
