import copy
import torch


class VectorQuantizer:

    def __init__(self, decimal_places=2):
        self.decimal_places = decimal_places

    def quantize(self, model_update):

        quantized = copy.deepcopy(model_update)

        for key in quantized.keys():

            scale = 10 ** self.decimal_places

            quantized[key] = torch.round(
                quantized[key] * scale
            ) / scale

        return quantized

    def dequantize(self, quantized_update):

        return copy.deepcopy(quantized_update)