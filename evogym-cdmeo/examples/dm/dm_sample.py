import copy
import os
import imageio
import torch
import numpy as np
import dm.data_processor as dp
# import data_processor as dp
from evogym import has_actuator, is_connected, get_full_connectivity



def guided_sample(ddpm,
                net,
                classifer,
                size,
                labels,
                gradient_scale,
                step_thresh,
                simple_var=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net = net.to(device)
    net = net.eval()
    classifer = classifer.to(device)
    classifer = classifer.eval()
    with torch.no_grad():
        shape = (size, *dp.get_img_shape('img'))
        imgs = ddpm.guided_sample_backward(shape,
                                           labels,
                                           net,
                                           classifer,
                                           gradient_scale,
                                           step_thresh,
                                        device=device,
                                    simple_var=simple_var).detach().cpu()
        ## 使用分类器判断生成的个体属于哪一类
        imgs = imgs.numpy()
        sts = ((imgs / 2) + 0.5) * 4
        return sts