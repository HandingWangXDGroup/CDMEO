import os
import csv
import time
import torch
import copy
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from dm.ddpm import DDPM
from dm.data_processor import load_training_data


# net 是某个继承自 torch.nn.Module 的神经网络；device, 是否使用GPU
# path, 存储训练模型的路径；net_name, 模型的名字
# batch_size，批量大小；n_epochs，使用所有数据的训练次数
# stru_path，训练数据的存储路径；data_size，训练数据的大小；data_type，训练数据的类型，material表示材料类型的结构矩阵，img表示图片形式的结构矩阵
def train_dm(ddpm: DDPM, net, path, net_name, stru_path, data_size, data_type = 'img'):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_steps = ddpm.n_steps
    batch_size = 128
    n_epochs = 128
    dataloader = load_training_data(stru_path, data_size, batch_size, data_type=data_type)
    net = net.to(device)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), 1e-3)
    errors = []
    tic = time.time()
    for e in range(n_epochs):
        total_loss = 0
        for x in dataloader:
            ## 没看明白这是啥意思
            current_batch_size = x.shape[0]
            x = x.to(device)
            ## 不就是采样一个整数t吗，为什么要这么复杂的操作
            t = torch.randint(0, n_steps, (current_batch_size, )).to(device)
            ## 随机采样噪音
            eps = torch.randn_like(x).to(device)
            x_t = ddpm.sample_forward(x, t, eps)
            ## 模型预测的噪音
            eps_theta = net(x_t, t.reshape(current_batch_size, 1))
            ## 使两个噪音尽可能地接近
            loss = loss_fn(eps_theta, eps)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * current_batch_size
        total_loss /= len(dataloader.dataset)
        toc = time.time()
        torch.save(net.state_dict(), path + '/' + net_name + '.pth')
        print(f'epoch {e} loss: {total_loss} elapsed {(toc - tic):.2f}s')
        errors.append([e, total_loss])
    optima_path = os.path.join(path, net_name + '_errors.csv')
    with open(optima_path, 'w', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        writer.writerows(errors)


def train_classifer(dm_classifer, ddpm, data_loader, step_thresh, with_time = True, patience=20):
    loss_history = []
    best_loss = float('inf')
    best_model = None
    no_improve_epochs = 0
    epochs = 300

    # 训练损失的指数滑动平均用于早停判定（避免被噪声骗停）
    ema_train = None
    ema_beta = 0.9
    warmup_epochs = 5
    tol = 1e-2


    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = dm_classifer.to(device)
    base_lr = 5e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs - warmup_epochs, eta_min=1e-6
    )

    criterion = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    for i in range(epochs):
        total_loss = 0
        total_samples = 0
        model.train()

        # -------- Warmup 调整学习率 --------
        if i < warmup_epochs:
            lr = base_lr * (i + 1) / warmup_epochs
            for g in optimizer.param_groups:
                g['lr'] = lr

        for batch_idx, data in enumerate(data_loader, 0):
            # 获得训练数据
            inputs, target = data
            inputs, target = inputs.to(device), target.to(device)
            batch_size = inputs.size(0)
            if with_time == True:
                u = torch.rand(batch_size, device=device)  # 均匀分布 U[0,1]
                t = (u.sqrt() * step_thresh).long()
                t.clamp_(0, step_thresh)
                x_t = ddpm.sample_forward(inputs, t)
                # 开始训练
                outputs = model(x_t, t)
            else:
                outputs = model(inputs)
            loss = criterion(outputs, target.long())

            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            # 梯度裁剪，防止爆炸
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        avg_loss = total_loss / total_samples
        loss_history.append(avg_loss)

        # -------- 调度器步进 --------
        if i >= warmup_epochs:
            scheduler.step()

        if ema_train is None:
            ema_train = avg_loss
        else:
            ema_train = ema_beta * ema_train + (1 - ema_beta) * avg_loss

        if ema_train < best_loss - tol:
            best_loss = ema_train
            best_model = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
        else:
            no_improve_epochs += 1
            if no_improve_epochs >= patience:
                break

    model.load_state_dict(best_model)

    return model, loss_history

