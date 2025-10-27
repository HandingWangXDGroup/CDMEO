import os
import copy
import torch
import numpy as np
import csv
import random
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from ppo import run_ppo
import utils.mp_group as mp
from utils.algo_utils import get_percent_survival_evals, mutate, TerminationCondition, Structure
import dm.dm_sample as ds
from dm.unet import build_network
from dm.ddpm import DDPM
import dm.data_processor as dp
from dm.training import train_classifer
from dm.cnn import DiffusionClassifier
from evogym import hashable, get_full_connectivity, has_actuator, is_connected, sample_robot


## get a narray from a dict
def get_output(reward):
    output = np.zeros(len(reward))
    for i in reward.keys():
        output[int(i)] = reward[i]
    return output


## environmental selection
def maintain_pop(pop_genome, real_fits, pop_size):
    parent = []
    parent_fits = []
    sorted_id = np.argsort(100 - np.array(real_fits))
    for si in sorted_id:
        if len(parent) < pop_size:
            parent.append(pop_genome[si])
            parent_fits.append(real_fits[si])
    return parent, parent_fits

def variation(par, par_fit, size, record):
    off_stru = []
    par_size = len(par_fit)
    while len(off_stru) < size:
        indx = np.random.randint(0, par_size, 2)
        if par_fit[indx[0]] > par_fit[indx[1]]:
            sel_id = indx[0]
        else:
            sel_id = indx[1]
        tmp_p = copy.deepcopy(par[sel_id])
        tmp_child = mutate(tmp_p, mutation_rate=0.1, num_attempts=50)
        if tmp_child != None and (hashable(tmp_child[0]) not in record):
            off_stru.append(tmp_child[0])
    return off_stru


def matrix_to_array(s):
    tmp_s = []
    for i in range(s.shape[0]):
        for j in range(s.shape[1]):
            tmp_s.append(s[i][j])
    return np.array(tmp_s)


### 根据现有种群获取训练数据
## construct training dataset from a population
def get_training_data(pop, pop_fits, batch_size):
    sorted_indx = np.argsort(100 - np.array(pop_fits))
    train_size = len(pop_fits)
    slice_size = int(train_size/2)
    l1_indx = sorted_indx[0:slice_size]
    l0_indx = sorted_indx[slice_size:]
    l1_x = []
    l1_y = []
    l0_x = []
    l0_y = []
    for l1i in l1_indx:
        l1_x.append(pop[l1i])
        l1_y.append(1)
    for l0i in l0_indx:
        l0_x.append(pop[l0i])
        l0_y.append(0)
    x = l0_x + l1_x
    y = l0_y + l1_y
    structure_tensor = dp.struture_to_traing_data(x)
    label_tensor = torch.Tensor(np.array(y))
    # 创建TensorDataset来存储数据和标签
    dataset = TensorDataset(structure_tensor, label_tensor)
    # 使用DataLoader对数据进行批处理和加载
    data_loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return data_loader


## 统计一个结构中各种结构出现的频率
## get the frequency of various voxels in a structure
def get_prop(s):
    prop = np.zeros(5)
    voxel_size = s.shape[0] * s.shape[1]
    for i in range(5):
        indx = np.where(s == i)[0]
        p = len(indx) / voxel_size
        prop[i] = p
    return prop

def distribution_learning(archive, sample):
    rep_num = 0
    new_ind = np.array([])
    x_num_voxel = sample.shape[0]
    y_num_voxel = sample.shape[1]
    num_voxel = x_num_voxel * y_num_voxel
    while rep_num < 10:
        ind = copy.deepcopy(sample)
        ran_int = np.random.randint(0, len(archive))
        sel_arc = archive[ran_int]
        dis_sel_arc = get_prop(sel_arc)
        dis_ind = get_prop(ind)
        for pi in range(len(dis_sel_arc)):
            pr1 = dis_ind[pi]
            pr2 = dis_sel_arc[pi]
            if pr1 < pr2:
                dif = int(np.round((pr2 - pr1) * num_voxel))
                if dif > 1:
                    num = np.random.randint(1, dif)
                else:
                    num = 1
                tmp_pos1 = np.where(matrix_to_array(sel_arc) == pi)[0]
                if len(tmp_pos1) > num:
                    sel_indx = np.random.choice(tmp_pos1, num, replace=False)
                else:
                    sel_indx = list(tmp_pos1)
                for si in sel_indx:
                    xp = int(si/x_num_voxel)
                    yp = int(si%y_num_voxel)
                    ind[xp, yp] = pi
            elif pr1 > pr2:
                dif = int(np.round((pr1 - pr2) * num_voxel))
                if dif > 1:
                    num = np.random.randint(1, dif)
                else:
                    num = 1
                tmp_pos1 = np.where(matrix_to_array(sel_arc) != pi)
                tmp_pos2 = np.where(matrix_to_array(ind) == pi)
                pos = np.intersect1d(tmp_pos1, tmp_pos2)
                if len(pos) > num:
                    sel_indx = np.random.choice(pos, num, replace=False)
                else:
                    sel_indx = pos
                for si in sel_indx:
                    xp = int(si/x_num_voxel)
                    yp = int(si%y_num_voxel)
                    ind[xp, yp] = sel_arc[xp, yp]
            else:
                num = int(pr1*num_voxel)
                if num > 1:
                    sel_num = np.random.randint(1, num+1)
                    tmp_sel_arc = copy.deepcopy(sel_arc)
                    for sn in range(sel_num):
                        for z in range(2):
                            if z == 0:
                                pos1 = np.where(matrix_to_array(tmp_sel_arc) == pi)
                                pos2 = np.where(matrix_to_array(ind) != pi)
                            else:
                                pos1 = np.where(matrix_to_array(tmp_sel_arc) != pi)
                                pos2 = np.where(matrix_to_array(ind) == pi)
                            pos = np.intersect1d(pos1, pos2)
                            if len(pos) > 1:
                                si = np.random.choice(pos, 1, replace=False)[0]
                                xp = int(si/x_num_voxel)
                                yp = int(si % y_num_voxel)
                                tmp_v = ind[xp, yp]
                                ind[xp, yp] = tmp_sel_arc[xp, yp]
                                tmp_sel_arc[xp, yp] = tmp_v
            dis_ind = get_prop(ind)
        if has_actuator(ind) and is_connected(ind):
            new_ind = copy.deepcopy(ind)
            break
        rep_num = rep_num + 1
    return new_ind


def update_archive(parent, parent_fits):
    archive = []
    fits = np.array(parent_fits)
    sorted_idx = np.argsort(100-fits)
    inc_size = int(0.4*len(parent))
    sel_idx = sorted_idx[0:inc_size]
    for si in sel_idx:
        archive.append(parent[si])
    return archive



def detect_instability(loss_history,
                       win=5,
                       spike_sigma=3.0,
                       flip_ratio_thresh=0.40,
                       recent_frac=0.35,
                       rebound_pct_thresh=0.08,
                       vol_ratio_thresh=1.0):
    L = np.asarray(loss_history, dtype=float)
    n = len(L)
    if n < max(8, win + 3):
        return False, {"reason": "too_short", "n": n}

    d = np.diff(L)
    recent_n = max(3, int(np.ceil(n * recent_frac)))
    recent_slice = slice(n - recent_n, n - 1)
    rolling_std = np.array([
        np.std(d[max(0, i - win): i + 1]) for i in range(len(d))
    ])
    spike_idx = np.where((d > spike_sigma * (rolling_std + 1e-8)))[0]
    recent_spike = np.any((spike_idx >= recent_slice.start) & (spike_idx <= recent_slice.stop))

    sign = np.sign(d)
    flips = np.sum(sign[1:] * sign[:-1] < 0)
    flip_ratio = flips / max(1, len(d) - 1)
    vol_ratio = (np.std(d) / (abs(np.mean(d)) + 1e-8))

    run_min = np.minimum.accumulate(L)
    rebound = L - run_min
    rebound_amount = float(np.max(rebound))
    rebound_idx = int(np.argmax(rebound))
    rebound_base = float(run_min[rebound_idx] + 1e-12)
    rebound_pct = rebound_amount / rebound_base
    recent_rebound = (rebound_idx >= n - recent_n)

    # 规则综合
    rule_spike = recent_spike
    rule_flip_vol = (flip_ratio > flip_ratio_thresh) and (vol_ratio > vol_ratio_thresh)
    rule_rebound = recent_rebound and (rebound_pct > rebound_pct_thresh)

    is_unstable = bool(rule_spike or rule_flip_vol or rule_rebound)
    return is_unstable


def save_loss(epoch_loss, saved_path, gen):
    ep = len(epoch_loss)
    plt.plot(np.arange(0, ep), epoch_loss, linewidth=3, linestyle='--')
    plt.savefig(saved_path + '/' + str(gen) + '.pdf', bbox_inches='tight')
    plt.show()
    plt.close()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)



## 训练多个
def training(traing_data, ddpm, step_thresh, path=None, gen=None):
    model = None
    is_bad = True
    attempt = 0
    best_state = None
    best_tail = float('inf')
    best_loss_history = []

    while is_bad and attempt < 3:
        set_seed(42 + attempt)

        classifer = DiffusionClassifier()
        model, loss_history = train_classifer(classifer, ddpm, traing_data, step_thresh)
        is_bad = detect_instability(loss_history)

        if len(loss_history) > 0:
            tail = float(loss_history[-1])
            if tail < best_tail:
                best_tail = tail
                best_state = copy.deepcopy(model.state_dict())
                best_loss_history = copy.deepcopy(loss_history)

        attempt += 1

    if best_state is not None:
        model = DiffusionClassifier()
        model.load_state_dict(best_state)
        model.eval()

    ## 存储收敛曲线
    if path != None:
        save_loss(best_loss_history, path, gen)

    return model



def run_cdmeo(experiment_name, shape, max_evaluations, train_iters, num_cores, env_name, dm_name, n_step, dm_cfg, rep_no):

    root_dir = os.getcwd()
    home_path = os.path.join(root_dir, "saved_data_cdmeo_tmp", experiment_name)


    tc = TerminationCondition(train_iters)
    ## 迭代次数
    gen = 0
    pop_size = 20
    ## 优化中所有个体的哈希表
    population_hashes = {}
    # 梯度的影响因子
    gradient_scale = 1.0

    # 创建文件夹
    controler_path = os.path.join(home_path, 'controllers')
    structure_path = os.path.join(home_path, 'structures')
    cnn_path = os.path.join(home_path, 'cnn')

    try:
        os.makedirs(controler_path)
        os.makedirs(structure_path)
        os.makedirs(cnn_path)
    except:
        pass

    #  随机初始化初代种群
    parent = []
    for i in range(pop_size):
        structure, _ = sample_robot(shape)
        while (hashable(structure) in population_hashes):
            structure, _ = sample_robot(shape)
        parent.append(structure)
        population_hashes[hashable(structure)] = True
    # 评价初代种群
    group = mp.Group()
    for i in range(len(parent)):
        ppo_args = ((parent[i], get_full_connectivity(parent[i])), tc, (controler_path, i), env_name)
        group.add_job(run_ppo, ppo_args)
        temp_path = os.path.join(structure_path, str(i))
        np.savez(temp_path, parent[i])
    group.run_jobs(num_cores)
    rewards = group.reward
    parent_fits = get_output(rewards)

    ## 初始化archive
    archive = update_archive(parent, parent_fits)
    num_evaluations = len(parent_fits)


    optima_path = os.path.join(home_path, 'generations.csv')
    with open(optima_path, 'w', encoding='utf-8') as fp:
        writer = csv.writer(fp)
        for pfi in range(len(parent_fits)):
            writer.writerow([pfi, parent_fits[pfi]])

    ## 导入训练好的扩散模型
    current_path = os.getcwd()
    model_path = current_path + '/dm/saved_model/' + dm_name + '.pth'
    n_steps = n_step
    ## 定义一个时间阈值，当时间步超过这个阈值时，不使用分类器的梯度
    step_thresh = int(n_steps*0.6)
    net = build_network(dm_cfg, n_steps)
    ddpm = DDPM(n_steps)
    net.load_state_dict(torch.load(model_path))

    dm_samples = []

    while num_evaluations < max_evaluations:
        dm_structure = []
        if gen >= 1:
            tmp_size = int(pop_size*0.7)
            labels = np.zeros(tmp_size) + 1
            samples = ds.guided_sample(ddpm, net, classifer, tmp_size, labels.astype(int), gradient_scale, step_thresh)
            fil_indx = dp.filter(samples)
            sampled_structure = dp.samples_to_structure(samples, fil_indx)
            for psi in sampled_structure:
                if has_actuator(psi) and is_connected(psi):
                    ts = distribution_learning(archive, psi)
                    if ts.shape[0] != 0 and (hashable(ts) not in population_hashes):
                        dm_structure.append(ts)
                        if len(dm_structure) >= pop_size/2:
                            break
            dm_samples.append([gen, len(dm_structure)])
            print('DM Size:', str( len(dm_structure)))
            var_off_structure = variation(parent, parent_fits, pop_size/2, population_hashes)
            off_structure = var_off_structure + dm_structure
        else:
            off_structure = variation(parent, parent_fits, pop_size, population_hashes)

        off_size = len(off_structure)

        group = mp.Group()
        for j in range(off_size):
            ppo_args = ((off_structure[j], get_full_connectivity(off_structure[j])), tc, (controler_path, num_evaluations+j), env_name)
            group.add_job(run_ppo, ppo_args)
            temp_path = os.path.join(structure_path, str(num_evaluations+j))
            np.savez(temp_path, off_structure[j])
            population_hashes[hashable(off_structure[j])] = True
        group.run_jobs(num_cores)
        rewards = group.reward
        off_fits = get_output(rewards)

        # 环境选择
        combined_off = parent+off_structure
        combined_fits = np.append(parent_fits, off_fits)
        ## 训练分类器
        traing_data = get_training_data(combined_off, combined_fits, 8)
        classifer = training(traing_data, ddpm, step_thresh, path=home_path, gen=gen+1)


        ## 环境选择
        parent, parent_fits = maintain_pop(combined_off, combined_fits, pop_size)

        # 更新参数
        archive = update_archive(parent, parent_fits)
        gen = gen + 1
        num_evaluations = num_evaluations + off_size


        ## 写入所有真实评估的个体的适应度值，随时保存结果
        optima_path = os.path.join(home_path, 'generations.csv')
        with open(optima_path, 'a+', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            for pfi in range(off_size):
                writer.writerow([pfi, off_fits[pfi]])


        ## 写入每一代中DM生成的个体数量
        optima_path = os.path.join(home_path, 'samples.csv')
        with open(optima_path, 'a+', encoding='utf-8') as fp:
            writer = csv.writer(fp)
            writer.writerow([gen, len(dm_structure)])