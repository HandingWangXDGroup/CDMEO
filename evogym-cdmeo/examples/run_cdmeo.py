from utils.term_conds import get_term_cond
from cdmeo.cdmeo import run_cdmeo
import random
import numpy as np


if __name__ == "__main__":

    ## 扩散模型相关的参数
    unet_res_cfg = {
        'channels': [10, 20, 40, 80],
        'pe_dim': 16,
        'data_type': 'img',
        'residual': True
    }
    dm_name = 'unet_3k_1h'
    n_steps = 100
    device = 'cpu'

    tasks = [
        'BridgeWalker-v0',
             ]


    for i in range(len(tasks)):

        tc, level = get_term_cond(tasks[i])

        if level == 'easy':
            max_evaluations = 100
        elif level == 'medium':
            max_evaluations = 150
        elif level == 'hard':
            max_evaluations = 200
        else:
            max_evaluations = 200

        for t in range(1, 4):

            random.seed(t)
            np.random.seed(t)

            run_cdmeo(
                experiment_name='CDMEO_' + tasks[i]+'_'+str(t),
                shape=(5,5),
                max_evaluations = max_evaluations,
                train_iters = tc,
                num_cores = 30,
                env_name = tasks[i],
                dm_name = dm_name,
                n_step = n_steps,
                dm_cfg=unet_res_cfg,
                rep_no = t
            )
