import torch
import torch.nn.functional as F
import numpy as np

class DDPM():

    ## 定义DDPM的一些基本参数及操作
    def __init__(self,
                 n_steps: int,
                 min_beta: float = 0.0001,
                 max_beta: float = 0.02):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # 线性生成n_steps个beta
        betas = torch.linspace(min_beta, max_beta, n_steps).to(device)
        alphas = 1 - betas
        alpha_bars = torch.empty_like(alphas)
        product = 1
        for i, alpha in enumerate(alphas):
            product *= alpha
            alpha_bars[i] = product
        self.betas = betas
        self.n_steps = n_steps
        self.alphas = alphas
        self.alpha_bars = alpha_bars

    ## 前向过程，x_t = sqrt(alpha_bars[t])x0 + sqrt(1 - alpha_bars[t])sps_t
    def sample_forward(self, x, t, eps=None):
        # 没太看懂啥意思，但大概好像是为了并行计算所做的操作
        alpha_bar = self.alpha_bars[t].reshape(-1, 1, 1, 1)
        if eps is None:
            # 它返回一个与输入张量x大小相同的张量，其中填充了均值为0方差为1的正态分布的随机值。
            eps = torch.randn_like(x)
        res = eps * torch.sqrt(1 - alpha_bar) + torch.sqrt(alpha_bar) * x
        return res

    ### 以下是带有引导的反向去噪过程
    def cond_fn(self, x_t, t, y, classifier):
        with torch.enable_grad():
            x_in = x_t.detach().requires_grad_(True)
            classifier.eval()
            logits = classifier(x_in, t)
            log_probs = F.log_softmax(logits, dim=-1)
            selected = log_probs[range(len(logits)), y.view(-1)]
            return torch.autograd.grad(selected.sum(), x_in)[0].float()

    ## 单步反向去噪过程 - 从x_t到x_t-1
    ## simple_var用来控制选择哪种计算方差的方式，两种方法效果都差不多
    def guided_sample_backward_step(self, x_t, t, y, net, classifer, gradient_scale, simple_var=False):
        # 这一块也没看懂啥意思
        n = x_t.shape[0]
        t_tensor = torch.randint(t, t+1, (n,))
        # 使用模型预测噪音
        eps = net(x_t, t_tensor)
        ## 根据训练好的分类器，得到去噪梯度
        if gradient_scale != 0:
            grad = self.cond_fn(x_t, t_tensor, y, classifer)
        else:
            grad = torch.zeros((n, 1, 1, 1))

        if t == 0:
            noise = 0
        else:
            if simple_var:
                var = self.betas[t]
            else:
                var = (1 - self.alpha_bars[t - 1]) / (
                        1 - self.alpha_bars[t]) * self.betas[t]
            noise = torch.randn_like(x_t)
            noise *= torch.sqrt(var)
        mean = (x_t -
                (1 - self.alphas[t]) / torch.sqrt(1 - self.alpha_bars[t]) *
                eps) / torch.sqrt(self.alphas[t])
        new_mean = mean + eps * grad * gradient_scale
        x_t = new_mean + noise
        return x_t


    ## 反向去噪过程 - 从x_T到x_0
    ## y表示采样的标签
    def guided_sample_backward(self, img_shape, y, net, classifer, gradient_scale, step_thresh, device, x = None, simple_var=False):
        if x == None:
            x = torch.randn(img_shape).to(device)
        net = net.to(device)
        torch_y = torch.from_numpy(y)
        for t in range(self.n_steps - 1, -1, -1):
            if t < step_thresh:
                x = self.guided_sample_backward_step(x, t, torch_y, net, classifer, gradient_scale, simple_var)
            else:
                x = self.guided_sample_backward_step(x, t, torch_y, net, classifer, 0, simple_var)
        return x