
from torch.nn.modules.loss import _Loss
import torch
import torch.nn as nn
import torch.nn.functional as F
from params import *
import numpy as np

len_df = np.load('len_df.npy')
torch.autograd.set_detect_anomaly(True)
batch_size = par.batch_size
seq_len = par.seq_len[0]-1

class ImbalLoss(_Loss, Parameters):
    def __init__(self):
        super(ImbalLoss, self).__init__()
        # self.alpha = torch.ones(batch_size,seq_len,3, requires_grad=False).cuda()#1.5
        self.gamma = torch.ones(batch_size, seq_len, 3, requires_grad=False).cuda() * 2 - 0.75#1.25
        self.gamma0 = torch.tensor([2.0], dtype=torch.float).to('cuda')
        self.gamma1 = torch.tensor([2.0], dtype=torch.float).to('cuda')
        self.gamma2 = torch.tensor([2.0], dtype=torch.float).to('cuda')
        self.gammat = torch.tensor([2.0], dtype=torch.float).to('cuda')
        self.point = 0.5
        self.K = 4
        self.eps = 1e-8
        # 每个 KITTI 角度区间对应一个可训练 alpha
        # 初始化值与原来的 alpha_orig_KITTI_ang 相同
        alpha_init = torch.tensor(
            [1.8044, 1.6408, 1.5751, 1.3200, 1.5405, 1.6315, 1.8683],
            dtype=torch.float32,
            device='cuda'
        )

        # 这是需要被优化器更新的参数
        self.alpha = nn.Parameter(alpha_init.clone())
        # self.alpha_orig_KITTI_ang = torch.tensor([1.8044,1.6408,1.5751,1.3200,1.5405,1.6315,1.8683],
            #[1.6703,1.5340,1.4793,1.2667,1.4504,1.5263,1.7235],#[1.7610,1.3521,1.1879,0.5501,1.1012,1.3288,1.9206],
                                             # dtype=torch.float, requires_grad=False).to('cuda')


        self.alpha_orig_KITTI_trans = torch.tensor([1.6970,1.0435,1.9948], dtype=torch.float, requires_grad=False).to('cuda')
        self.register_buffer(
            "grid_ang_KITTI",
            torch.tensor(
                [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15],
                dtype=torch.float32,
                device='cuda'
            )
        )
        # self.grid_ang_KITTI = torch.tensor([-0.15, -0.1, -0.05, 0, 0.05, 0.1, 0.15],
        #                                    dtype=torch.float, requires_grad=False).to('cuda')
        self.grid_trans_KITTI = torch.tensor([0.5, 2, 4.25], dtype=torch.float, requires_grad=False).to('cuda')
        self.delta_ang_KITTI = nn.Parameter(torch.zeros(7)).to('cuda')
        self.record_error = torch.zeros(7).to('cuda')
        self.record_error_t = torch.zeros(3).to('cuda')
        self.count_record = 0.0
        # self.num_KITTI = torch.tensor([142,729,1406,18027,1989,800,75],dtype=torch.float, requires_grad=False).to('cuda')
        self.num_KITTI = torch.tensor([95,583,1162,14279,1805,729,55], dtype=torch.float, requires_grad=False).to('cuda')
        self.num_KITTI_t = torch.tensor([2722,19332,1114], dtype=torch.float, requires_grad=False).to('cuda')


    def forward(self, input,target,mode):
        input = input.clamp(min=-10, max=10)
        if mode == 0:
            # input = input/0.2
            # target = target/0.2
            err1 = (input - target)/1.0
            prediction = (1 + (-self.K * err1).exp()).reciprocal()
        elif mode == 1:
            # input = input/6
            # target = target/6
            err2 = (input - target)/1.0
            prediction = (1 + (-self.K * err2).exp()).reciprocal()

        if mode == 0:
            for i in range(batch_size):
                for j in range(seq_len):

                    with torch.no_grad():
                        # self.alpha[i,j,0] = self.alpha_orig_KITTI_ang[self.find_argmin(target[i,j,0], self.grid_ang_KITTI)] + self.delta_ang_KITTI[self.find_argmin(target[i,j,0], self.grid_ang_KITTI)]
                        if self.find_argmin(target[i, j, 0], self.grid_ang_KITTI) == 3:
                            self.gamma[i, j, 0] = self.gamma0
                        elif self.find_argmin(target[i, j, 0], self.grid_ang_KITTI) < 3:
                            self.gamma[i, j, 0] = self.gamma1
                        elif self.find_argmin(target[i, j, 0], self.grid_ang_KITTI) > 3:
                            self.gamma[i, j, 0] = self.gamma2

        target_angle = target[..., 0]

        # idx 的形状为 [batch_size, seq_len]
        # argmin 对 target 不可导，但 target 通常是标签，不需要梯度
        idx = torch.abs(
            target_angle.unsqueeze(-1) - self.grid_ang_KITTI
        ).argmin(dim=-1)

        # 使用 idx 选择可训练 alpha
        # alpha_angle 的梯度会回传到 self.alpha
        alpha_angle = self.alpha[idx]

        # 构造 [B, T, 3] 的 alpha，保持原代码行为：
        # 第 0 通道使用分桶后的 alpha，第 1、2 通道为 1

        alpha = torch.cat(
            [
                alpha_angle.unsqueeze(-1),
                alpha_angle.unsqueeze(-1),
                alpha_angle.unsqueeze(-1)
            ],
            dim=-1
        )

        print('ALPHA: ', alpha.detach().cpu().numpy(), 'GAMMA2: ', self.gamma2.detach().cpu().numpy(), 'GAMMA0: ', self.gamma0.detach().cpu().numpy(), 'GAMMA1: ', self.gamma1.detach().cpu().numpy())
        QFL = -alpha * abs(self.point - prediction) ** self.gamma * (
                    (1 - self.point) * (1 - prediction).log() + self.point * prediction.log())

        # if mode == 0:
        #     input = input*0.2
        #     target = target*0.2
        # elif mode == 1:
        #     input = input*6
        #     target = target*6
        # QFL = -abs(self.point-prediction)**self.gamma * ((1-self.point)*(1-prediction).log()+self.point*prediction.log())
        # return torch.mean(QFL)
        # return F.mse_loss(input[0:3], target[0:3], size_average=self.size_average, reduce=self.reduce)+100 * F.mse_loss(input[3:6], target[3:6], size_average=self.size_average, reduce=self.reduce)
        # mu1 = torch.zeros(input.size(0),input.size(2)).to('cuda')
        # mu2 = torch.zeros(input.size(0),input.size(2)).to('cuda')
        # sigma1 = torch.ones(input.size(0),input.size(2)).to('cuda')
        # sigma2 = torch.ones(input.size(0),input.size(2)).to('cuda')
        # # print(torch.mean(input[:, :, 1], dim=1, keepdim=True).shape)
        # for i in range(input.size(2)):
        #     mu1[:,i] = torch.mean(input[:, :, i], dim=1, keepdim=False)
        #     mu2[:,i] = torch.mean(target[:, :, i], dim=1, keepdim=False)
        #     sigma1[:,i] = torch.std(input[:, :, i], dim=1, unbiased=True, keepdim=False)
        #     sigma2[:,i] = torch.std(target[:, :, i], dim=1, unbiased=True, keepdim=False)
        #     # print(mu1.shape, mu2.shape, sigma1.shape, sigma2.shape)
        # whs_mu = mu1[:, :3] - mu2[:, :3]
        # mu_distance = whs_mu[:, 0] * whs_mu[:, 0] + whs_mu[:, 1] * whs_mu[:, 1] + whs_mu[:, 2] * whs_mu[:, 2] + self.eps
        # whs_sigma = sigma1[:, :3] - sigma2[:, :3]
        # sigma_distance = whs_sigma[:, 0] * whs_sigma[:, 0] + whs_sigma[:, 1] * whs_sigma[:, 1] + whs_sigma[:, 2] * whs_sigma[:, 2] + self.eps
        # wh_distance = mu_distance + sigma_distance
        # print(wh_distance.shape)
        # print(torch.mean(QFL) , torch.mean(1-torch.exp(-wh_distance)))
        return torch.mean(QFL)# + torch.mean(1-torch.exp(-wh_distance))

    def find_argmin(self, x, target):
        # 计算每个元素与目标值的差的绝对值
        diffs = torch.abs(x - target)
        # 找到最小差值的位置
        closest_index = torch.argmin(diffs)
        return closest_index.item()

    def record_epoch_error(self, input, target, mode):
        # predicted = self.forward(input, target, mode)
        # print(self.count_record)
        if self.count_record > (len_df[0]+len_df[1])/batch_size+10 and self.count_record % torch.round(torch.tensor(((len_df[0]+len_df[1])/batch_size))) == 0:
            # delta_beta = torch.max(torch.stack([(self.record_error[3]/self.num_KITTI[3])/(torch.sum(self.record_error[0:3])/torch.sum(self.num_KITTI[0:3])), (self.record_error[3]/self.num_KITTI[3])/(torch.sum(self.record_error[4:7])/torch.sum(self.num_KITTI[4:7]))]))
            if mode == 0:
                delta_beta1 = (self.record_error[3] / self.num_KITTI[3]) / (
                            torch.sum(self.record_error[0:3]) / torch.sum(self.num_KITTI[0:3]))
                delta_beta2 = (self.record_error[3] / self.num_KITTI[3]) / (
                            torch.sum(self.record_error[4:7]) / torch.sum(self.num_KITTI[4:7]))

            print('delta_beta:', delta_beta1, delta_beta2, 'GAMMA:', self.gamma1, self.gamma2, self.count_record)
            # print('delta_beta:', delta_betat, 'GAMMA:', self.gammat, self.count_record)

            with open('epoch_error_record.txt', 'a') as f:
                f.write("%s " % self.record_error.tolist())
                # f.write("%s %s %s %s %s %s\n" % (delta_beta1.item(), delta_beta2.item(), delta_betat.item(), self.gamma1.item(), self.gamma2.item(), self.gammat.item()))
            self.gamma0 = 2
            if mode == 0:
                if delta_beta1 < 1:
                    self.gamma1 = 2 - (1-delta_beta1) - 0.75
                else:
                    self.gamma1 = 2 + (delta_beta1 - torch.floor(delta_beta1)) - 0.75

                if delta_beta2 < 1:
                    self.gamma2 = 2 - (1-delta_beta2) - 0.75
                else:
                    self.gamma2 = 2 + (delta_beta2 - torch.floor(delta_beta2)) - 0.75

            # self.gamma1 = 2 - delta_beta1 + 1
            # self.gamma2 = 2 - delta_beta2 + 1
            self.record_error = torch.zeros(7).to('cuda')
            self.record_error_t = torch.zeros(3).to('cuda')
        with torch.no_grad():
            if mode == 0:
                for i in range(batch_size):
                    for j in range(seq_len):
                        dif = torch.abs(input[i,j,0]-target[i,j,0])

                        self.record_error[self.find_argmin(target[i, j, 0], self.grid_ang_KITTI)] += dif



                self.count_record += 1

        return self.record_error, self.record_error_t

if __name__ == '__main__':
    criterion1 = ImbalLoss()
    criterion2 = nn.MSELoss()
    # inputs = torch.tensor([[0.0], [0.2], [0.5]], dtype=torch.float32)
    # targets = torch.tensor([[0.01], [0.18], [9.9]], dtype=torch.float32)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inputs = torch.randn(4,7,6).to(device)
    targets = torch.randn(4,7,6).to(device)
    # 前向传播和计算损失
    loss1 = criterion1(inputs, targets, 0)
    loss2 = criterion2(inputs, targets)
    print(f"Loss1: {loss1}", f"Loss2: {loss2}")