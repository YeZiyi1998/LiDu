import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error
import random
import torch
import torch.nn as nn
import argparse
import tqdm
from scipy.stats import pearsonr
from torch.utils.data import DataLoader
from torch.distributions import Normal
import torch.distributions as dist
from plot_functions import *
import json

parser = argparse.ArgumentParser()
parser.add_argument('--density', default=60, type=float)
parser.add_argument('--num_samples', default=5000, type=int)
parser.add_argument('--num_epochs', default=100, type=int)
parser.add_argument('--N', default=100, type=int)
parser.add_argument('--D', default=16, type=int)
parser.add_argument('--random_seed', default=42, type=int)
parser.add_argument('--device', default='8', type=str)
parser.add_argument('--log', default='False', type=str)
parser.add_argument('--zipf_alpha', default=1, type=float)
parser.add_argument('--index', default='False', type=str)
parser.add_argument('--noise', default=0, type=float)
parser.add_argument('--save_path', default='result/result.json', type=str)
parser.add_argument('--method', default='pair_wise', type=str)

args = parser.parse_args()
args.log = True if args.log == 'True' else False
args.index = True if args.index == 'True' else False

device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() and args.device != '-1' else "cpu")
seed = args.random_seed
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# 定义模型类
class ParamModel(nn.Module):
    def __init__(self, N, D):
        super().__init__()
        self.x_param = nn.Parameter(torch.randn(N, D))
        self.y_param = nn.Parameter(torch.randn(N, D))
        self.dropout = nn.Dropout(p=0.2)
    
    def turn_on_dropout(self):
        self.dropout.train()

    def turn_off_dropout(self):
        self.dropout.eval()

    def forward(self, idx1, idx2=None):
        # 获取对应索引的参数
        x = self.x_param[idx1]
        x = self.dropout(x)
        if idx2 is None:
            y = self.y_param[idx1]
            return torch.sum(x * y, dim=1, keepdim=True)
        else:
            y = self.y_param[idx2]
            return torch.sum(x * y, dim=1)

# 定义自定义数据集类
class MatrixDataset(torch.utils.data.Dataset):
    def __init__(self, indices, z_values):
        """
        indices: 矩阵的索引
        z_values: 对应的目标值
        """
        self.indices1 = indices[:, 0]
        self.indices2 = indices[:, 1]
        self.z_values = z_values

    def __len__(self):
        return len(self.indices1)

    def __getitem__(self, idx):
        return (self.indices1[idx], self.indices2[idx], self.z_values[idx])

def compute_test_metrics(model, test_indices, z_tensor):
        # 在测试集上计算pairwise的不确定性和准确率
        test_acc = []
        test_uncertainty = []
        test_index = []
        model.eval()
        model.turn_on_dropout()
        with torch.no_grad():
            # 创建测试集样本对
            n_samples = 1000
            n_iter = 50
            pairs_dataset = []
            for _ in range(n_samples):
                idx1, idx2 = np.random.choice(len(test_indices), 2, replace=False)
                pairs_dataset.append((test_indices[idx1], test_indices[idx2]))
                
            batch_size = 32
            pairs_loader = DataLoader(pairs_dataset, batch_size=batch_size, shuffle=False)
            
            # 批量处理样本对
            for batch_pairs in tqdm.tqdm(pairs_loader):
                batch_idx1 = batch_pairs[0]
                batch_idx2 = batch_pairs[1]
                
                # 存储多次迭代的结果
                outputs1 = torch.zeros(len(batch_idx1), n_iter)
                outputs2 = torch.zeros(len(batch_idx2), n_iter)

                # 多次前向传播
                for iter_idx in range(n_iter):
                    outputs1[:, iter_idx] = model(batch_idx1[:,0], batch_idx1[:,1])
                    outputs2[:, iter_idx] = model(batch_idx2[:,0], batch_idx2[:,1])
                    
                # 计算统计量
                diff_means = (outputs1.mean(dim=1) - outputs2.mean(dim=1)).numpy()
                diff_vars = (outputs1.var(dim=1) + outputs2.var(dim=1)).numpy()
                
                for i in range(len(batch_idx1)):
                    if diff_means[i] == 0:
                        continue

                    value1 = z_tensor[batch_idx1[i][0], batch_idx1[i][1]].item()
                    value2 = z_tensor[batch_idx2[i][0], batch_idx2[i][1]].item()
                    outputs1_i = outputs1[i].numpy()
                    outputs2_i = outputs2[i].numpy()
                    diff_var = np.var(outputs1_i) + np.var(outputs2_i)
                    test_acc.append(((diff_means[i] > 0).tolist() and value1 > value2) or ((diff_means[i] < 0).tolist() and value1 < value2))
                    test_index.append(batch_idx1[i][0].item() + batch_idx1[i][1].item() + batch_idx2[i][0].item() + batch_idx2[i][1].item())
                    normal_dists = dist.Normal(diff_means[i], diff_var)
                    if diff_means[i] > 0:
                        prob_gt_0 = 1 - normal_dists.cdf(torch.tensor(0.0))
                    else:
                        prob_gt_0 = normal_dists.cdf(torch.tensor(0.0))
                    test_uncertainty.append(-prob_gt_0.log().mean().item())
        
        return test_acc, test_uncertainty, test_index

def compute_test_metrics_point_wise(model, test_indices, z_tensor):
        # 在测试集上计算pairwise的不确定性和准确率
        test_acc = []
        test_uncertainty = []
        test_index = []
        model.eval()
        model.turn_on_dropout()
        with torch.no_grad():
            # 创建测试集样本对
            n_samples = 1000
            n_iter = 50
            pairs_dataset = []
            for _ in range(n_samples):
                idx1, idx2 = np.random.choice(len(test_indices), 2, replace=False)
                pairs_dataset.append((test_indices[idx1], test_indices[idx2]))
                
            batch_size = 32
            pairs_loader = DataLoader(pairs_dataset, batch_size=batch_size, shuffle=False)
            
            # 批量处理样本对
            for batch_pairs in tqdm.tqdm(pairs_loader):
                batch_idx1 = batch_pairs[0]
                batch_idx2 = batch_pairs[1]
                
                # 存储多次迭代的结果
                outputs1 = torch.zeros(len(batch_idx1), n_iter)
                outputs2 = torch.zeros(len(batch_idx2), n_iter)

                # 多次前向传播
                for iter_idx in range(n_iter):
                    outputs1[:, iter_idx] = model(batch_idx1[:,0], batch_idx1[:,1])
                    outputs2[:, iter_idx] = model(batch_idx2[:,0], batch_idx2[:,1])
                    
                # 计算统计量
                diff_means = (outputs1.mean(dim=1) - outputs2.mean(dim=1)).numpy()
                
                for i in range(len(batch_idx1)):
                    if diff_means[i] == 0:
                        continue

                    value1 = z_tensor[batch_idx1[i][0], batch_idx1[i][1]].item()
                    value2 = z_tensor[batch_idx2[i][0], batch_idx2[i][1]].item()
                    outputs1_i = outputs1[i].numpy()
                    outputs2_i = outputs2[i].numpy()
                    diff_var = np.var(outputs1_i) + np.var(outputs2_i)
                    test_acc.append(((diff_means[i] > 0).tolist() and value1 > value2) or ((diff_means[i] < 0).tolist() and value1 < value2))
                    test_index.append(batch_idx1[i][0].item() + batch_idx1[i][1].item() + batch_idx2[i][0].item() + batch_idx2[i][1].item())
                    test_uncertainty.append(diff_var.item())
        
        return test_acc, test_uncertainty, test_index

if __name__ == "__main__":
    # 样本数量
    N = args.N
    # 向量维度
    D = args.D
    # bug在于生成数据的时候，x和y的每个取值要么只在训练集，要么只在测试集，但实际上应该成对的
    # 随机生成 t_x 和 t_y，用于每个维度的独立生成
    t_x = 2 * np.pi * np.random.rand(N, D)  # x 的每个维度有独立的 t 参数
    t_y = 2 * np.pi * np.random.rand(N, D)  # y 的每个维度有独立的 t 参数
    # 生成 x 和 y 的每个维度
    # x 的每个维度为 cos(t_x) + sin(t_x) 的组合，加噪声
    x = np.cos(t_x) + np.sin(t_x)
    # y 的每个维度为 sin(t_y) - cos(t_y) 的组合，加噪声
    y = np.sin(t_y) - np.cos(t_y)
    # 计算目标值 z = f(x, y) = sum(x * y)（逐点相乘后求和）
    z = np.dot(x, y.T)
    # 添加噪声
    z += np.random.normal(0, args.noise, (N, N))
    # 转换目标值为tensor
    z_tensor = torch.FloatTensor(z)
    # 创建数据集和数据加载器
    train_size = int(N * N * args.density / 100) - N  # 根据density参数计算训练集大小
    indices = []
    probs = []
    global_idx = []
    train_indices = []
    for i in range(N):
        for j in range(N):
            indices.append((i, j))
            if i == j:
                train_indices.append(i*N+j)
            else:
                probs.append(1/((i + j + 1)**args.zipf_alpha))
                global_idx.append(i*N+j)
    probs = np.array(probs) / sum(probs) 
    indices = np.array(indices)
    # 根据density参数划分训练集
    train_indices = np.concatenate((np.random.choice(global_idx, train_size, replace=False, p=probs), train_indices))
    # 从剩余数据中随机采样验证集和测试集
    remaining_probs = probs[~np.isin(global_idx, train_indices)]
    remaining_probs = remaining_probs / remaining_probs.sum()
    remaining_indices = np.array(global_idx)[~np.isin(global_idx, train_indices)]
    args.num_samples = min(args.num_samples, len(remaining_indices)//2)
    val_test_indices = np.random.choice(len(remaining_indices), args.num_samples * 2, replace=False, p=remaining_probs)
    val_indices = remaining_indices[val_test_indices[:args.num_samples]]
    test_indices = remaining_indices[val_test_indices[args.num_samples:]]
    train_indices = indices[train_indices]
    val_indices = indices[val_indices]
    test_indices = indices[test_indices]
    # 创建数据集
    train_dataset = MatrixDataset(torch.LongTensor(train_indices), z_tensor[train_indices[:,0], train_indices[:,1]])
    val_dataset = MatrixDataset(torch.LongTensor(val_indices), z_tensor[val_indices[:,0], val_indices[:,1]])
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

    # 初始化模型
    model = ParamModel(N, D)
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    criterion = nn.MSELoss()

    # 初始化早停相关变量
    best_loss = float('inf')
    patience = 10  # 容忍多少轮loss不下降
    patience_counter = 0
    best_state_dict = None

    for epoch in range(args.num_epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0
        for batch_idx1, batch_idx2, batch_z in train_loader:
            batch_z = batch_z.to(device)
            pred_z = model(batch_idx1, batch_idx2)
            loss = criterion(pred_z, batch_z)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        train_loss = epoch_loss / len(train_loader)
        
        # 验证阶段
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_idx1, batch_idx2, batch_z in val_loader:
                batch_z = batch_z.to(device)
                pred_z = model(batch_idx1, batch_idx2)
                val_loss += criterion(pred_z, batch_z).item()
        val_loss = val_loss / len(val_loader)
        
        # 早停检查
        if val_loss < best_loss:
            best_loss = val_loss
            best_state_dict = model.state_dict()
            patience_counter = 0
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'早停在第 {epoch+1} 轮')
            model.load_state_dict(best_state_dict)
            break
        if args.log:
            print(f'轮次 [{epoch+1}/{args.num_epochs}], 训练损失: {train_loss:.6f}, 验证损失: {val_loss:.6f}')
    print(f'验证损失: {best_loss:.6f}')

    if args.method != 'point_wise':
        test_acc, test_uncertainty, test_index = compute_test_metrics(model, test_indices, z_tensor)
    else:
        test_acc, test_uncertainty, test_index = compute_test_metrics_point_wise(model, test_indices, z_tensor)

    print(f"测试集平均准确率: {np.mean(test_acc):.4f} 平均不确定性: {np.mean(test_uncertainty):.4f}")
    print('测试集Pearson相关系数:', pearsonr(test_uncertainty, test_acc))

    if args.index:
        print('plot index')
        plot_acc_pearsonr_index(test_acc, test_uncertainty, test_index)
        with open(args.save_path, 'w') as f:
            json.dump({'acc': test_acc, 'uq': test_uncertainty,  'index': test_index}, f)
    else:
        plot_acc_pearsonr(test_acc, test_uncertainty)
        with open(args.save_path, 'w') as f:
            json.dump({'acc': test_acc, 'uq': test_uncertainty}, f)
