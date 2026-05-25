import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import random
from tqdm import tqdm
import networkx as nx
from mask import gen_mask
from input import gen_input1, gen_input2
from util import *
from graphcnn import Discriminator
import pickle
import copy
import os
from division import hash_func_map, features_func_map, division_func_map, get_node_id
from collections import Counter
from time import time

criterion = nn.CrossEntropyLoss()   #交叉熵损失函数

#联邦平均公式，用于计算权重的平均值
def average_weights(w):
    """
    Returns the average of the weights.
    """
    w_avg = copy.deepcopy(w[0])    #创建一个新的权重字典，作为最终的结果字典。选择 w[0] 是因为所有权重字典结构相同，只需复制一个初始化即可。
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg

# 服务器聚合函数
def server_robust_agg(w):
    """
    用于聚合客户端权重的服务器函数
    """
    w_avg = copy.deepcopy(w[0])
    for key in w_avg.keys():
        for i in range(1, len(w)):
            w_avg[key] += w[i][key]
        w_avg[key] = torch.div(w_avg[key], len(w))
    return w_avg

def train(args, model, device, train_graphs, optimizer, epoch, tag2index):
    model.train()

    total_iters = args.iters_per_epoch    #训练迭代轮数

    loss_accum = 0   #总损失累计
    for pos in range(total_iters):
        selected_idx = np.random.permutation(len(train_graphs))[:args.batch_size] #  从训练数据集中随机选择一个批次的数据索引

        batch_graph = [train_graphs[idx] for idx in selected_idx]  # 选择出相应的图数据，形成 一个批次的训练数据

        output = model(batch_graph)
        labels = torch.LongTensor([graph.label for graph in batch_graph]).to(device)

        # compute loss 计算损失
        loss = criterion(output, labels)

        # backprop   
        if optimizer is not None:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        loss = loss.detach().cpu().numpy()
        loss_accum += loss

    average_loss = loss_accum / total_iters
    return average_loss   #返回平均损失

def pass_data_iteratively(model, graphs, minibatch_size=1):
    model.eval()
    output = []
    idx = np.arange(len(graphs))
    for i in range(0, len(graphs), minibatch_size):
        sampled_idx = idx[i:i+minibatch_size]
        if len(sampled_idx) == 0:
            continue
        output.append(model([graphs[j] for j in sampled_idx]).detach())
    return torch.cat(output, 0)

def test_clean_no(args, model, device, test_graphs, tag2index): #用于划分前 干净图 测试
    model.eval()

    output = pass_data_iteratively(model, test_graphs)
    pred = output.max(1, keepdim=True)[1]
    print("pred(干净) :", pred.view(-1))

    labels = torch.LongTensor([graph.label for graph in test_graphs]).to(device)
    print("干净: ", labels)
    correct = pred.eq(labels.view_as(pred)).sum().cpu().item()
    acc_test = correct / float(len(test_graphs))

    print("accuracy test（干净图分割前）: %f" % acc_test)

    return acc_test

def test_clean(args, model, device, test_graph_groups, tag2index): #用于划分后 干净图 测试
    """
    按原始图的子图分组进行预测，并返回最终的多数投票预测结果
    :param args: 传入的参数
    :param model: 训练好的 GNN 模型
    :param device: 运行设备
    :param test_graph_groups: 二级列表，每个元素是一个原始图的所有子图
    :param tag2index: 标签索引映射
    :return: 原始图的最终预测精度
    """
    model.eval()
    final_predictions = []  # 存储每个原始图的最终预测

    for idx, subgraphs in enumerate(test_graph_groups):  # 遍历每个原始图的子图组
        if not subgraphs:  # 防止空子图组
            continue

        # **对子图进行模型预测**
        output = pass_data_iteratively(model, subgraphs)  # 预测所有子图
        preds = output.max(1, keepdim=True)[1]  # 获取预测标签
        preds = preds.view(-1).tolist()  # 转换为列表

        # 真实标签（一般每个子图都继承自原图）
        true_labels = [g.label for g in subgraphs]

        # **多数投票**
        most_common_pred = Counter(preds).most_common(1)[0][0]
        final_predictions.append(most_common_pred)  # 存储最终预测

        # **打印该原始图的子图预测结果**
        print(f"原始图 {idx + 1} 的干净子图 原始标签： {true_labels} ,预测结果: {preds} -> 多数投票: {most_common_pred}")

    # **获取原始图的真实标签**
    labels = torch.LongTensor([subgraphs[0].label for subgraphs in test_graph_groups if isinstance(subgraphs, list) and len(subgraphs) > 0]).to(device)

    # **检查长度匹配**
    assert len(final_predictions) == len(labels), f"预测数量 {len(final_predictions)} 与真实标签数量 {len(labels)} 不匹配"

    # **计算最终精度**
    correct = sum([1 for i in range(len(final_predictions)) if final_predictions[i] == labels[i].item()])
    acc_test = correct / float(len(final_predictions))

    print("clean accuracy (干净图分割后 越大越好): %f" % acc_test)
    return acc_test

def test_back_no(args, model, device, test_graphs, tag2index):  #用于划分前 后门图 测试
    model.eval()

    output = pass_data_iteratively(model, test_graphs)
    pred = output.max(1, keepdim=True)[1]
    print("pred(后门) :", pred.view(-1))

    labels = torch.LongTensor([graph.label for graph in test_graphs]).to(device)
    print("后门: ", labels)
    correct = pred.eq(labels.view_as(pred)).sum().cpu().item()
    acc_test = correct / float(len(test_graphs))

    print("accuracy test（后门无分割）: %f" % acc_test)

    return acc_test

def test_back(args, model, device, test_graph_groups, tag2index): #用于划分后 后门图 测试
    """
    按原始图的子图分组进行预测，并返回最终的多数投票预测结果
    :param args: 传入的参数
    :param model: 训练好的 GNN 模型
    :param device: 运行设备
    :param test_graph_groups: 二级列表，每个元素是一个原始图的所有子图
    :param tag2index: 标签索引映射
    :return: 原始图的最终预测精度
    """
    model.eval()
    final_predictions = []  # 存储每个原始图的最终预测

    for idx, subgraphs in enumerate(test_graph_groups):  # 遍历每个原始图的子图组
        if not subgraphs:  # 防止空子图组
            continue
        with torch.no_grad():  # 禁用梯度计算以节省内存和计算
        # **对子图进行模型预测**
           output = pass_data_iteratively(model, subgraphs)  # 预测所有子图
        preds = output.max(1, keepdim=True)[1]  # 获取预测标签
        preds = preds.view(-1).tolist()  # 转换为列表

        # 真实标签（一般每个子图都继承自原图）
        true_labels = [g.label for g in subgraphs]

        # **多数投票**
        most_common_pred = Counter(preds).most_common(1)[0][0]
        final_predictions.append(most_common_pred)  # 存储最终预测

        # **打印该原始图的子图预测结果**
        print(f"原始图 {idx + 1} 的后门子图 原始标签： {true_labels} ,预测结果: {preds} -> 多数投票: {most_common_pred}")

    # **获取原始图的真实标签**
    labels = torch.LongTensor([subgraphs[0].label for subgraphs in test_graph_groups if isinstance(subgraphs, list) and len(subgraphs) > 0]).to(device)

    # **检查长度匹配**
    assert len(final_predictions) == len(labels), f"预测数量 {len(final_predictions)} 与真实标签数量 {len(labels)} 不匹配"

    # **计算最终精度**
    correct = sum([1 for i in range(len(final_predictions)) if final_predictions[i] == labels[i].item()])
    acc_test = correct / float(len(final_predictions))

    print("Backdoor accuracy (越小说明防御住): %f" % acc_test)
    return acc_test

def bkd_cdd_test(graphs, target_label):  #筛选出标签不等于 target_label 的图的索引。
    backdoor_graphs_indexes = []
    for graph_idx in range(len(graphs)):
        if graphs[graph_idx].label != target_label: 
            backdoor_graphs_indexes.append(graph_idx)
    return backdoor_graphs_indexes

def bkd_cdd(num_backdoor_train_graphs, graphs, target_label, dataset):  #从给定的图数据集中选择一些"后门图"（backdoor graphs），这些图的标签不是目标标签 target_label，并将它们返回
    if dataset == 'MUTAG':
        num_backdoor_train_graphs = 1
    
    temp_n = 0
    backdoor_graphs_indexes = []
    for graph_idx in range(len(graphs)):
        if graphs[graph_idx].label != target_label and temp_n < num_backdoor_train_graphs:
            backdoor_graphs_indexes.append(graph_idx)
            temp_n += 1
    
    return backdoor_graphs_indexes

def transform_dataset_dis_bkd(train_graphs, test_graphs, avg_nodes, args):
    """
    为S2VGraph格式的图数据注入后门触发器，类似于dis_bkd_fedgnn中的方法
    返回: 训练集后门图, 测试集后门图, 触发器图结构, 被修改图的索引
    """
    # 计算触发器节点数量
    num_trigger_nodes = args.triggersize
    
    # 根据选择的模型类型生成触发器
    if args.trigger_type == 'erdos_renyi':
        G_trigger = nx.erdos_renyi_graph(num_trigger_nodes, args.er_prob, directed=False)
    elif args.trigger_type == 'barabasi_albert':
        # 确保m参数小于节点数
        m = min(args.ba_m, num_trigger_nodes-1)
        G_trigger = nx.barabasi_albert_graph(num_trigger_nodes, m)
    elif args.trigger_type == 'watts_strogatz':
        # 确保k参数合法(必须小于n且为偶数)
        k = min(args.ws_k, num_trigger_nodes-1)
        if k % 2 != 0:
            k -= 1
        G_trigger = nx.watts_strogatz_graph(num_trigger_nodes, k, args.ws_p)
    elif args.trigger_type == 'random_regular':
        # 确保d*n是偶数且d<n
        d = min(args.rr_d, num_trigger_nodes-1)
        if (d * num_trigger_nodes) % 2 != 0:
            if num_trigger_nodes % 2 != 0:
                d -= 1
        G_trigger = nx.random_regular_graph(d, num_trigger_nodes)
    else:
        # 默认使用Erdős-Rényi
        print(f"未知触发器类型: {args.trigger_type}，使用默认ER模型")
        G_trigger = nx.erdos_renyi_graph(num_trigger_nodes, 0.8, directed=False)

    # 处理训练数据集
    train_untarget_idx = []
    train_trigger_graphs = []
    final_idx = []
    
    # 收集所有非目标类别样本的索引
    for idx, graph in enumerate(train_graphs):
        if graph.label != args.target and len(train_trigger_graphs) < args.num_backdoor_train_graphs:
            if len(graph.g) > num_trigger_nodes:  # 确保图的节点数足够，图节点数量比触发器节点数多
                train_trigger_graphs.append(copy.deepcopy(graph))
                train_untarget_idx.append(idx)
                final_idx.append(idx)
    
    # 为选中的训练图注入触发器
    for graph in train_trigger_graphs:
        # 固定：选择度最高的 top-k 节点作为触发器位置
        deg_list = sorted(list(dict(graph.g.degree).items()), key=lambda x: x[1], reverse=True)
        trigger_idx = [nid for nid, _ in deg_list[:num_trigger_nodes]]

        graph.trigger_idx = trigger_idx   # 记录触发器节点（训练图）

        # 根据G_trigger的结构添加或修改边
        for i in range(num_trigger_nodes-1):
            for j in range(i+1, num_trigger_nodes):
                # 检查G_trigger中是否有边
                if G_trigger.has_edge(i, j):
                    # 如果G_trigger中有边，确保原图中也有这条边
                    if not graph.g.has_edge(trigger_idx[i], trigger_idx[j]):
                        graph.g.add_edge(trigger_idx[i], trigger_idx[j])
                    graph.edge_mat[trigger_idx[i], trigger_idx[j]] = 1
                    graph.edge_mat[trigger_idx[j], trigger_idx[i]] = 1
                else:
                    # 如果G_trigger中没有边，确保原图中也没有这条边
                    if graph.g.has_edge(trigger_idx[i], trigger_idx[j]):
                        graph.g.remove_edge(trigger_idx[i], trigger_idx[j])
                    graph.edge_mat[trigger_idx[i], trigger_idx[j]] = 0
                    graph.edge_mat[trigger_idx[j], trigger_idx[i]] = 0
        
        # 更新节点度标签
        graph.node_tags = list(dict(graph.g.degree).values())
        
        # 更改标签为目标标签
        graph.label = args.target
    
    # 处理测试数据集
    test_trigger_graphs = []
    for graph in test_graphs:
        if graph.label != args.target:
            test_graph_copy = copy.deepcopy(graph)
            
            # 确保图有足够的节点
            if len(test_graph_copy.g) <= num_trigger_nodes:
                continue
                
            deg_list = sorted(list(dict(graph.g.degree).items()), key=lambda x: x[1], reverse=True)
            trigger_idx = [nid for nid, _ in deg_list[:num_trigger_nodes]]

            test_graph_copy.trigger_idx = trigger_idx   # 记录触发器节点（测试图）

            # 根据G_trigger的结构添加或修改边
            for i in range(num_trigger_nodes-1):
                for j in range(i+1, num_trigger_nodes):
                    # 检查G_trigger中是否有边
                    if G_trigger.has_edge(i, j):
                        # 如果G_trigger中有边，确保原图中也有这条边
                        if not test_graph_copy.g.has_edge(trigger_idx[i], trigger_idx[j]):
                            test_graph_copy.g.add_edge(trigger_idx[i], trigger_idx[j])
                        test_graph_copy.edge_mat[trigger_idx[i], trigger_idx[j]] = 1
                        test_graph_copy.edge_mat[trigger_idx[j], trigger_idx[i]] = 1
                    else:
                        # 如果G_trigger中没有边，确保原图中也没有这条边
                        if test_graph_copy.g.has_edge(trigger_idx[i], trigger_idx[j]):
                            test_graph_copy.g.remove_edge(trigger_idx[i], trigger_idx[j])
                        test_graph_copy.edge_mat[trigger_idx[i], trigger_idx[j]] = 0
                        test_graph_copy.edge_mat[trigger_idx[j], trigger_idx[i]] = 0
            
            # 更新节点度标签
            test_graph_copy.node_tags = list(dict(test_graph_copy.g.degree).values())
            
            # 更改标签为目标标签
            test_graph_copy.label = args.target
            test_trigger_graphs.append(test_graph_copy)
    
    return train_trigger_graphs, test_trigger_graphs, G_trigger, final_idx

# 为测试数据集生成全局触发器
def inject_global_trigger_test(test_graphs, triggers, args):
    """
    为测试数据集生成全局触发器样本
    """
    test_global_trigger = []
    num_trigger_nodes = args.triggersize  # 每个触发器的节点数
    
    # 如果没有触发器，返回空列表
    if not triggers:
        return test_global_trigger
    
    for idx, graph in enumerate(test_graphs):
        if graph.label != args.target:  # 只对非目标类别的图进行处理
            modified_graph = copy.deepcopy(graph)
            
            print("===")
            print("Graph:", graph.name if hasattr(graph, "name") else idx)
            print("Original nodes:", len(graph.g))
            print("After modify:", len(modified_graph.g))
            print("Trigger nodes:", num_trigger_nodes)
            
            # 确保图的节点数足够
            if len(modified_graph.g) < num_trigger_nodes:
                continue
                
            # 选择触发器节点位置
            deg_list = sorted(list(dict(modified_graph.g.degree).items()), key=lambda x: x[1], reverse=True)
            trigger_idx = [nid for nid, _ in deg_list[:num_trigger_nodes]]
            # 应用第一个触发器模式（为简化，这里只使用一个触发器）
            trigger = triggers[0]
            
            # 根据触发器结构添加或修改边
            for i in range(num_trigger_nodes-1):
                for j in range(i+1, num_trigger_nodes):
                    # 检查触发器中是否有边
                    if trigger.has_edge(i, j):
                        # 如果触发器中有边，确保原图中也有这条边
                        if not modified_graph.g.has_edge(trigger_idx[i], trigger_idx[j]):
                            modified_graph.g.add_edge(trigger_idx[i], trigger_idx[j])
                        modified_graph.edge_mat[trigger_idx[i], trigger_idx[j]] = 1
                        modified_graph.edge_mat[trigger_idx[j], trigger_idx[i]] = 1
                    else:
                        # 如果触发器中没有边，确保原图中也没有这条边
                        if modified_graph.g.has_edge(trigger_idx[i], trigger_idx[j]):
                            modified_graph.g.remove_edge(trigger_idx[i], trigger_idx[j])
                        modified_graph.edge_mat[trigger_idx[i], trigger_idx[j]] = 0
                        modified_graph.edge_mat[trigger_idx[j], trigger_idx[i]] = 0
            
            # 更新节点度标签
            modified_graph.node_tags = list(dict(modified_graph.g.degree).values())
            
            # 更改标签为目标标签
            modified_graph.label = args.target
            test_global_trigger.append(modified_graph)
    
    print("Total test graphs with global trigger injected:", len(test_global_trigger))
    return test_global_trigger


def main():
    # Training settings
    parser = argparse.ArgumentParser(
        description='PyTorch graph convolutional neural net for whole-graph classification')
    parser.add_argument('--port', type=str, default="acm4",
                        help='name of sever')
    parser.add_argument('--dataset', type=str, default="IMDBBINARY",
                        help='name of dataset (default: MUTAG,PROTEINS,PTC,IMDBBINARY)')
    parser.add_argument('--num_agents', type=int, default=20,
                        help="number of agents:n")
    parser.add_argument('--num_corrupt', type=int, default=4,
                        help="number of corrupt agents")
    parser.add_argument('--frac_epoch', type=float, default=0.5,
                        help='fraction of users are chosen') 
    parser.add_argument('--is_Customized', type=int, default=0,
                        help='is_Customized') 
    parser.add_argument('--is_test', type=int, default=1,
                        help='is_test')           
    parser.add_argument('--is_defense', type=int, default=1,
                        help='is_defense')                                    
    parser.add_argument('--triggersize', type=int, default=4,
                        help='number of nodes in a clique (trigger size)')
    parser.add_argument('--target', type=int, default=0,
                        help='targe class (default: 0)')
    parser.add_argument('--device', type=int, default=0,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--batch_size', type=int, default=128, 
                        help='input batch size for training (default: 32)')
    parser.add_argument('--iters_per_epoch', type=int, default=1,
                        help='number of iterations per each epoch (default: 50)')
    parser.add_argument('--epochs', type=int, default=200,
                        help='number of epochs to train (default: 200)')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='learning rate (default: 0.01)')
    parser.add_argument('--n_epoch', type=int, default=1,
                        help='Ratio of training rounds')
    parser.add_argument('--epoch_backdoor', type=int, default=0,
                        help='epoch to start backdoor attack (default: 0)')
    parser.add_argument('--num_backdoor_train_graphs', type=int, default=1,
                        help='Ratio of malicious training data -> number')                    
    parser.add_argument('--n_train_D', type=int, default=1,
                        help='training rounds')
    parser.add_argument('--n_train_G', type=int, default=1,
                        help='training rounds')   
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='coefficient')                                    
    parser.add_argument('--seed', type=int, default=0,
                        help='random seed for splitting the dataset into 10 (default: 0)')
    parser.add_argument('--fold_idx', type=int, default=0,
                        help='the index of fold in 10-fold validation. Should be less then 10.')
    parser.add_argument('--num_layers', type=int, default=5,
                        help='number of layers INCLUDING the input one (default: 5)')
    parser.add_argument('--num_mlp_layers', type=int, default=2,
                        help='number of layers for MLP EXCLUDING the input one (default: 2). 1 means linear model.')
    parser.add_argument('--hidden_dim', type=int, default=64,
                        help='number of hidden units (default: 64)')
    parser.add_argument('--final_dropout', type=float, default=0.5,
                        help='final layer dropout (default: 0.5)')
    parser.add_argument('--graph_pooling_type', type=str, default="sum", choices=["sum", "average"],
                        help='Pooling for over nodes in a graph: sum or average')
    parser.add_argument('--neighbor_pooling_type', type=str, default="sum", choices=["sum", "average", "max"],
                        help='Pooling for over neighboring nodes: sum, average or max')
    parser.add_argument('--learn_eps', action="store_true", default=False,
                        help='Whether to learn the epsilon weighting for the center nodes. Does not affect training accuracy though.')
    parser.add_argument('--degree_as_tag', action="store_true", default=True,
                        help='let the input node features be the degree of nodes (heuristics for unlabeled graph)')
    parser.add_argument('--topo_thrd', type=float, default=0.5, 
                       help="threshold for topology generator")
    parser.add_argument('--topo_activation', type=str, default='sigmoid', 
                        help="activation function for topology generator")
    parser.add_argument('--feat_activation', type=str, default='relu', 
                       help="activation function for feature generator")
    parser.add_argument('--feat_thrd', type=float, default=0, 
                       help="threshold for feature generator (only useful for binary feature)")
    parser.add_argument('--filename', type=str, default="output",
                        help='output file')
    parser.add_argument('--filenamebd', type=str, default="output_bd",
                        help='output backdoor file')
    

    # 添加触发器生成相关超参数
    parser.add_argument('--trigger_type', type=str, default='erdos_renyi',
                        choices=['erdos_renyi', 'barabasi_albert', 'watts_strogatz', 'random_regular'],
                        help='触发器图结构生成类型')
    parser.add_argument('--er_prob', type=float, default=0.8, 
                        help='Erdős-Rényi模型的边概率')
    parser.add_argument('--ba_m', type=int, default=2, 
                        help='Barabási-Albert模型中每个新节点的连接数')
    parser.add_argument('--ws_k', type=int, default=4, 
                        help='Watts-Strogatz模型中每个节点的邻居数')
    parser.add_argument('--ws_p', type=float, default=0.3, 
                        help='Watts-Strogatz模型的重连概率')
    parser.add_argument('--rr_d', type=int, default=3, 
                        help='随机正则图中每个节点的度')


    parser.add_argument("--num_group", type=int, default=5,
                        help="Number of groups to divide the graph into")
    

    args = parser.parse_args()
    args.features_func = features_func_map.get('id', None)
    args.hash_method = 'md5'
    args.hash_func = hash_func_map.get(args.hash_method, None)
    # 使用纯哈希划分，不依赖节点重要性模型
    args.division_method = 'node'
    args.division_func = division_func_map.get(args.division_method, None)

    # 设置随机种子
    torch.manual_seed(100) 
    np.random.seed(100) 
    random.seed(100)
    device = torch.device("cuda:" + str(args.device)) if torch.cuda.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(3407)
    
    # 加载数据
    graphs, num_classes, tag2index = load_data(args.dataset, args.degree_as_tag)

    train_graphs, test_graphs, test_idx = separate_data(graphs, args.seed, args.fold_idx)
    print('#train_graphs:', len(train_graphs), '#test_graphs:', len(test_graphs))
    print('input dim:', train_graphs[0].node_features.shape[1])

    # 计算平均节点数，用于触发器生成
    nodenums1 = [len(test_graphs[idx].g.adj) for idx in range(len(test_graphs))]
    nodemaxs1 = max(nodenums1) 
    avg_nodes1 = sum(nodenums1) / len(nodenums1)
    nodenums2 = [len(train_graphs[idx].g.adj) for idx in range(len(train_graphs))]
    nodemaxs2 = max(nodenums2) 
    avg_nodes2 = sum(nodenums2) / len(nodenums2)
    nodemax = max(nodemaxs1,nodemaxs2) 
    avg_nodes = max(avg_nodes1, avg_nodes2)  # 取测试集和训练集的平均节点数的最大值
    featdim = train_graphs[0].node_features.shape[1]
    
    # 划分数据给各个客户端
    train_data_size = len(train_graphs)
    client_data_size = int(train_data_size / args.num_agents)
    split_data_size = [client_data_size for i in range(args.num_agents - 1)]
    split_data_size.append(train_data_size - client_data_size * (args.num_agents - 1))
    train_graphs_split = torch.utils.data.random_split(train_graphs, split_data_size)
    
    # 获取每个客户端的训练数据
    train_client_graphs = []
    for split in train_graphs_split:
        client_graphs = [split[i] for i in range(len(split))]
        train_client_graphs.append(client_graphs)
    
    # 初始化全局模型
    global_model = Discriminator(args.num_layers, args.num_mlp_layers, train_graphs[0].node_features.shape[1],
                        args.hidden_dim, num_classes, args.final_dropout, args.learn_eps, 
                        args.graph_pooling_type, args.neighbor_pooling_type, device).to(device)
    
    optimizer_D = optim.Adam(global_model.parameters(), lr=args.lr)
    scheduler_D = optim.lr_scheduler.ReduceLROnPlateau(optimizer_D, patience=10)
    test_graphs_trigger = copy.deepcopy(test_graphs)
    test_backdoor = bkd_cdd_test(test_graphs_trigger, args.target)

    # 准备联邦后门攻击所需的数据结构
    triggers = []
    train_backdoor_datasets = []
    test_backdoor_datasets = []
    
    # 为恶意客户端生成后门触发器和数据
    for i in range(args.num_corrupt):
        train_trigger_graphs, test_trigger_graphs, G_trigger, final_idx = transform_dataset_dis_bkd(
            train_client_graphs[i], test_graphs, avg_nodes, args)
        
        triggers.append(G_trigger)
        train_backdoor_datasets.append(train_trigger_graphs)
        test_backdoor_datasets.append(test_trigger_graphs)
        
        # 更新恶意客户端的训练数据：包含后门样本+干净样本
        clean_graphs = [train_client_graphs[i][j] for j in range(len(train_client_graphs[i])) if j not in final_idx]
        train_client_graphs[i] = train_trigger_graphs + clean_graphs
    
    # 生成全局触发器测试集
    test_global_trigger = []
    test_global_trigger = inject_global_trigger_test(test_graphs, triggers, args)
    print("1")
    # 为训练准备数据
    Ainput_train = {}
    Xinput_train = {}
    for id in range(args.num_agents):
        try:
            t0 = time()
            print(f"[gen_input1] start client {id} ({len(train_client_graphs[id])} graphs)")
            Ainput_train[id], Xinput_train[id] = gen_input1(train_client_graphs[id], nodemax)
            t1 = time()
            print(f"[gen_input1] finish client {id} in {t1 - t0:.1f}s")
        except Exception as e:
            print(f"[gen_input1][ERROR] client {id} failed: {e}")
            Ainput_train[id] = {}
            Xinput_train[id] = {}    
    print("1111")
    # 为测试数据生成输入
    Ainput_test, Xinput_test = gen_input2(test_graphs_trigger, test_backdoor, nodemax)
    
    # 初始化全局权重
    global_weights = global_model.state_dict()
    print("初始化全局模型参数。")
    # 创建客户端本地模型、优化器和调度器
    local_models = {}
    local_optimizers = {}
    local_schedulers = {}
    
    for id in range(args.num_agents):
        local_models[id] = copy.deepcopy(global_model)
        local_optimizers[id] = optim.Adam(local_models[id].parameters(), lr=args.lr)
        local_schedulers[id] = optim.lr_scheduler.StepLR(local_optimizers[id], step_size=50, gamma=0.5)
    
    print("初始化FL训练过程。")
    # 创建日志文件
    seed = 100
    log_file = open(f"{seed}_{args.is_defense}_{args.dataset}_{args.num_group}_{args.hash_method}_{args.num_agents}_{args.num_corrupt}_{args.division_method}-test1.txt", "w")
    log_file.write("Epoch, Loss, Backdoor_Accuracy_no, Backdoor_Accuracy\n")
    
    # 主训练循环
    for epoch in tqdm(range(1, args.epochs + 1)):
        local_weights, local_losses = [], []
        
        
        
        # 选择本轮参与训练的客户端
        m = max(int(args.frac_epoch * args.num_agents), 1)
        idxs_users = np.random.choice(range(args.num_agents), m, replace=False)
        print("选中的客户端:", idxs_users)
        
        # 逐个客户端训练
        for id in idxs_users:
            # 加载全局模型到本地
            local_models[id].load_state_dict(copy.deepcopy(global_weights))
            
            # 普通训练
            loss = train(args, local_models[id], device, train_client_graphs[id], local_optimizers[id], epoch, tag2index)
            
            if id not in range(args.num_corrupt):
                # 应用图分割防御（只有启用防御时才执行）
                if args.is_defense:
                    subgraph = sum([args.division_func(graph, args) 
                                for graph in copy.deepcopy(train_client_graphs[id])], start=[])
                    subloss = train(args, local_models[id], device, subgraph, local_optimizers[id], epoch, tag2index)
            
            # 收集本地权重和损失
            l_weights = copy.deepcopy(local_models[id].state_dict())
            local_weights.append(l_weights)
            local_losses.append(loss)
            
            # 更新本地学习率
            if hasattr(local_schedulers[id], 'step'):
                local_schedulers[id].step()
        
        # 模型聚合
        if args.is_defense:
            global_weights = server_robust_agg(local_weights)  # 可以替换为其他防御聚合算法
        else:
            global_weights = average_weights(local_weights)
            
        # 更新全局模型
        global_model.load_state_dict(global_weights)
        
        # 更新学习率
        loss_avg = sum(local_losses) / len(local_losses)
        scheduler_D.step(loss_avg)
        
        # 评估阶段
        if epoch % 5 == 0:
            # 评估干净图准确率（无分割）
            acc_test_clean_no = test_clean_no(args, global_model, device, test_graphs, tag2index)
            
            # 评估干净图准确率（有分割）
            test_graphs_copy = copy.deepcopy(test_graphs)
            with torch.no_grad():
                test_graphs_division = [args.division_func(graph, args) 
                                  for graph in tqdm(test_graphs_copy)]
                acc_test_clean = test_clean(args, global_model, device, test_graphs_division, tag2index)
            
            # 评估后门图准确率（无分割）
            acc_test_backdoor_no = 0
            acc_test_backdoor = 0
            
            if test_global_trigger:
                # 全局后门测试
                acc_test_backdoor_no = test_back_no(args, global_model, device, test_global_trigger, tag2index)
                
                # 后门图分割测试
                with torch.no_grad():
                   backdoor_divisions = [args.division_func(graph, args) 
                                    for graph in tqdm(test_global_trigger)]
                   acc_test_backdoor = test_back(args, global_model, device, backdoor_divisions, tag2index)
            
            # 记录结果
            log_file.write(f"{epoch}, {loss_avg:.6f}, "
                          #f"{acc_test_clean_no:.6f}, {acc_test_clean:.6f}, "
                          f"{acc_test_backdoor_no:.6f}, {acc_test_backdoor:.6f},\n")
            log_file.flush()
    
    # 关闭日志文件
    log_file.close()
    
    # 保存最终模型
    os.makedirs("./saved_model", exist_ok=True)
    model_path = f'./saved_model/{args.dataset}_agents{args.num_agents}_corrupt{args.num_corrupt}.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(global_model, f)
    print(f"模型已保存到 {model_path}")

if __name__ == '__main__':
    main()
