import numpy as np
import networkx as nx
import hashlib
import torch
from copy import deepcopy, copy
from util import S2VGraph  # 确保导入您的图类
from sklearn.cluster import KMeans

DEFAULT=-0.5

# Define feature functions
def get_node_tags(graph):
    return np.array(graph.node_tags)

def get_degree_centrality(graph):
    return nx.degree_centrality(graph.g).values()

def get_betweenness_centrality(graph):
    return list(nx.betweenness_centrality(graph.g).values())

def get_closeness_centrality(graph):
    return nx.closeness_centrality(graph.g).values()

def get_eigenvector_centrality(graph):
    return nx.eigenvector_centrality(graph.g).values()

def get_node_id(graph):
    return np.arange(len(graph.g))
 
def get_node_features(graph):
    """
    Get node features from the graph.

    Parameters:
    graph (SV2Graph): The input graph

    Returns:
    node_features (list): A list of node features
    """
    # Assuming graph.node_features is a tensor or numpy array
    return graph.node_features.tolist()
 
# Map feature method to corresponding function
features_func_map = {
    "tags": get_node_tags,
    "degree": get_degree_centrality,
    "betweenness": get_betweenness_centrality,
    "closeness": get_closeness_centrality,
    "eigenvector": get_eigenvector_centrality,
    "id": get_node_id,
    "features": get_node_features
}

# Define hash functions
def md5_hash(x):
    return int(hashlib.md5(str(x).encode()).hexdigest(), 16)

def sha256_hash(x):
    return int(hashlib.sha256(str(x).encode()).hexdigest(), 16)

def sha512_hash(x):
    return int(hashlib.sha512(str(x).encode()).hexdigest(), 16)

# Map hash method to corresponding function
hash_func_map = {
    "hash": hash,
    "md5": md5_hash,
    "sha256": sha256_hash,
    "sha512": sha512_hash
}

def get_subgraph_drop_edges(graph, edges_to_remove):
    """
    Get a subgraph by removing edges from a given graph

    Parameters:
    graph (SV2Graph): The input graph
    edges_to_remove (list): List of edges to remove from the input graph

    Returns:
    subgraph (SV2Graph): The subgraph obtained by removing the specified edges
    """
    subgraph = copy(graph) # deepcopy(graph)
    subgraph.g = graph.g.copy()
    # key code: removing the specified edges
    subgraph.g.remove_edges_from(edges_to_remove)
    edge_matrix = list(subgraph.g.edges)
    edge_matrix.extend([[i, j] for j, i in edge_matrix])
  #  subgraph.edge_mat = torch.tensor(edge_matrix, dtype=int).reshape(2,-1)
    subgraph.neighbors = [list(subgraph.g.neighbors(node)) for node in range(len(subgraph.g))]
    subgraph.max_neighbor = max([len(neighbors) for neighbors in subgraph.neighbors])

    return subgraph

def get_edge_hash(graph, hash_func, features):
    """
    Compute hash values for the edges in a given graph

    Parameters:
    graph (networkx.Graph): The input graph
    hash_func (function): The hash function to use
    features (dict): A dictionary mapping node IDs to their feature vectors

    Returns:
    edge_hash (list): A list of hash values for the edges in the graph
    """

    node_categories = [f"{features[start_node]};{features[end_node]}" for start_node, end_node in graph.edges]
    edge_hash = [hash_func(category) for category in node_categories]

    return edge_hash

def get_node_hash(graph, hash_func, features):
    """
    Compute hash values for the NODEs in a given graph

    Parameters:
    graph (networkx.Graph): The input graph
    hash_func (function): The hash function to use
    features (dict): A dictionary mapping node IDs to their feature vectors

    Returns:
    node_hash (list): A list of hash values for the NODEs in the graph
    """
    node_hash = [hash_func(feature) for feature in features]

    return node_hash

def graph_structure_division_(graph, args):
    """
    Divide a graph into subgraphs based on their edge hash values

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    
    # Compute the features and edge hash values for the graph
    features = args.features_func(graph)
    edge_hash = get_edge_hash(graph.g, args.hash_func, features)
    # Divide the graph based on the edge hash values
    group = np.array([h % args.num_group for h in edge_hash])
    # Create subgraphs for each group
    subgraphs = []
    G_edges = np.array(list(graph.g.edges))
    for i in range(args.num_group):
        edges_to_remove = G_edges[group != i]
        subgraph = get_subgraph_drop_edges(graph, edges_to_remove)
        # print(dir(subgraph))
        #subgraph.label =graph.label
        subgraphs.append(subgraph)

    return subgraphs

def graph_structure_division(graph, args):
    # 提取特征
    features = args.features_func(graph)
    features_list = list(features) if not isinstance(features, (list, np.ndarray)) else features
    
    # 获取所有边
    edges = list(graph.g.edges)
    if not edges:  # 处理无边情况
        return [deepcopy(graph)] * args.num_group
    
    # 计算边哈希
    edge_hash = get_edge_hash(graph.g, args.hash_func, features_list)
    
    # 分组
    edge_groups = [[] for _ in range(args.num_group)]
    for i, (edge, hash_val) in enumerate(zip(edges, edge_hash)):
        group_idx = hash_val % args.num_group
        edge_groups[group_idx].append(edge)
    
    # 创建子图
    subgraphs = []
    for group_edges in edge_groups:
        # 创建只包含指定边的子图
        subgraph = copy(graph)
        subgraph.g = nx.Graph()
        subgraph.g.add_nodes_from(graph.g.nodes())
        subgraph.g.add_edges_from(group_edges)
        
        # 更新子图属性
        edge_matrix = list(subgraph.g.edges)
        edge_matrix.extend([(j, i) for i, j in edge_matrix])  # 添加反向边
        
        # 创建并更新 edge_mat 矩阵 
        num_nodes = len(subgraph.g.nodes())
        edge_mat = torch.zeros((num_nodes, num_nodes))
        for i, j in group_edges:
            edge_mat[i, j] = 1
            edge_mat[j, i] = 1  # 无向图，添加对称边
        subgraph.edge_mat = edge_mat
        
        # 其他属性更新
        subgraph.neighbors = [list(subgraph.g.neighbors(node)) for node in range(len(subgraph.g))]
        if subgraph.neighbors:
            subgraph.max_neighbor = max([len(n) for n in subgraph.neighbors])
        else:
            subgraph.max_neighbor = 0
            
        subgraphs.append(subgraph)
    
    return subgraphs

def graph_feature_division_(graph, args):
    """
    Divide a graph into subgraphs based on their NODE hash values

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    # Compute the features and NODE hash values for the graph
    #features = args.features_func(graph)
    features = get_node_features(graph)
    node_hash = get_node_hash(graph.g, args.hash_func, features)
    # Divide the graph based on the NODE hash values
    group = np.array([h % args.num_group for h in node_hash])
    # Create subgraphs for each group
    subgraphs = []
    for i in range(args.num_group):
        subgraph = copy(graph)
        subgraph.node_features = graph.node_features.detach().clone()
        print(f"  处理后节点特征示例: {subgraph.node_features}")

        subgraph.node_features[group!=i] = DEFAULT
        subgraphs.append(subgraph)
    return subgraphs


def graph_feature_division(graph, args):
    """
    Divide a graph into subgraphs based on their NODE hash values
    直接创建新图实例而非使用拷贝函数

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    # 计算节点特征和哈希值
    features = get_node_features(graph)
    node_hash = get_node_hash(graph.g, args.hash_func, features)
    
    # 基于哈希值分组
    group = np.array([h % args.num_group for h in node_hash])
    
    # 创建子图
    subgraphs = []
    for i in range(args.num_group):
        # 创建新图实例，而不是拷贝
        
        
        # 创建新的NetworkX图对象
        new_g = nx.Graph()
        new_g.add_nodes_from(graph.g.nodes())
        new_g.add_edges_from(graph.g.edges())
        
        # 创建新的特征张量
        new_features = graph.node_features.detach().clone()
        # 将不属于当前组的节点特征设置为DEFAULT
        new_features[group != i] = DEFAULT
        
        # 创建新的S2VGraph实例
        subgraph = S2VGraph(g=new_g, 
                           node_tags=graph.node_tags.copy() if hasattr(graph, 'node_tags') else None,
                           label=graph.label if hasattr(graph, 'label') else None)
        subgraph.node_features = new_features
        # 创建并设置边矩阵
        num_nodes = len(new_g.nodes())
        edge_mat = torch.zeros((num_nodes, num_nodes))
        for u, v in new_g.edges():
            edge_mat[u, v] = 1
            edge_mat[v, u] = 1  # 无向图
        subgraph.edge_mat = edge_mat
        
        # 设置其他必要属性
        subgraph.neighbors = [list(new_g.neighbors(node)) for node in range(len(new_g))]
        if subgraph.neighbors:
            subgraph.max_neighbor = max([len(n) for n in subgraph.neighbors])
        else:
            subgraph.max_neighbor = 0
            
        #print(f"  处理后节点特征示例: {subgraph.node_features}")
        
        subgraphs.append(subgraph)
        
    return subgraphs


# def get_subgraph(graph, idx):
#     subgraph = copy(graph)  # deepcopy(graph)
#     subgraph.g = graph.g.subgraph(idx)
#     # key code: removing the specified edges
#     edge_matrix = list(subgraph.g.edges)
#     edge_matrix.extend([[i, j] for j, i in edge_matrix])
#     subgraph.node_features = graph.node_features[idx]
#     subgraph.node_tags = [graph.node_tags[i] for i in idx]
#     #subgraph.edge_mat = torch.tensor(edge_matrix, dtype=int).reshape(2,-1)
#     subgraph.neighbors = [list(subgraph.g.neighbors(node)) for node in subgraph.g.nodes]
#     if subgraph.neighbors:
#         subgraph.max_neighbor = max([len(neighbors) for neighbors in subgraph.neighbors])
#     else:
#         subgraph.max_neighbor = 0
#     if subgraph.max_neighbor is None:
#         subgraph.max_neighbor = 0
#     return subgraph



# def graph_node_division(graph, args):  #原代码
#     """
#     Divide a graph into subgraphs based on their NODE hash values
#
#     Parameters:
#     graph (SV2Graph): The input graph
#     args (argparse.Namespace): A namespace containing the required arguments
#
#     Returns:
#     subgraphs (list): A list of subgraphs obtained by dividing the input graph
#     """
#     # Compute the features and NODE hash values for the graph
#     features = args.features_func(graph)
#     node_hash = get_node_hash(graph.g, args.hash_func, features)
#     # Divide the graph based on the NODE hash values
#     group = np.array([h % args.num_group for h in node_hash])
#     # Create subgraphs for each group
#     subgraphs = []
#     for i in range(args.num_group):
#         subgraph = get_subgraph(graph, np.nonzero(group==i)[0].tolist())
#         subgraphs.append(subgraph)
#     return subgraphs




# from sklearn.cluster import KMeans
# import numpy as np

# def adaptive_node_division(graph, args):
#     """
#     自适应节点划分：使用节点特征 + KMeans + Gap Statistic 自动选择子图数量

#     Parameters:
#     - graph (SV2Graph): The input graph
#     - args (argparse.Namespace): 包含 features_func 参数

#     Returns:
#     - subgraphs (list): 一个根据节点特征聚类生成的子图列表
#     """

#     # Step 1: 获取节点特征
#     features = args.features_func(graph)
#     features = np.array(features)
#     if features.ndim == 1:
#         features = features.reshape(-1, 1)

#     n_nodes = features.shape[0]
#     max_k = min(8, n_nodes)  # 避免节点数太少
#     refs = 5  # Gap参考分布数量
#     gap_values = []

#     def compute_inertia(X, k):
#         return KMeans(n_clusters=k, random_state=0, n_init=10).fit(X).inertia_

#     for k in range(1, max_k + 1):
#         km = KMeans(n_clusters=k, random_state=0, n_init=10).fit(features)
#         wk = km.inertia_

#         ref_disps = np.zeros(refs)
#         for i in range(refs):
#             random_data = np.random.uniform(low=np.min(features, axis=0),
#                                             high=np.max(features, axis=0),
#                                             size=features.shape)
#             ref_disps[i] = compute_inertia(random_data, k)

#         gap = np.log(np.mean(ref_disps)) - np.log(wk)
#         gap_values.append(gap)

#     best_k = np.argmax(gap_values) + 1  # +1 因为 range(1, ...) 从1开始
#     print(f"Gap统计量结果: {gap_values}, 选择的最佳k={best_k}")

#     # Step 2: 使用最佳k进行KMeans聚类
#     final_kmeans = KMeans(n_clusters=best_k, random_state=0, n_init=10).fit(features)
#     labels = final_kmeans.labels_

#     # Step 3: 根据标签构建子图
#     subgraphs = []
#     for i in range(best_k):
#         selected_nodes = np.where(labels == i)[0].tolist()
#         if not selected_nodes:
#             continue

#         subgraph = get_subgraph(graph, selected_nodes)

#         # 构建 edge_mat（邻接矩阵）
#         num_nodes = len(selected_nodes)
#         subgraph.edge_mat = torch.zeros((num_nodes, num_nodes))

#         node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
#         for u, v in subgraph.g.edges():
#             if u in node_index_map and v in node_index_map:
#                 i, j = node_index_map[u], node_index_map[v]
#                 subgraph.edge_mat[i, j] = 1
#                 subgraph.edge_mat[j, i] = 1  # 无向图

#         subgraphs.append(subgraph)

#     return subgraphs


    
import numpy as np
import networkx as nx
import hashlib
import torch
import torch.nn as nn  # 用于神经网络组件
import torch.nn.functional as F  # 用于激活函数
from copy import deepcopy, copy
from util import S2VGraph  # 确保导入您的图类
from sklearn.cluster import KMeans
from collections import Counter  # 用于统计计数
from important import NodeImportanceGenerator,GradWhere,get_subgraph



# def get_subgraph(graph, idx):
#     subgraph = copy(graph)  # deepcopy(graph)
#     subgraph.g = graph.g.subgraph(idx)
#     # key code: removing the specified edges
#     edge_matrix = list(subgraph.g.edges)
#     edge_matrix.extend([[i, j] for j, i in edge_matrix])
#     subgraph.node_features = graph.node_features[idx]
#     subgraph.node_tags = [graph.node_tags[i] for i in idx]
#     #subgraph.edge_mat = torch.tensor(edge_matrix, dtype=int).reshape(2,-1)
#     subgraph.neighbors = [list(subgraph.g.neighbors(node)) for node in subgraph.g.nodes]
#     if subgraph.neighbors:
#         subgraph.max_neighbor = max([len(neighbors) for neighbors in subgraph.neighbors])
#     else:
#         subgraph.max_neighbor = 0
#     if subgraph.max_neighbor is None:
#         subgraph.max_neighbor = 0
#     return subgraph


# class GradWhere(torch.autograd.Function): # 二值化处理，用于在图神经网络的训练过程中应用特定的梯度操作。（
#     """
#     We can implement our own custom autograd Functions by subclassing
#     torch.autograd.Function and implementing the forward and backward passes
#     which operate on Tensors.
#     """

#     @staticmethod
#     def forward(ctx, input, thrd, device):
#         """
#         In the forward pass we receive a Tensor containing the input and return
#         a Tensor containing the output. ctx is a context object that can be used
#         to stash information for backward computation. You can cache arbitrary
#         objects for use in the backward pass using the ctx.save_for_backward method.
#         """
#         ctx.save_for_backward(input)
#         rst = torch.where(input>=thrd, torch.tensor(1.0, device=device, requires_grad=True),   #  实现了基于阈值的条件操作，它基于条件判断输入值是否大于某个阈值 thrd，如果是，则输出 1，否则输出 0。
#                                       torch.tensor(0.0, device=device, requires_grad=True))
#         return rst

#     @staticmethod
#     def backward(ctx, grad_output): #  GradWhere 中的反向传播仅仅是传递从上一层接收到的梯度（grad_output），并根据前向传播的条件决定梯度的值。
#         """
#         In the backward pass we receive a Tensor containing the gradient of the loss
#         with respect to the output, and we need to compute the gradient of the loss
#         with respect to the input.
#         """
#         input, = ctx.saved_tensors
#         grad_input = grad_output.clone()
        
#         """
#         Return results number should corresponding with .forward inputs (besides ctx),
#         for each input, return a corresponding backward grad
#         """
#         return grad_input, None, None
    
# class NodeImportanceGenerator(nn.Module):
#     """基于Generator修改的节点重要性分析网络"""
#     def __init__(self, node_dim, feat_dim, layernum, dropout=0.05):
#         super(NodeImportanceGenerator, self).__init__()
        
#         # 拓扑结构特征处理层,与原Generator的view模块对应
#         view = []
#         if dropout > 0:
#             view.append(nn.Dropout(p=dropout))
#         for l in range(layernum-1):
#             view.append(nn.Linear(node_dim, node_dim)) 
#             view.append(nn.ReLU(inplace=True))
#             if dropout > 0:
#                 view.append(nn.Dropout(p=dropout))
#         view.append(nn.Linear(node_dim, node_dim))
        
#         # 节点特征处理层,与原Generator的view_feat模块对应 
#         view_feat = []
#         if dropout > 0:
#             view_feat.append(nn.Dropout(p=dropout))
#         for l in range(layernum-1):
#             view_feat.append(nn.Linear(feat_dim, feat_dim))
#             view_feat.append(nn.ReLU(inplace=True))
#             if dropout > 0:
#                 view_feat.append(nn.Dropout(p=dropout))
#         view_feat.append(nn.Linear(feat_dim, feat_dim))

#         # 网络组件初始化
#         self.view = nn.Sequential(*view)  # 处理拓扑结构
#         self.view_feat = nn.Sequential(*view_feat)  # 处理节点特征
#         self.avg_pool = nn.AdaptiveAvgPool1d(1)  # 用于降维
#         self.avg_pool_feat = nn.AdaptiveAvgPool1d(1)  # 用于特征降维
        
#         # 融合层,将结构特征和节点特征组合
#         self.fusion = nn.Linear(2, 1)  # 2个输入(结构分数和特征分数)融合为1个重要性分数

#     def forward(self, Ainput, Xinput):
#         """计算节点重要性分数
#         Args:
#             Ainput: 邻接矩阵 [num_nodes, num_nodes]
#             Xinput: 节点特征矩阵 [num_nodes, feat_dim]
#         Returns:
#             importance_scores: 节点重要性分数 [num_nodes]

#         """
#         GW = GradWhere.apply
       
#         # 1. 处理拓扑结构信息
#         topo_feat = self.view(Ainput)  # 通过view层处理邻接矩阵
#         topo_feat = torch.sigmoid(topo_feat)  # sigmoid激活
#         topo_score = self.avg_pool(topo_feat)  # 池化得到每个节点的结构重要性分数

#         # 2. 处理节点特征信息 
#         node_feat = self.view_feat(Xinput)  # 通过view_feat层处理节点特征
#         node_feat = torch.sigmoid(node_feat)  # sigmoid激活
#         feat_score = self.avg_pool_feat(node_feat)  # 池化得到特征重要性分数

#         # 3. 融合两种重要性分数
#         importance = torch.cat([topo_score, feat_score], dim=-1)  # 拼接两种分数
#         # importance_scores = self.fusion(importance).squeeze(-1)  # 融合得到最终重要性分数
#         importance_scores = torch.mul(topo_score, feat_score)  # 直接相乘得到最终重要性分数
#         importance_GW = GW(importance_scores, torch.mean(importance_scores),torch.device('cpu'))
        
#         return importance_scores,importance_GW


# def optimize_score( loss1, model, optimize):
#     model.zero_grad()
#     optimize.zero_grad()
#     # loss =  alpha * loss1 + loss2 
#     loss =  loss1 
#     loss.backward()
#     optimize.step()
#     return




def importance_based_division(graph, args, model, nodemax, important_rate):
    """使用节点重要性进行图划分，同时支持训练模式"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()  # 确保模型处于评估模式
    # 2. 直接在函数内创建填充矩阵
    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]
    
    # 创建并填充邻接矩阵
    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
    # 为特征矩阵创建中间融合版本
    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
    # 填充特征矩阵
    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, importance_GW = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    
    # 3. 根据重要性排序节点
    values, indices = torch.sort(importance_scores, dim=0, descending=True)
    indices = indices.squeeze().tolist() 
    
    # 4. 初始化子图节点列表
    subgraph_nodes = [[] for _ in range(args.num_group)]
    
    # 5. 分配重要节点(取前20%)
    num_important = int(len(indices) * important_rate)  # 取前30%的节点
    # 创建重要节点集合，用于快速查找
    important_nodes_set = set(indices[:num_important])
    
    for i in range(num_important):
        target_group = i % args.num_group  # 轮流分配到不同子图
        subgraph_nodes[target_group].append(indices[i])
        
    # 6. 分配剩余节点
    remaining_nodes = indices[num_important:]
    
    # 特征函数输出 (N, F)，应与整个图一致
    features = args.features_func(graph)

    # 获取每个节点的 hash 值（如：按标签、度、特征聚类等）
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # 计算 group 分配（每个节点对应哪一组）
    group_assignments = np.array([h % args.num_group for h in node_hash])

    # 将剩余节点根据 group_assignments 添加到子图中
    for node_id in remaining_nodes:
        target_group = group_assignments[node_id]
        subgraph_nodes[int(target_group)].append(node_id)

    # 7. 确定是否需要扩展
    percent = 0.05  # 扩展比例
    bottom_percent = int(len(indices) * percent)
    # print("!!! 扩展的非重要节点数:", bottom_percent)
    # 根据percent值决定是否进行扩展
    if bottom_percent > 0:
        # 获取最不重要的节点
        
        lowest_importance_nodes = set(indices[-bottom_percent:])
        
        # 8. 为每个子图记录节点归属
        node_to_subgraph = {}  # 节点ID -> 子图索引的映射
        for i in range(args.num_group):
            for node in subgraph_nodes[i]:
                node_to_subgraph[node] = i

        # 9. 进行节点扩展
        expanded_subgraph_nodes = []
        for i in range(args.num_group):
            current_nodes = set(subgraph_nodes[i])
            
            if not current_nodes:  # 如果当前子图为空，跳过
                expanded_subgraph_nodes.append([])
                continue
                
            # 找出当前子图中的最低重要性节点
            bottom_importance_in_subgraph = current_nodes.intersection(lowest_importance_nodes)
            
            # 只对最低重要性节点进行有限的邻居扩展
            expanded_nodes = current_nodes.copy()  # 先包含所有原节点
            added_neighbors_count = 0
            
            for bottom_node in bottom_importance_in_subgraph:
                if bottom_node in graph.g:
                    neighbors = list(graph.g.neighbors(bottom_node))
                    
                    # 筛选邻居：既不是重要节点，也不在当前子图中
                    valid_neighbors = [n for n in neighbors if n not in important_nodes_set and n not in current_nodes]
                                    
                    if valid_neighbors:  # 如果有符合条件的邻居
                        # 使用确定性策略：选择最小编号的邻居
                        # 或者选择连接度最高的邻居
                        valid_neighbors.sort()  # 按节点ID排序，选择最小的
                        chosen_neighbor = valid_neighbors[0]
                        expanded_nodes.add(chosen_neighbor)
                        added_neighbors_count += 1  
            
            expanded_subgraph_nodes.append(list(expanded_nodes))
            
            # 打印扩展信息
            original_count = len(current_nodes)
            expanded_count = len(expanded_nodes)
            bottom_nodes_count = len(bottom_importance_in_subgraph)
            
            # print(f"子图 {i}: 原节点数={original_count}, 最低{percent}重要性节点数={bottom_nodes_count}, "
            #       f"新增邻居数={added_neighbors_count}, 扩展后总节点数={expanded_count}")
                  
        # 使用扩展后的节点列表生成子图
        final_nodes = expanded_subgraph_nodes
    else:
        # 如果不需要扩展，直接使用原始分配的节点
        final_nodes = subgraph_nodes
        
        # 如果需要打印信息，也可以添加
        # for i, nodes in enumerate(final_nodes):
        #     print(f"子图 {i}: 节点数={len(nodes)}, 不进行扩展")

     # 10. 生成子图（无论是否扩展，都在完成所有分配后执行）
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = final_nodes[i]

        if not selected_nodes:  # 避免创建空子图
            continue

        # 创建子图
        subgraph = get_subgraph(graph, selected_nodes)

        # 更新 edge_mat，确保子图的邻接矩阵大小匹配
        num_nodes = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes, num_nodes))

        # 索引编号重新排序 - 与noexpand保持一致的命名方式
        node_index_map = {node: i for i, node in enumerate(selected_nodes)}
        for (i, j) in subgraph.g.edges():
            if i in node_index_map and j in node_index_map:
                sub_i, sub_j = node_index_map[i], node_index_map[j]
                subgraph.edge_mat[sub_i, sub_j] = 1
                subgraph.edge_mat[sub_j, sub_i] = 1  # 无向图

        # 存储子图信息
        num_edges = len(subgraph.g.edges())  # 添加与noexpand相同的边数计算
        subgraphs.append(subgraph)

    return subgraphs

def importance_based_division_noexpand(graph, args,model,nodemax,important_rate):
    """使用节点重要性进行图划分，同时支持训练模式"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    
    
    model.eval()  # 确保模型处于评估模式
    # 2. 直接在函数内创建填充矩阵
    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]
    
    # 创建并填充邻接矩阵
    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
    # 为特征矩阵创建中间融合版本
    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
    # 填充特征矩阵
    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, importance_GW = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    

    # 3. 根据重要性排序节点
    values, indices = torch.sort(importance_scores, dim=0,descending=True)
    indices = indices.squeeze().tolist() 
    
    # 4. 初始化子图节点列表
    subgraph_nodes = [[] for _ in range(args.num_group)]
    
    # 5. 分配重要节点(取前20%)
    num_important = int(len(indices) * important_rate)  # 取前30%的节点
    for i in range(num_important):
        target_group = i % args.num_group  # 轮流分配到不同子图
        subgraph_nodes[target_group].append(indices[i])
        
    # 6. 分配剩余节点
    remaining_nodes = indices[num_important:]
    # nodes_per_group = len(remaining_nodes) // args.num_group
    

   
    # 特征函数输出 (N, F)，应与整个图一致
    features = args.features_func(graph)

    # 获取每个节点的 hash 值（如：按标签、度、特征聚类等）
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # 计算 group 分配（每个节点对应哪一组）
    group_assignments = np.array([h % args.num_group for h in node_hash])

    # 将剩余节点根据 group_assignments 添加到子图中
    for node_id in remaining_nodes:
        target_group = group_assignments[node_id]
        subgraph_nodes[int(target_group)].append(node_id)





    # **生成子图**
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = subgraph_nodes[i] # 选出当前分组的节点索引

        if not selected_nodes:  # 避免创建空子图
            continue

        # **创建子图**
        subgraph = get_subgraph(graph, selected_nodes)

        # **更新 edge_mat，确保子图的邻接矩阵大小匹配**
        num_nodes = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes, num_nodes))  # **确保大小匹配**

        # 索引编号重新排序，这个映射会把 graph 里的 3 映射成 0，7 映射成 1，8 映射成 2，10 映射成 3
        node_index_map = {node: i for i, node in enumerate(selected_nodes)}
        for (i, j) in subgraph.g.edges():
            if i in node_index_map and j in node_index_map:
                sub_i, sub_j = node_index_map[i], node_index_map[j]
                subgraph.edge_mat[sub_i, sub_j] = 1
                subgraph.edge_mat[sub_j, sub_i] = 1  # 无向图

        # **存储子图信息**
        num_edges = len(subgraph.g.edges())  # 获取子图的边数
        subgraphs.append(subgraph)

    return subgraphs


def importance_expanded_division(graph, args, model, nodemax, important_rate):
    """使用节点重要性进行图划分，同时添加邻居扩展"""
    model.eval()  # 确保模型处于评估模式
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 直接在函数内创建填充矩阵
    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]
    
    # 创建并填充邻接矩阵
    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
    # 为特征矩阵创建中间融合版本
    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
    # 填充特征矩阵
    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, importance_GW = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    

    # 3. 根据重要性排序节点
    values, indices = torch.sort(importance_scores, dim=0, descending=True)
    indices = indices.squeeze().tolist() 
    
    # 4. 初始化子图节点列表
    subgraph_nodes = [[] for _ in range(args.num_group)]
    
    # 5. 分配重要节点
    num_important = int(len(indices) * important_rate)  
    for i in range(num_important):
        target_group = i % args.num_group  # 轮流分配到不同子图
        subgraph_nodes[target_group].append(indices[i])
        
    # 6. 分配剩余节点
    remaining_nodes = indices[num_important:]
   
    # 特征函数输出 (N, F)，应与整个图一致
    features = args.features_func(graph)

    # 获取每个节点的 hash 值（如：按标签、度、特征聚类等）
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # 计算 group 分配（每个节点对应哪一组）
    group_assignments = np.array([h % args.num_group for h in node_hash])

    # 将剩余节点根据 group_assignments 添加到子图中
    for node_id in remaining_nodes:
        target_group = group_assignments[node_id]
        subgraph_nodes[int(target_group)].append(node_id)

    # **7. 对每个子图进行一跳邻居扩展**！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
    expanded_subgraph_nodes = []
    for i in range(args.num_group):
        current_nodes = set(subgraph_nodes[i])
        
        if not current_nodes:  # 如果当前子图为空，跳过
            expanded_subgraph_nodes.append([])
            continue
            
        # 进行一跳邻居扩展
        expanded_nodes = current_nodes.copy()
        for node in current_nodes:
            if node in graph.g:
                neighbors = set(graph.g.neighbors(node))
                expanded_nodes.update(neighbors)
        
        expanded_subgraph_nodes.append(sorted(list(expanded_nodes)))
        
        # 打印扩展信息
        original_count = len(current_nodes)
        expanded_count = len(expanded_nodes)
        print(f"子图 {i}: 原节点数={original_count}, 扩展后节点数={expanded_count}, 增加={expanded_count-original_count}个节点")

    # **8. 生成扩展后的子图**
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = expanded_subgraph_nodes[i]  # 使用扩展后的节点列表

        if not selected_nodes:  # 避免创建空子图
            continue

        # **创建子图**
        subgraph = get_subgraph(graph, selected_nodes)

        # **更新 edge_mat，确保子图的邻接矩阵大小匹配**
        num_nodes_in_subgraph = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes_in_subgraph, num_nodes_in_subgraph))

        # 索引编号重新排序，这个映射会把 graph 里的原始节点ID映射到子图中的新ID
        node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
        for (u, v) in subgraph.g.edges():
            if u in node_index_map and v in node_index_map:
                sub_u, sub_v = node_index_map[u], node_index_map[v]
                subgraph.edge_mat[sub_u, sub_v] = 1
                subgraph.edge_mat[sub_v, sub_u] = 1  # 无向图

        # **存储子图信息**
        num_edges = len(subgraph.g.edges())  # 获取子图的边数
        subgraphs.append(subgraph)

    return subgraphs

def importance__expanded_division(graph, args, model, nodemax, important_rate):
    """使用节点重要性进行图划分，只对重要节点进行邻居扩展"""
    model.eval()  # 确保模型处于评估模式
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 直接在函数内创建填充矩阵
    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]
    
    # 创建并填充邻接矩阵
    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
    # 为特征矩阵创建中间融合版本
    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
    # 填充特征矩阵
    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, importance_GW = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    

    # 3. 根据重要性排序节点
    values, indices = torch.sort(importance_scores, dim=0, descending=True)
    indices = indices.squeeze().tolist() 
    
    # 4. 初始化子图节点列表
    subgraph_nodes = [[] for _ in range(args.num_group)]
    
    # 5. 分配重要节点并记录它们
    num_important = int(len(indices) * important_rate)  
    important_nodes = set(indices[:num_important])  # 记录重要节点集合
    
    for i in range(num_important):
        target_group = i % args.num_group  # 轮流分配到不同子图
        subgraph_nodes[target_group].append(indices[i])
        
    # 6. 分配剩余节点
    remaining_nodes = indices[num_important:]
   
    # 特征函数输出 (N, F)，应与整个图一致
    features = args.features_func(graph)

    # 获取每个节点的 hash 值（如：按标签、度、特征聚类等）
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # 计算 group 分配（每个节点对应哪一组）
    group_assignments = np.array([h % args.num_group for h in node_hash])

    # 将剩余节点根据 group_assignments 添加到子图中
    for node_id in remaining_nodes:
        target_group = group_assignments[node_id]
        subgraph_nodes[int(target_group)].append(node_id)

    # **7. 只对重要节点进行一跳邻居扩展**！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！！
    expanded_subgraph_nodes = []
    for i in range(args.num_group):
        current_nodes = set(subgraph_nodes[i])
        
        if not current_nodes:  # 如果当前子图为空，跳过
            expanded_subgraph_nodes.append([])
            continue
            
        # 找出当前子图中的重要节点
        important_in_subgraph = current_nodes.intersection(important_nodes)
        
        # 只对重要节点进行邻居扩展
        expanded_nodes = current_nodes.copy()  # 先包含所有原节点
        expanded_neighbors = set()
        
        for important_node in important_in_subgraph:
            if important_node in graph.g:
                neighbors = set(graph.g.neighbors(important_node))
                expanded_neighbors.update(neighbors)
        
        # 将重要节点的邻居加入到扩展节点集合中
        expanded_nodes.update(expanded_neighbors)
        
        expanded_subgraph_nodes.append(sorted(list(expanded_nodes)))
        
        # 打印扩展信息
        original_count = len(current_nodes)
        expanded_count = len(expanded_nodes)
        important_count = len(important_in_subgraph)
        neighbor_count = len(expanded_neighbors)
        print(f"子图 {i}: 原节点数={original_count}, 重要节点数={important_count}, "
              f"新增邻居数={neighbor_count}, 扩展后总节点数={expanded_count}")

    # **8. 生成扩展后的子图**
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = expanded_subgraph_nodes[i]  # 使用扩展后的节点列表

        if not selected_nodes:  # 避免创建空子图
            continue

        # **创建子图**
        subgraph = get_subgraph(graph, selected_nodes)

        # **更新 edge_mat，确保子图的邻接矩阵大小匹配**
        num_nodes_in_subgraph = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes_in_subgraph, num_nodes_in_subgraph))

        # 索引编号重新排序，这个映射会把 graph 里的原始节点ID映射到子图中的新ID
        node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
        for (u, v) in subgraph.g.edges():
            if u in node_index_map and v in node_index_map:
                sub_u, sub_v = node_index_map[u], node_index_map[v]
                subgraph.edge_mat[sub_u, sub_v] = 1
                subgraph.edge_mat[sub_v, sub_u] = 1  # 无向图

        # **存储子图信息**
        num_edges = len(subgraph.g.edges())  # 获取子图的边数
        subgraphs.append(subgraph)

    return subgraphs


# def importance_selective_expanded_division(graph, args, model, nodemax, important_rate):
#     """使用节点重要性进行图划分，只对重要性最低的10%节点进行邻居扩展，且不引入其他子图的重要节点"""
    
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#     # 2. 直接在函数内创建填充矩阵
#     num_nodes = len(graph.g)
#     featdim = graph.node_features.shape[1]
    
#     # 创建并填充邻接矩阵
#     Ainput = torch.zeros((nodemax, nodemax), device=device)
#     Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
#     # 为特征矩阵创建中间融合版本
#     X_orig = graph.node_features.to(device)
#     X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
#     # 填充特征矩阵
#     Xinput = torch.zeros((nodemax, featdim), device=device)
#     Xinput[:num_nodes, :] = X_fused
#     with torch.no_grad():
#         importance_scores, importance_GW = model(Ainput, Xinput)

#     importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    
#     # 3. 根据重要性排序节点
#     values, indices = torch.sort(importance_scores, dim=0, descending=True)
#     indices = indices.squeeze().tolist() 
    
#     # 4. 初始化子图节点列表
#     subgraph_nodes = [[] for _ in range(args.num_group)]
    
#     # 5. 分配重要节点并记录它们
#     num_important = int(len(indices) * important_rate)  
#     important_nodes = set(indices[:num_important])  # 记录全局重要节点集合
    
#     # 确定最不重要的10%节点
#     bottom_10_percent = int(len(indices) * 0.05)
#     lowest_importance_nodes = set(indices[-bottom_10_percent:])  # 最后10%节点
    
#     for i in range(num_important):
#         target_group = i % args.num_group  # 轮流分配到不同子图
#         subgraph_nodes[target_group].append(indices[i])
        
#     # 6. 分配剩余节点
#     remaining_nodes = indices[num_important:]
   
#     # 特征函数输出 (N, F)，应与整个图一致
#     features = args.features_func(graph)

#     # 获取每个节点的 hash 值
#     node_hash = get_node_hash(graph.g, args.hash_func, features)

#     # 计算 group 分配（每个节点对应哪一组）
#     group_assignments = np.array([h % args.num_group for h in node_hash])

#     # 将剩余节点根据 group_assignments 添加到子图中
#     for node_id in remaining_nodes:
#         target_group = group_assignments[node_id]
#         subgraph_nodes[int(target_group)].append(node_id)

#     # 7. 为每个子图记录其节点归属
#     node_to_subgraph = {}  # 节点ID -> 子图索引的映射
#     for i in range(args.num_group):
#         for node in subgraph_nodes[i]:
#             node_to_subgraph[node] = i

#     # 8. 只对最低10%重要性节点进行受限的邻居扩展
#     expanded_subgraph_nodes = []
#     for i in range(args.num_group):
#         current_nodes = set(subgraph_nodes[i])
        
#         if not current_nodes:  # 如果当前子图为空，跳过
#             expanded_subgraph_nodes.append([])
#             continue
            
#         # 找出当前子图中的最低10%重要性节点
#         bottom_importance_in_subgraph = current_nodes.intersection(lowest_importance_nodes)
        
#         # 只对最低10%重要性节点进行邻居扩展
#         expanded_nodes = current_nodes.copy()  # 先包含所有原节点
#         expanded_neighbors = set()
#         filtered_important_neighbors = set()  # 记录被过滤的重要邻居
        
#         for bottom_node in bottom_importance_in_subgraph:
#             if bottom_node in graph.g:
#                 neighbors = set(graph.g.neighbors(bottom_node))
                
#                 # 过滤邻居：排除属于其他子图的重要节点
#                 for neighbor in neighbors:
#                     # 如果邻居是重要节点且属于其他子图，则不添加
#                     if neighbor in important_nodes and node_to_subgraph.get(neighbor, -1) != i:
#                         filtered_important_neighbors.add(neighbor)  # 记录被过滤的重要邻居
#                     else:
#                         expanded_neighbors.add(neighbor)
        
#         # 将有效的邻居加入到扩展节点集合中
#         expanded_nodes.update(expanded_neighbors)
        
#         expanded_subgraph_nodes.append(sorted(list(expanded_nodes)))
        
#         # 打印扩展信息
#         original_count = len(current_nodes)
#         expanded_count = len(expanded_nodes)
#         bottom_nodes_count = len(bottom_importance_in_subgraph)
#         neighbor_count = len(expanded_neighbors)
#         filtered_count = len(filtered_important_neighbors)
        
#         print(f"子图 {i}: 原节点数={original_count}, 最低10%重要性节点数={bottom_nodes_count}, "
#               f"新增邻居数={neighbor_count}, 过滤重要邻居数={filtered_count}, 扩展后总节点数={expanded_count}")

#     # 9. 生成扩展后的子图
#     subgraphs = []
#     for i in range(args.num_group):
#         selected_nodes = expanded_subgraph_nodes[i]  # 使用扩展后的节点列表

#         if not selected_nodes:  # 避免创建空子图
#             continue

#         # 创建子图
#         subgraph = get_subgraph(graph, selected_nodes)

#         # 更新 edge_mat，确保子图的邻接矩阵大小匹配
#         num_nodes_in_subgraph = len(selected_nodes)
#         subgraph.edge_mat = torch.zeros((num_nodes_in_subgraph, num_nodes_in_subgraph))

#         # 索引编号重新排序
#         node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
#         for (u, v) in subgraph.g.edges():
#             if u in node_index_map and v in node_index_map:
#                 sub_u, sub_v = node_index_map[u], node_index_map[v]
#                 subgraph.edge_mat[sub_u, sub_v] = 1
#                 subgraph.edge_mat[sub_v, sub_u] = 1  # 无向图

#         # 存储子图信息
#         subgraphs.append(subgraph)

#     return subgraphs

def importance_selective_expanded_division(graph, args, model, nodemax, important_rate):
    """使用节点重要性进行图划分，只对重要性最低的5%节点进行邻居扩展，且不引入其他子图的重要节点"""
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2. 直接在函数内创建填充矩阵
    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]
    
    # 创建并填充邻接矩阵
    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)
    
    # 为特征矩阵创建中间融合版本
    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)
    
    # 填充特征矩阵
    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, importance_GW = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]  # 只保留原始图节点的分数
    
    # 3. 根据重要性排序节点
    values, indices = torch.sort(importance_scores, dim=0, descending=True)
    indices = indices.squeeze().tolist() 
    
    # 4. 初始化子图节点列表
    subgraph_nodes = [[] for _ in range(args.num_group)]
    
    # 5. 分配重要节点并记录它们
    num_important = int(len(indices) * important_rate)  
    important_nodes = set(indices[:num_important])  # 记录全局重要节点集合
    
    # 确定最不重要的5%节点
    bottom_5_percent = int(len(indices) * 0.05)
    lowest_importance_nodes = set(indices[-bottom_5_percent:])  # 最后5%节点
    
    for i in range(num_important):
        target_group = i % args.num_group  # 轮流分配到不同子图
        subgraph_nodes[target_group].append(indices[i])
        
    # 6. 分配剩余节点
    remaining_nodes = indices[num_important:]
   
    # 特征函数输出 (N, F)，应与整个图一致
    features = args.features_func(graph)

    # 获取每个节点的 hash 值
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # 计算 group 分配（每个节点对应哪一组）
    group_assignments = np.array([h % args.num_group for h in node_hash])

    # 将剩余节点根据 group_assignments 添加到子图中
    for node_id in remaining_nodes:
        target_group = group_assignments[node_id]
        subgraph_nodes[int(target_group)].append(node_id)

    # 7. 为每个子图记录其节点归属
    node_to_subgraph = {}  # 节点ID -> 子图索引的映射
    for i in range(args.num_group):
        for node in subgraph_nodes[i]:
            node_to_subgraph[node] = i

    # 8. 只对最低5%重要性节点进行受限的邻居扩展
    expanded_subgraph_nodes = []
    for i in range(args.num_group):
        current_nodes = set(subgraph_nodes[i])
        
        if not current_nodes:  # 如果当前子图为空，跳过
            expanded_subgraph_nodes.append([])
            continue
            
        # 找出当前子图中的最低5%重要性节点
        bottom_importance_in_subgraph = current_nodes.intersection(lowest_importance_nodes)
        
        # 只对最低5%重要性节点进行邻居扩展
        expanded_nodes = current_nodes.copy()  # 先包含所有原节点
        expanded_neighbors = set()
        filtered_important_neighbors = set()  # 记录被过滤的重要邻居
        
        for bottom_node in bottom_importance_in_subgraph:
            if bottom_node in graph.g:
                neighbors = set(graph.g.neighbors(bottom_node))
                
                # 过滤邻居：排除属于其他子图的重要节点
                valid_neighbors = []
                for neighbor in neighbors:
                    # 如果邻居是重要节点且属于其他子图，则不添加
                    if neighbor in important_nodes and node_to_subgraph.get(neighbor, -1) != i:
                        filtered_important_neighbors.add(neighbor)  # 记录被过滤的重要邻居
                    else:
                        valid_neighbors.append(neighbor)
                
                # 限制每个节点最多只扩展2个邻居
                if len(valid_neighbors) > 1:
                    valid_neighbors = valid_neighbors[:1]  # 只取前2个有效邻居
                
                expanded_neighbors.update(valid_neighbors)
        
        # 将有效的邻居加入到扩展节点集合中
        expanded_nodes.update(expanded_neighbors)
        
        expanded_subgraph_nodes.append(sorted(list(expanded_nodes)))
        
        # 打印扩展信息
        original_count = len(current_nodes)
        expanded_count = len(expanded_nodes)
        bottom_nodes_count = len(bottom_importance_in_subgraph)
        neighbor_count = len(expanded_neighbors)
        filtered_count = len(filtered_important_neighbors)
        
        # print(f"子图 {i}: 原节点数={original_count}, 最低5%重要性节点数={bottom_nodes_count}, "
        #       f"新增邻居数={neighbor_count}, 过滤重要邻居数={filtered_count}, 扩展后总节点数={expanded_count}")

    # 9. 生成扩展后的子图
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = expanded_subgraph_nodes[i]  # 使用扩展后的节点列表

        if not selected_nodes:  # 避免创建空子图
            continue

        # 创建子图
        subgraph = get_subgraph(graph, selected_nodes)

        # 更新 edge_mat，确保子图的邻接矩阵大小匹配
        num_nodes_in_subgraph = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes_in_subgraph, num_nodes_in_subgraph))

        # 索引编号重新排序
        node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
        for (u, v) in subgraph.g.edges():
            if u in node_index_map and v in node_index_map:
                sub_u, sub_v = node_index_map[u], node_index_map[v]
                subgraph.edge_mat[sub_u, sub_v] = 1
                subgraph.edge_mat[sub_v, sub_u] = 1  # 无向图

        # 存储子图信息
        subgraphs.append(subgraph)

    return subgraphs





def graph_node_division(graph, args):
    """
    Divide a graph into subgraphs based on their NODE hash values.

    Parameters:
    - graph (SV2Graph): The input graph
    - args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    - subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """

    assert hasattr(args, "num_group"), "args 必须包含 num_group 参数"

    # **打印原始图的所有节点数和边数**
    original_nodes = list(graph.g.nodes())  # 获取所有节点
    original_edges = list(graph.g.edges())  # 获取所有边
    # print(f"原始图: 节点数={len(original_nodes)}, 边数={len(original_edges)}")
    # print(f"原始图的边列表: {original_edges}")

    # **计算节点特征**
    features = args.features_func(graph)

    # **计算哈希值**
    node_hash = get_node_hash(graph.g, args.hash_func, features)

    # **基于哈希值 % num_group 进行分组**
    group = np.array([h % args.num_group for h in node_hash])

    # **生成子图**
    subgraphs = []
    for i in range(args.num_group):
        selected_nodes = np.nonzero(group == i)[0].tolist()  # 选出当前分组的节点索引

        if not selected_nodes:  # 避免创建空子图
            continue

        # **创建子图**
        subgraph = get_subgraph(graph, selected_nodes)

        # **更新 edge_mat，确保子图的邻接矩阵大小匹配**
        num_nodes = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes, num_nodes))  # **确保大小匹配**

        # 索引编号重新排序，这个映射会把 graph 里的 3 映射成 0，7 映射成 1，8 映射成 2，10 映射成 3
        node_index_map = {node: i for i, node in enumerate(selected_nodes)}
        for (i, j) in subgraph.g.edges():
            if i in node_index_map and j in node_index_map:
                sub_i, sub_j = node_index_map[i], node_index_map[j]
                subgraph.edge_mat[sub_i, sub_j] = 1
                subgraph.edge_mat[sub_j, sub_i] = 1  # 无向图

        # **存储子图信息**
        num_edges = len(subgraph.g.edges())  # 获取子图的边数
        subgraphs.append(subgraph)

        # **打印子图信息（包含节点列表）**
        # print(f"子图 {i}: 节点数={num_nodes}, 边数={num_edges}, 节点列表={selected_nodes}")


    return subgraphs


def graph_feature_structure_division(graph, args):
    """
    Divide a graph into subgraphs based on their edge & node hash values

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    # Preserve the original features, since edge_division may affect them (e.g., degree).
    #features = args.features_func(graph)
    #features = get_node_features(graph)
    #node_hash = get_node_hash(graph.g, args.hash_func, features)
    #group = np.array([h % args.num_group for h in node_hash])
    # Divide the graph based on its structure.
    
    structure_subgraphs = graph_structure_division(graph, args)
    # Divide each subgraph based on features.
    #subgraphs = []
    #for graph in graphs:
     #   for i in range(args.num_group):
      #      subgraph = copy(graph)
       #     subgraph.node_features[group != i] = DEFAULT
        #    subgraphs.append(subgraph)
    all_subgraphs = []
    for sg in structure_subgraphs:
        # 对每个结构子图进行特征划分
        feature_subgraphs = graph_feature_division(sg, args)
        # 将结果添加到总列表中
        all_subgraphs.extend(feature_subgraphs)
    
    return all_subgraphs

def graph_edge_blank(graph, args):
    """
    Divide a graph into subgraphs without edge

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    graph = get_subgraph_drop_edges(graph, np.array(list(graph.g.edges)))
    return [graph] * args.num_group

def graph_node_blank(graph, args):
    """
    Divide a graph into subgraphs without edge

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    subgraph = deepcopy(graph)
    subgraph.node_features[:] = DEFAULT
    return [subgraph] * args.num_group

def graph_blank(graph, args):
    """
    Divide a graph into subgraphs without edge

    Parameters:
    graph (SV2Graph): The input graph
    args (argparse.Namespace): A namespace containing the required arguments

    Returns:
    subgraphs (list): A list of subgraphs obtained by dividing the input graph
    """
    graph = deepcopy(graph)
    graph.node_features[:] = -1
    graph = get_subgraph_drop_edges(graph, np.array(list(graph.g.edges)))
    return [graph] * args.num_group


def importance_nonimportant_expanded_division(graph, args, model, nodemax, important_rate):
    """对非重要节点进行一跳邻居扩展并生成子图"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()

    num_nodes = len(graph.g)
    featdim = graph.node_features.shape[1]

    Ainput = torch.zeros((nodemax, nodemax), device=device)
    Ainput[:num_nodes, :num_nodes] = graph.edge_mat.to(device)

    X_orig = graph.node_features.to(device)
    X_fused = torch.mm(graph.edge_mat.float().to(device), X_orig)

    Xinput = torch.zeros((nodemax, featdim), device=device)
    Xinput[:num_nodes, :] = X_fused
    with torch.no_grad():
        importance_scores, _ = model(Ainput, Xinput)

    importance_scores = importance_scores[:num_nodes]
    values, indices = torch.sort(importance_scores, dim=0, descending=True)
    indices = indices.squeeze().tolist()

    # 分配重要节点
    subgraph_nodes = [[] for _ in range(args.num_group)]
    num_important = int(len(indices) * important_rate)
    important_nodes = set(indices[:num_important])
    for i in range(num_important):
        target_group = i % args.num_group
        subgraph_nodes[target_group].append(indices[i])

    # 分配其余节点（作为“非重要”节点）
    remaining_nodes = indices[num_important:]
    features = args.features_func(graph)
    node_hash = get_node_hash(graph.g, args.hash_func, features)
    group_assignments = np.array([h % args.num_group for h in node_hash])
    for node_id in remaining_nodes:
        target_group = int(group_assignments[node_id])
        subgraph_nodes[target_group].append(node_id)

    # 记录初始节点归属
    node_to_subgraph = {}
    for gi in range(args.num_group):
        for n in subgraph_nodes[gi]:
            node_to_subgraph[n] = gi

    # 对每个子图：对非重要节点进行一跳邻居扩展
    expanded_subgraph_nodes = []
    for gi in range(args.num_group):
        current = set(subgraph_nodes[gi])
        if not current:
            expanded_subgraph_nodes.append([])
            continue

        expanded = set(current)
        # 找出当前子图内的非重要节点
        nonimportant_in_sub = [n for n in current if n not in important_nodes]
        for n in nonimportant_in_sub:
            if n in graph.g:
                neighs = set(graph.g.neighbors(n))
                # 过滤：不要把全局重要节点加入；也避免直接把属于其它子图的重要节点抢过来
                valid = [v for v in neighs if v not in important_nodes and (node_to_subgraph.get(v, gi) == gi or v not in node_to_subgraph)]
                expanded.update(valid)  # 一跳全部加入（可按需限制数量）
        expanded_subgraph_nodes.append(sorted(list(expanded)))

    # 生成子图并重建 edge_mat（按已有 get_subgraph 风格）
    subgraphs = []
    for gi in range(args.num_group):
        selected_nodes = expanded_subgraph_nodes[gi]
        if not selected_nodes:
            continue
        subgraph = get_subgraph(graph, selected_nodes)
        num_nodes_sub = len(selected_nodes)
        subgraph.edge_mat = torch.zeros((num_nodes_sub, num_nodes_sub))
        node_index_map = {node: idx for idx, node in enumerate(selected_nodes)}
        for (u, v) in subgraph.g.edges():
            if u in node_index_map and v in node_index_map:
                ui, vi = node_index_map[u], node_index_map[v]
                subgraph.edge_mat[ui, vi] = 1
                subgraph.edge_mat[vi, ui] = 1
        subgraphs.append(subgraph)

    return subgraphs



# Map division method to corresponding function
division_func_map = {
    "node": graph_node_division,
    "feature": graph_feature_division,
    "structure": graph_structure_division,
    "all": graph_feature_structure_division,
    "no_edge": graph_edge_blank,
    "no_node": graph_node_blank,
    "nothing": graph_blank,
    # "adaptive_node": adaptive_node_division
    "importance": importance_based_division,
    "importance_noexpanded": importance_based_division_noexpand
    ,"importance_expanded": importance_expanded_division
    ,"importance__expanded": importance__expanded_division
    ,"importance_selective_expanded": importance_selective_expanded_division
    ,"importance_nonimportant_expanded": importance_nonimportant_expanded_division
}