from numpy.random import rand
import mnist
from answerTree import *
import numpy as np

# 超参数
# TODO: You can change the hyperparameters here
num_tree = 30     # 树的数量
ratio_data = 0.8   # 采样的数据比例
ratio_feat = 0.5 # 采样的特征比例
hyperparams = {
    "depth":15, 
    "purity_bound":0.95,
    "gainfunc": gain
    } # 每颗树的超参数


def buildtrees(X, Y):
    """
    构建随机森林
    @param X: n*d, 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @param Y: n, 样本的label
    @return: List of DecisionTrees, 随机森林
    """
    # TODO: YOUR CODE HERE
    # 提示：整体流程包括样本扰动、属性扰动和预测输出

    trees = []
    n, d = X.shape

    for _ in range(num_tree):
        data_size = int(n * ratio_data)
        feat_size = int(d * ratio_feat)

        data_idx = np.random.choice(n, data_size, replace = True)
        feat_idx = np.random.choice(d, feat_size, replace = False)

        sub_X = X[data_idx][:, feat_idx]
        sub_Y = Y[data_idx]

        root = buildTree(sub_X, sub_Y, list(range(feat_size)), **hyperparams)

        trees.append((root, feat_idx))

    return trees


def infertrees(trees, X):
    """
    随机森林预测
    @param trees: 随机森林
    @param X: n*d, 每行是一个输入样本。 n: 样本数量， d: 样本的维度
    @return: n, 预测的label
    """

    pred = []
    for root, feat_idx in trees:
        pred.append(inferTree(root, X[feat_idx]))
    
    upred, ucnt = np.unique(pred, return_counts=True)
    return upred[np.argmax(ucnt)]
