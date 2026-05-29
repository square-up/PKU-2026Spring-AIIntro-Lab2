import numpy as np

# 超参数
# TODO: You can change the hyperparameters here
lr = 10  # 学习率
wd = 1e-3  # l2正则化项系数
pos_weight = 5  # 数字0样本的损失权重，用于缓解类别不均衡


def predict(X, weight, bias):
    """
    使用输入的weight和bias，预测样本X是否为数字0。
    @param X: (n, d) 每行是一个输入样本。n: 样本数量, d: 样本的维度
    @param weight: (d,)
    @param bias: (1,)
    @return: (n,) 线性模型的输出，即wx+b
    """
    # TODO: YOUR CODE HERE
    haty = X @ weight + bias
    return haty
    # raise NotImplementedError

def sigmoid(x):
    x = np.clip(x, -50, 50)
    return 1 / (np.exp(-x) + 1)


def step(X, weight, bias, Y):
    """
    单步训练, 进行一次forward、backward和参数更新
    @param X: (n, d) 每行是一个训练样本。 n: 样本数量， d: 样本的维度
    @param weight: (d,)
    @param bias: (1,)
    @param Y: (n,) 样本的label, 1表示为数字0, -1表示不为数字0
    @return:
        haty: (n,) 模型的输出, 为正表示数字为0, 为负表示数字不为0
        loss: (1,) 由交叉熵损失函数计算得到
        weight: (d,) 更新后的weight参数
        bias: (1,) 更新后的bias参数
    """
    # TODO: YOUR CODE HERE


    haty = predict(X, weight, bias)
    # cross_entropy_loss =  -np.mean(np.log(sigmoid(haty * Y)))
    sample_weight = np.where(Y > 0, pos_weight, 1)
    sample_weight = sample_weight / np.mean(sample_weight)
    cross_entropy_loss = np.mean(sample_weight * np.logaddexp(0, -Y * haty)) + 0.5 * wd * np.sum(weight * weight)

    grad_haty = sample_weight * (-Y) * sigmoid(-Y * haty) / X.shape[0]
    grad_weight = X.T @ grad_haty + wd * weight
    grad_bias = np.sum(grad_haty)

    bias = bias - lr * grad_bias
    weight = weight - lr * grad_weight

    return haty, cross_entropy_loss, weight, bias

    # raise NotImplementedError
