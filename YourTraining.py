import numpy as np
import mnist
import pickle
from autograd.BaseGraph import Graph
from autograd.BaseNode import StdScaler, Linear, relu, LogSoftmax, NLLLoss
from autograd.utils import PermIterator
from util import setseed

setseed(0)

save_path = "model/your.npy"

lr = 3e-6
wd1 = 0
wd2 = 1e-5
batchsize = 128
epochs = 100

def buildGraph(Y):
    nodes = [StdScaler(mnist.mean_X, mnist.std_X), Linear(mnist.num_feat, 256)\
            ,relu(), Linear(256, 128), relu(), Linear(128, mnist.num_class), \
            LogSoftmax(), NLLLoss(Y)]
    return Graph(nodes)

if __name__ == "__main__":
    X = np.concatenate([mnist.trn_X, mnist.val_X], axis = 0)
    Y = np.concatenate([mnist.trn_Y, mnist.val_Y], axis = 0)
    
    graph = buildGraph(Y)
    dataloader = PermIterator(X.shape[0], batchsize) # 生成mini_batch的索引
    best_acc = 0

    for epoch in range(1, epochs + 1):
        graph.train()
        hatys = []
        ys = []
        losses = []

        for perm in dataloader:
            tX = X[perm]
            tY = Y[perm]

            graph[-1].y = tY # 把NLLLoss的标签换成当前batch的标签
            graph.flush()
            pred, loss = (graph.forward(tX))[-2 : ] # 取最后两层的输出
            haty = np.argmax(pred, axis = 1)

            graph.backward()
            graph.optimstep(lr, wd1, wd2)

            hatys.append(haty)
            ys.append(tY)
            losses.append(loss) # 将每个batch的数据存起来，最终算一个epoch的数据

        acc = np.average(np.concatenate(hatys) == np.concatenate(ys))
        loss = np.average(losses)

        print(f"epoch {epoch} loss {loss:.3e} acc {acc:.4f}")

        if acc > best_acc:
            best_acc = acc
            with open(save_path, "wb") as f:
                pickle.dump(graph, f)

    print(f"best train acc {best_acc:.4f}")
