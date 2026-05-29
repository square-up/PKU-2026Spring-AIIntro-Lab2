import numpy as np
import mnist
import pickle
import time
from autograd.BaseGraph import Graph
from autograd.BaseNode import StdScaler, Linear, relu, LogSoftmax, NLLLoss, BatchNorm
from autograd.utils import PermIterator
from util import setseed
from scipy.ndimage import rotate, shift
setseed(0)

save_path = "model/your.npy"

lr = 2e-3
wd1 = 0
wd2 = 2e-5
batchsize = 128
epochs = 50

def buildGraph(Y):
    # StdScaler(mnist.mean_X, mnist.std_X), 
    nodes = [Linear(mnist.num_feat, 256)\
          , BatchNorm(256), relu(), Linear(256, 128), BatchNorm(128), relu(), \
            Linear(128, 64), BatchNorm(64), relu(), Linear(64, 32), BatchNorm(32)\
            , relu(), Linear(32, mnist.num_class), \
            LogSoftmax(), NLLLoss(Y)]
    # nodes = [Linear(mnist.num_feat, 256)\
    #      , relu(), Linear(256, 128), relu(), Linear(128, mnist.num_class), \
    #       LogSoftmax(), NLLLoss(Y)]
    return Graph(nodes)


def augment_data(X, Y, copies = 1, angle_range = 30, shift_range = 5):
    aug_X = []
    aug_Y = []

    for x, y in zip(X, Y):
        img = x.reshape(28, 28)
        for _ in range (copies):
            angle = np.random.uniform(-angle_range, angle_range)
            dy = np.random.uniform(-shift_range, shift_range)
            dx = np.random.uniform(-shift_range, shift_range)

            new_img = rotate(img, angle, reshape = False, order = 1, mode = "constant", cval = 0.0)
            new_img = shift(new_img, shift = (dy, dx), order = 1, mode = "constant", cval = 0.0)
            aug_X.append(new_img.reshape(-1))
            aug_Y.append(y)
    return np.array(aug_X), np.array(aug_Y)

if __name__ == "__main__":

    start_time = time.time()
    X = np.concatenate([mnist.trn_X, mnist.val_X], axis = 0)
    Y = np.concatenate([mnist.trn_Y, mnist.val_Y], axis = 0)
    
    #　idx = np.random.choice(X.shape[0], size=35000, replace=False)
    aug1_X, aug1_Y = augment_data(X, Y, copies = 1, angle_range = 30, shift_range = 5)
    

    idx = np.random.choice(X.shape[0], size=35000, replace=False)
    aug2_X, aug2_Y = augment_data(X[idx], Y[idx], copies = 1, angle_range = 15, shift_range = 3)
    X = np.concatenate([X, aug1_X, aug2_X], axis=0)
    Y = np.concatenate([Y, aug1_Y, aug2_Y], axis=0)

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
        elapsed = time.time() - start_time
        print(f"elapsed {elapsed:.1f}s")

        if acc > best_acc:
            best_acc = acc
            with open(save_path, "wb") as f:
                pickle.dump(graph, f)
        
        if elapsed > 550:
            print("training time exceeded 600s, stop")
            break

    print(f"best train acc {best_acc:.4f}")
