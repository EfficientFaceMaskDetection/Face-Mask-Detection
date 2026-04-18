import numpy as np
from Evaluation import evaluation
from Model_DilatedResNet import Model_DilatedResNet
from Model_GAN import Model_GAN
from Model_TransResNet import Model_TransResNet


def HighRanking(Pred):
    Pred = np.asarray(Pred)
    pred = np.zeros((Pred.shape[1], 1))
    for i in range(Pred.shape[1]):
        p = Pred[:, i]
        uniq, count = np.unique(p, return_counts=True)
        index = np.argmax(count)
        pred[i] = uniq[index]
    return pred


def Model_OERLN(Train_Data, Train_Target, Test_Data, Test_Target, EP=None, sol=None):
    if EP is None:
        EP = 50
    if sol is None:
        sol = [5, 100, 5, 100, 5, 100]
    Eval_GAN, Pred_GAN = Model_GAN(Train_Data, Train_Target, Test_Data, Test_Target, EP=EP, sol=sol[:2])
    Eval_D_RES, Pred_D_RES = Model_DilatedResNet(Train_Data, Train_Target, Test_Data, Test_Target, EP=EP, sol=sol[2:4])
    Eval_T_RES, Pred_T_RES = Model_TransResNet(Train_Data, Train_Target, Test_Data, Test_Target, EP=EP, sol=sol[4:])
    Predict = [np.reshape(Pred_GAN, (-1, 1)), np.reshape(Pred_D_RES, (-1, 1)), np.reshape(Pred_T_RES, (-1, 1))]
    Pred = HighRanking(Predict)
    Pred = Pred.astype('int')
    Eval = evaluation(Test_Target, Pred)
    return Eval, Pred

