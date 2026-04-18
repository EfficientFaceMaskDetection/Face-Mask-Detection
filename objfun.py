import numpy as np
from Global_Vars import Global_Vars
from Model_AYolov3_HAC import Model_AYolov3_HAC
from Model_OERLN import Model_OERLN

def Obj_Seg(Soln):
    Images = Global_Vars.Images
    Tar = Global_Vars.Target
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            Predict, Eval = Model_AYolov3_HAC(Images, Tar, sol=sol)
            Fitn[i] = 1 / Eval[0, 6]  # 1 / Accuracy
        return Fitn
    else:
        sol = np.round(Soln).astype(np.int16)
        Predict, Eval = Model_AYolov3_HAC(Images, Tar, sol=sol)
        Fitn = 1 / Eval[0, 6]  # 1 / Accuracy
        return Fitn


def objfun_cls(Soln):
    Feat = Global_Vars.Feat
    Tar = Global_Vars.Target
    Fitn = np.zeros(Soln.shape[0])
    dimension = len(Soln.shape)
    if dimension == 2:
        learnper = round(Feat.shape[0] * 0.75)
        for i in range(Soln.shape[0]):
            sol = np.round(Soln[i, :]).astype(np.int16)
            Train_Data = Feat[:learnper, :]
            Train_Target = Tar[:learnper, :]
            Test_Data = Feat[learnper:, :]
            Test_Target = Tar[learnper:, :]
            Eval, pred = Model_OERLN(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol)
            Fitn[i] = (1 / (Eval[4] + Eval[14])) + Eval[6] + Eval[12]  # (1 / (Accuracy + MCC)) + FNR + FOR
        return Fitn
    else:
        learnper = round(Feat.shape[0] * 0.75)
        sol = np.round(Soln).astype(np.int16)
        Train_Data = Feat[:learnper, :]
        Train_Target = Tar[:learnper, :]
        Test_Data = Feat[learnper:, :]
        Test_Target = Tar[learnper:, :]
        Eval, pred = Model_OERLN(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol)
        Fitn = (1 / (Eval[4] + Eval[14])) + Eval[6] + Eval[12]  # (1 / (Accuracy + MCC)) + FNR + FOR
        return Fitn

