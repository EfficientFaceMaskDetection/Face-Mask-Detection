import numpy as np
import os
import cv2 as cv
from numpy import matlib
from EBOA import EBOA
from GMO import GMO
from Global_Vars import Global_Vars
from Model_AYolov3_HAC import Model_AYolov3_HAC
from Model_CNN import Model_CNN
from Model_GAN import Model_GAN
from Model_OERLN import Model_OERLN
from Model_ResNet50 import Model_ResNet50
from POA import POA
from PROPOSED import PROPOSED
from Plot_Results import *
from RDA import RDA
from objfun import objfun_cls, Obj_Seg

no_of_dataset = 2


def Read_Image(Filename):
    image = cv.imread(Filename)
    try:
        image = np.uint8(image)
        image = cv.resize(image, (512, 512))
        tar = Filename.split('/')[-2]
    except:
        pass
    if image is None:
        tar = None
    return image, tar


# Read Dataset 1
an = 0
if an == 1:
    Images = []
    Target = []
    folder = './Dataset/Dataset_1/data/'
    path = os.listdir(folder)
    for i in range(len(path)):
        sub_fold = folder + path[i]
        sub_path = os.listdir(sub_fold)
        img = []
        for j in range(len(sub_path)):
            print(i, j)
            file = sub_fold + '/' + sub_path[j]
            image, tar = Read_Image(file)
            if tar == 'with_mask':
                targ = 1
            elif tar == 'without_mask':
                targ = 0
            Images.append(image)
            Target.append(targ)
    Targets = np.asarray(Target).reshape(-1, 1)
    np.save('Images_1.npy', Images)
    np.save('Targets_1.npy', Targets)

# Read Datasset 2
an = 0
if an == 1:
    Images = []
    Target = []
    folder = './Dataset/Dataset_2/dataset/'
    path = os.listdir(folder)
    for i in range(len(path)):
        sub_fold = folder + path[i]
        sub_path = os.listdir(sub_fold)
        for j in range(len(sub_path)):
            print(i, j)
            file = sub_fold + '/' + sub_path[j]
            image, tar = Read_Image(file)
            if tar == 'with_mask':
                targ = 1
            elif tar == 'without_mask':
                targ = 0
            Images.append(image)
            Target.append(targ)
    Targets = np.asarray(Target).reshape(-1, 1)
    np.save('Images_2.npy', Images)
    np.save('Targets_2.npy', Targets)

# Optimization for Classification
an = 0
if an == 1:
    Fitness = []
    Best_solution = []
    for n in range(no_of_dataset):
        Feat = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Preprocess
        Target = np.load('Ground_truth_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Target
        Global_Vars.Feat = Feat
        Global_Vars.Target = Target
        Npop = 10
        Chlen = 3  # Hidden Neuron Count, Epoch, Step per epoch in AYolov3-HAC
        xmin = matlib.repmat(np.asarray([5, 5, 50]), Npop, 1)
        xmax = matlib.repmat(np.asarray([255, 50, 250]), Npop, 1)
        fname = Obj_Seg
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50

        print("RDA...")
        [bestfit1, fitness1, bestsol1, time1] = RDA(initsol, fname, xmin, xmax, Max_iter)  # RDA

        print("EBOA...")
        [bestfit2, fitness2, bestsol2, time2] = EBOA(initsol, fname, xmin, xmax, Max_iter)  # EBOA

        print("POA...")
        [bestfit3, fitness3, bestsol3, time3] = POA(initsol, fname, xmin, xmax, Max_iter)  # POA

        print("GMO...")
        [bestfit4, fitness4, bestsol4, time4] = GMO(initsol, fname, xmin, xmax, Max_iter)  # GMO

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # PROPOSED
        BestSol_CLS = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(),
                       bestsol5.squeeze()]
        fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]

        Fitness.append(fitness)
        Best_solution.append(BestSol_CLS)
    np.save('Fitness.npy', np.asarray(Fitness))
    np.save('BestSol.npy', np.asarray(Best_solution))  # Best solution


an = 0
if an == 1:
    Fitness = []
    Best_solution = []
    for n in range(no_of_dataset):
        Feat = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Preprocess
        Groundtruth = np.load('Ground_truth_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Preprocess
        BestSol = np.load('BestSol.npy', allow_pickle=True)[n]
        Predict, EVAl = Model_AYolov3_HAC(Feat, Groundtruth, sol=BestSol[-1, :])
        np.save('Faces_' + str(n + 1) + '.npy', Predict)

# Optimization for Classification
an = 0
if an == 1:
    Fitness = []
    Best_solution = []
    for n in range(no_of_dataset):
        Feat = np.load('Faces_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Preprocess
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Target
        Global_Vars.Feat = Feat
        Global_Vars.Target = Target
        Npop = 10
        Chlen = 6  # Hidden Neuron Count, Step per Epoch,  Hidden Neuron Count, Step per Epoch, Hidden Neuron Count, Step per Epoch in ADSSNet_LA
        xmin = matlib.repmat(np.asarray([5, 100, 5, 100, 5, 100]), Npop, 1)
        xmax = matlib.repmat(np.asarray([255, 500, 255, 500, 255, 500]), Npop, 1)
        fname = objfun_cls
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50

        print("RDA...")
        [bestfit1, fitness1, bestsol1, time1] = RDA(initsol, fname, xmin, xmax, Max_iter)  # RDA

        print("EBOA...")
        [bestfit2, fitness2, bestsol2, time2] = EBOA(initsol, fname, xmin, xmax, Max_iter)  # EBOA

        print("POA...")
        [bestfit3, fitness3, bestsol3, time3] = POA(initsol, fname, xmin, xmax, Max_iter)  # POA

        print("GMO...")
        [bestfit4, fitness4, bestsol4, time4] = GMO(initsol, fname, xmin, xmax, Max_iter)  # GMO

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # PROPOSED
        BestSol_CLS = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(),
                       bestsol5.squeeze()]
        fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]

        Fitness.append(fitness)
        Best_solution.append(BestSol_CLS)
    np.save('Fitness_Cls.npy', np.asarray(Fitness))
    np.save('BestSol_Cls.npy', np.asarray(Best_solution))  # Best solution

# Classification by Varying Activation
an = 0
if an == 1:
    Eval_all = []
    for n in range(no_of_dataset):
        Feat = np.load('Faces_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Preprocess
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Target
        BestSol = np.load('BestSol_CLS.npy', allow_pickle=True)[n]
        Epoch = [50, 100, 150, 200, 250]
        EVAL = []
        for EP in range(len(Epoch)):
            Eval = np.zeros((10, 14))
            learnperc = round(Feat.shape[0] * 0.75)
            Train_Data = Feat[:learnperc, :]
            Train_Target = Target[:learnperc, :]
            Test_Data = Feat[learnperc:, :]
            Test_Target = Target[learnperc:, :]
            for j in range(BestSol.shape[0]):
                print(j)
                sol = BestSol[j, :]
                Eval[j, :], pred = Model_OERLN(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol, EP=Epoch[EP])
            Eval[5, :], pred1 = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target, EP=Epoch[EP])
            Eval[6, :], pred2 = Model_GAN(Train_Data, Train_Target, Test_Data, Test_Target, EP=Epoch[EP])
            Eval[7, :], pred3 = Model_ResNet50(Train_Data, Train_Target, Test_Data, Test_Target, EP=Epoch[EP])
            Eval[8, :], pred4 = Model_OERLN(Train_Data, Train_Target, Test_Data, Test_Target, EP=Epoch[EP])
            Eval[9, :] = Eval[4, :]
            EVAL.append(Eval)
        Eval_all.append(EVAL)
    np.save('Evaluate_all.npy', np.asarray(Eval_all))  # Save the Eval all

PLot_ROC()
Plot_Confusion()
Plot_results()
Image_results()
Images_Sample()

