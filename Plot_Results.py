import numpy as np
from prettytable import PrettyTable
from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt
from itertools import cycle
from sklearn import metrics
import cv2 as cv


no_of_dataset = 2


def PLot_ROC():
    lw = 2
    cls = ['CNN', 'GAN', 'RESNET50', 'OERLN', 'FWGMOA-OERLN']
    for a in range(no_of_dataset):  # For 5 Datasets
        Actual = np.load('Target_' + str(a + 1) + '.npy', allow_pickle=True).astype('int')
        colors = cycle(["blue", "crimson", "gold", "lime", "black"])  # "cornflowerblue","darkorange", "aqua"
        for i, color in zip(range(len(cls)), colors):  # For all classifiers
            Predicted = np.load('Y_Score.npy', allow_pickle=True)[a][i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(
                false_positive_rate1,
                true_positive_rate1,
                color=color,
                lw=lw,
                label=cls[i], )
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path1 = "./Results/Dataset_%a_ROC.png" % (a + 1)
        plt.savefig(path1)
        plt.show()


def Plot_Confusion():
    Actual = np.load('Actual.npy', allow_pickle=True)
    Predict = np.load('Predict.npy', allow_pickle=True)
    for n in range(no_of_dataset):
        confusion_matrix = metrics.confusion_matrix(Actual[n], Predict[n])
        cm_display = metrics.ConfusionMatrixDisplay(confusion_matrix=confusion_matrix, display_labels=[False, True])
        cm_display.plot()
        path = "./Results/Confusion_matrix_Dataset_%s.png" % (n + 1)
        plt.savefig(path)
        plt.show()


def Plot_results():  # For classification
    eval1 = np.load('Evaluate_all.npy', allow_pickle=True)
    Terms = ['accuracy', 'sensitivity', 'FNR', 'specificity', 'FPR', 'precision', 'FDR', 'NPV', 'FOR', 'F1_score',
             'MCC']
    Graph_Terms = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    Algorithm = ['TERMS', 'RDA-OERLN', 'EBOA-OERLN', 'POA-OERLN', 'EGMO-OERLN', 'FWGMOA-OERLN']
    Classifier = ['TERMS', 'CNN', 'GAN', 'RESNET50', 'OERLN', 'FWGMOA-OERLN']
    for i in range(eval1.shape[0]):
        value1 = eval1[i, 3, :, 4:]

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], value1[j, :])
        print('-------------------------------------------------- Epoch - Dataset', i + 1, 'Algorithm Comparison',
              '--------------------------------------------------')
        print(Table)

        Table = PrettyTable()
        Table.add_column(Classifier[0], Terms)
        for j in range(len(Classifier) - 1):
            Table.add_column(Classifier[j + 1], value1[len(Algorithm) + j - 1, :])
        print('-------------------------------------------------- Epoch - Dataset', i + 1, 'Classifier Comparison',
              '--------------------------------------------------')
        print(Table)

    learnper = [50, 100, 150, 200, 250]
    for i in range(eval1.shape[0]):
        Graph = np.zeros((len(Terms), eval1.shape[1], eval1.shape[2] + 1))
        for j in range(len(Terms)):

            for k in range(eval1.shape[1]):
                for l in range(eval1.shape[2]):
                    if j == 9:
                        Graph[j, k, l] = eval1[i, k, l, Graph_Terms[j] + 4]
                    else:
                        Graph[j, k, l] = eval1[i, k, l, Graph_Terms[j] + 4]

        for p in range(len(Graph_Terms)):
            if (p % 2) == 0:
                if p == 0:

                    plt.plot(learnper, Graph[p, :, 0], color='r', linewidth=3, marker='o', markerfacecolor='blue',
                             markersize=12,
                             label="RDA-OERLN")
                    plt.plot(learnper, Graph[p, :, 1], color='g', linewidth=3, marker='o', markerfacecolor='red',
                             markersize=12,
                             label="EBOA-OERLN")
                    plt.plot(learnper, Graph[p, :, 2], color='b', linewidth=3, marker='o', markerfacecolor='green',
                             markersize=12,
                             label="POA-OERLN")
                    plt.plot(learnper, Graph[p, :, 3], color='c', linewidth=3, marker='o', markerfacecolor='yellow',
                             markersize=12,
                             label="EGMO-OERLN")
                    plt.plot(learnper, Graph[p, :, 4], color='k', linewidth=3, marker='o', markerfacecolor='cyan',
                             markersize=12,
                             label="FWGMOA-OERLN")
                    plt.xticks(learnper, ('50', '100', '150', '200', '250'))
                    plt.xlabel('Epoch')
                    plt.ylabel(Terms[p])
                    # plt.ylim([83, 97])
                    plt.legend(loc=4)
                    plt.tight_layout()
                    path1 = "./Results_New/Dataset_%s_comp_%s_%s_line_Alg.png" % (i + 1, p + 1, Terms[p])
                    plt.savefig(path1)
                    plt.show()

                    fig = plt.figure()
                    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
                    X = np.arange(5)

                    ax.bar(X + 0.00, Graph[p, :, 5], color='r', width=0.10, label="CNN")
                    ax.bar(X + 0.10, Graph[p, :, 6], color='g', width=0.10, label="GAN")
                    ax.bar(X + 0.20, Graph[p, :, 7], color='b', width=0.10, label="RESNET50")
                    ax.bar(X + 0.30, Graph[p, :, 8], color='m', width=0.10, label="OERLN")
                    ax.bar(X + 0.40, Graph[p, :, 4], color='k', width=0.10, label="FWGMOA-OERLN")
                    plt.xticks(X + 0.10, ('50', '100', '150', '200', '250'))
                    plt.xlabel('Epoch')
                    plt.ylabel(Terms[p])
                    plt.legend(loc=1)
                    # plt.ylim([83, 97])
                    path1 = "./Results_New/Dataset_%s_comp_%s_%s_bar_net.png" % (i + 1, p + 1, Terms[p])
                    plt.savefig(path1)
                    plt.show()

                elif (p != 0) & (p <= 7):
                    fig = plt.figure()
                    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
                    X = np.arange(5)
                    ax.bar(X, Graph[p + 1, 3, 0:5], color='r')
                    ax.bar(X, Graph[p + 2, 3, 0:5], bottom=Graph[p + 1, 3, 0:5], color='b')

                    plt.xticks(X + 0.10, ('RDA-OERLN', 'EBOA-OERLN', 'POA-OERLN', 'EGMO-OERLN', 'FWGMOA-OERLN'),
                               rotation=15)
                    plt.xlabel('Algorithms')
                    # plt.ylabel('Learning percentage %')
                    plt.legend([Terms[p + 1], Terms[p + 2]], loc=4)
                    path1 = "./Results_New/Dataset_%s_comp_%s_%s_bar_alg.png" % (i + 1, p + 1, p + 2)
                    plt.savefig(path1)
                    plt.show()

                    fig = plt.figure()
                    ax = fig.add_axes([0.1, 0.1, 0.8, 0.8])
                    X = np.arange(5)
                    ax.bar(X, Graph[p + 1, 3, 5:10], color='r')
                    ax.bar(X, Graph[p + 2, 3, 5:10], bottom=Graph[p + 1, 3, 5:10], color='b')
                    plt.xticks(X + 0.10, ('CNN', 'GAN', 'RESNET50', 'OERLN', 'FWGMOA-OERLN'))
                    plt.legend([Terms[p + 1], Terms[p + 2]], loc=4)
                    path1 = "./Results/Dataset_%s_comp_%s_%s_bar_net.png" % (i + 1, p + 1, p + 2)
                    plt.savefig(path1)


def Image_results():
    for n in range(no_of_dataset):
        Original = np.load('Image_' + str(n + 1) + '.npy', allow_pickle=True)
        segmented = np.load('viola_jones_' + str(n + 1) + '.npy', allow_pickle=True)
        Ground_truth = np.load('Faces_' + str(n + 1) + '.npy', allow_pickle=True)
        Image = [[0, 1, 2, 3, 6], [0, 1, 2, 7, 8]]
        for i in range(len(Image[n])):
            cls = ['Dataset_1', 'Dataset_2']
            print(cls[n], i)
            Orig = Original[Image[n][i]]
            Seg_1 = segmented[Image[n][i]]
            gt = Ground_truth[i]

            plt.suptitle('Images from ' + cls[n] + ' ', fontsize=20)
            plt.subplot(1, 3, 1).axis('off')
            plt.imshow(Orig)
            plt.title('Orignal', fontsize=10)
            plt.subplot(1, 3, 2).axis('off')
            plt.imshow(Seg_1)
            plt.title('Face detected', fontsize=10)
            plt.subplot(1, 3, 3).axis('off')
            plt.imshow(gt)
            plt.title('Face cropped', fontsize=10)
            path1 = "./Updated_results/Img_res/%s_Img_%s_.png" % (cls[n], i + 1)
            plt.savefig(path1)
            plt.show()
            cv.imwrite('./Results/Img_Res/original-' + str(i + 1) + '.png', Orig)
            cv.imwrite('./Results/Img_Res/Face_detected-' + str(i + 1) + '.png', Seg_1)
            cv.imwrite('./Results/Img_Res/Face_cropped-' + str(i + 1) + '.png', gt)


def Images_Sample():
    for n in range(no_of_dataset):
        cls = ['Dataset_1', 'Dataset_2']
        Original = np.load('Image_' + str(n + 1) + '.npy', allow_pickle=True)
        for i in range(1543, 1544):
            print(n)
            # image = Images[i]
            Orig_1 = Original[i]
            Orig_2 = Original[i + 1]
            Orig_3 = Original[i + 2]
            Orig_4 = Original[i + 3]
            Orig_5 = Original[i + 4]
            Orig_6 = Original[i + 5]
            plt.suptitle('Sample Images from ' + cls[n] + ' ', fontsize=25)
            plt.subplot(2, 3, 1).axis('off')
            plt.imshow(Orig_1)
            plt.subplot(2, 3, 2).axis('off')
            plt.imshow(Orig_2)
            plt.subplot(2, 3, 3).axis('off')
            plt.imshow(Orig_3)
            plt.subplot(2, 3, 4).axis('off')
            plt.imshow(Orig_4)
            plt.subplot(2, 3, 5).axis('off')
            plt.imshow(Orig_5)
            plt.subplot(2, 3, 6).axis('off')
            plt.imshow(Orig_6)
            path1 = "./Updated_results/Img_res/Sample of _%s_%s_image.png" % (cls[n], i + 1)
            plt.savefig(path1)
            plt.show()


if __name__ == '__main__':
    PLot_ROC()
    Plot_Confusion()
    Plot_results()
    Image_results()
    Images_Sample()
