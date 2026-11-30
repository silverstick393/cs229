import numpy as np
import util
import sys

sys.path.append('../linearclass')

### NOTE : You need to complete logreg implementation first!

from logreg import LogisticRegression

# Character to replace with sub-problem letter in plot_path/save_path
WILDCARD = 'X'


def main(train_path, valid_path, test_path, save_path):
    """Problem 2: Logistic regression for incomplete, positive-only labels.

    Run under the following conditions:
        1. on t-labels,
        2. on y-labels,
        3. on y-labels with correction factor alpha.

    Args:
        train_path: Path to CSV file containing training set.
        valid_path: Path to CSV file containing validation set.
        test_path: Path to CSV file containing test set.
        save_path: Path to save predictions.
    """
    output_path_true = save_path.replace(WILDCARD, 'true')
    output_path_naive = save_path.replace(WILDCARD, 'naive')
    output_path_adjusted = save_path.replace(WILDCARD, 'adjusted')

    # *** START CODE HERE ***
    # Part (a): Train and test on true labels
    # Make sure to save predicted probabilities to output_path_true using np.savetxt()
    #로지스틱 회귀 함수를 부른다
    model = LogisticRegression()
    #t를 내놓고, 그리고 입력 데이터 앞에 1을 넣자
    # train_x, train_t = util.load_dataset(
    #     train_path,
    #     label_col='t',
    #     add_intercept=True
    # )
    # model.fit(train_x, train_t)
    # #참고로 axis = 0은 행의 방향, axis = 1은 열의 방향이다. 
    # #여기에서 np.concatenate((A,B), axis = 0)이면 1차원의 shape이 같아야한다.
    # test_x, test_t = util.load_dataset(
    #     test_path,
    #     label_col = 't',
    #     add_intercept = True
    # )
    # predictions = model.predict(train_x)
    
    # Part (b): Train on y-labels and test on true labels
    # Make sure to save predicted probabilities to output_path_naive using np.savetxt()
    # train_x, train_y = util.load_dataset(train_path, 'y', add_intercept=True)
    # model.fit(train_x, train_y)
    # alpha = 0.0
    # # for i in train_x:
    # #     if alpha < model.predict(i[:, None]):
    # #         alpha = model.predict(i[:, None])

    # alpha = np.max(model.predict(train_x))
    # test_x, test_y = util.load_dataset(
    #     test_path,
    #     label_col = 'y',
    #     add_intercept = True
    # )
    # predictions = model.predict(test_x)/alpha    
    # Part (f): Apply correction factor using validation set and test on true labels
    # Plot and use np.savetxt to save outputs to output_path_adjusted
    train_x, train_y = util.load_dataset(train_path, 'y', add_intercept=True)
    count = 0
    for i in train_y: 
        if i :
            count+=1
    model.fit(train_x, train_y)
    sum = 0
    for i in range(train_x.size[0]):
        if train_y[i] :
            sum += model.predict(train_x[i][:, np.newaxis])
    alpha = sum/count
    test_x, test_y = util.load_dataset(
        test_path,
        label_col = 'y',
        add_intercept = True
    )
    predictions = model.predict(test_x)/alpha       
    # *** END CODER HERE

if __name__ == '__main__':
    main(train_path='train.csv',
        valid_path='valid.csv',
        test_path='test.csv',
        save_path='posonly_X_pred.txt')
