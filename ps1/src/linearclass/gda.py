import numpy as np
import util


def main(train_path, valid_path, save_path):
    """Problem: Gaussian discriminant analysis (GDA)

    Args:
        train_path: Path to CSV file containing dataset for training.
        valid_path: Path to CSV file containing dataset for validation.
        save_path: Path to save predicted probabilities using np.savetxt().
    """
    # Load dataset
    x_train, y_train = util.load_dataset(train_path, add_intercept=False)

    # *** START CODE HERE ***
    # Train a GDA classifier
    # Plot decision boundary on validation set
    # Use np.savetxt to save outputs from validation set to save_path
    x_valid, y_valid = util.load_dataset(
        valid_path, add_intercept=False
    )

    # 모델 학습
    clf = GDA()
    clf.fit(x_train, y_train)

    # 검증 데이터 예측
    predictions = clf.predict(x_valid)

    # 예측 결과 출력
    print(predictions)

    # 파일 저장
    np.savetxt(save_path, predictions)
    # *** END CODE HERE ***


class GDA:
    """Gaussian Discriminant Analysis.

    Example usage:
        > clf = GDA()
        > clf.fit(x_train, y_train)
        > clf.predict(x_eval)
    """
    def __init__(self, step_size=0.01, max_iter=10000, eps=1e-5,
                 theta_0=None, verbose=True):
        """
        Args:
            step_size: Step size for iterative solvers only.
            max_iter: Maximum number of iterations for the solver.
            eps: Threshold for determining convergence.
            theta_0: Initial guess for theta. If None, use the zero vector.
            verbose: Print loss values during training.
        """
        self.theta = theta_0
        self.step_size = step_size
        self.max_iter = max_iter
        self.eps = eps
        self.verbose = verbose

    def fit(self, x, y):
        """Fit a GDA model to training set given by x and y by updating
        self.theta.

        Args:
            x: Training example inputs. Shape (n_examples, dim).
            y: Training example labels. Shape (n_examples,).
        """
        # *** START CODE HERE ***
        # Find phi, mu_0, mu_1, and sigma
        # Write theta in terms of the parameters
        n, d = x.shape
        isOne = 0
        isZero = 0
        mu_0 = np.zeros(d)
        mu_1 = np.zeros(d)
        for i in range(n):
            if y[i] :
                isOne +=1
                mu_1 += x[i]
            else:
                isZero += 1
                mu_0 += x[i]
        phi = isOne/n
        mu_0 /= isZero
        mu_1 /= isOne
        mu_0 = mu_0[:, np.newaxis]
        mu_1 = mu_1[:, np.newaxis]
        sigma = np.zeros((d,d))
        for i in range(n):
            if y[i] :
                sigma += np.outer((x[i][:, np.newaxis] - mu_1),(x[i][:, np.newaxis] - mu_1))
            else:
                sigma += np.outer((x[i][:, np.newaxis] - mu_0),(x[i][:, np.newaxis] - mu_0))
        sigma /= n

        theta = np.linalg.inv(sigma) @ (mu_1 - mu_0)
        theta0 = (mu_0.T @ np.linalg.inv(sigma) @ mu_0 - mu_1.T @ np.linalg.inv(sigma) @ mu_1)/2 + np.log(phi / (1-phi))
        self.theta = np.concatenate(([theta0[0].item(0)], theta.ravel()))
        # *** END CODE HERE ***

    def predict(self, x):
        """Make a prediction given new inputs x.

        Args:
            x: Inputs of shape (n_examples, dim).

        Returns:
            Outputs of shape (n_examples,).
        """
        # *** START CODE HERE ***
        n = len(x)
        ans = []
        for i in range(n):
            x_i = np.concatenate(([1], x[i]))
            ans.append(1/(1+ np.exp(-self.theta.T @ x_i)))
        return np.array(ans)
        # *** END CODE HERE

if __name__ == '__main__':
    main(train_path='ds1_train.csv',
         valid_path='ds1_valid.csv',
         save_path='gda_pred_1.txt')

    main(train_path='ds2_train.csv',
         valid_path='ds2_valid.csv',
         save_path='gda_pred_2.txt')
