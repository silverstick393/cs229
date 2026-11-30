import matplotlib.pyplot as plt
import numpy as np
import os

PLOT_COLORS = ['red', 'green', 'blue', 'orange']  # Colors for your plots
K = 4           # Number of Gaussians in the mixture model
NUM_TRIALS = 3  # Number of trials to run (can be adjusted for debugging)
UNLABELED = -1  # Cluster label for unlabeled data points (do not change)


def main(is_semi_supervised, trial_num):
    """Problem 3: EM for Gaussian Mixture Models (unsupervised and semi-supervised)"""
    print('Running {} EM algorithm...'
          .format('semi-supervised' if is_semi_supervised else 'unsupervised'))

    # Load dataset
    train_path = os.path.join('.', 'train.csv')
    x_all, z_all = load_gmm_dataset(train_path)

    # Split into labeled and unlabeled examples
    labeled_idxs = (z_all != UNLABELED).squeeze()
    x_tilde = x_all[labeled_idxs, :]   # Labeled examples
    z_tilde = z_all[labeled_idxs, :]   # Corresponding labels
    x = x_all[~labeled_idxs, :]        # Unlabeled examples

    # *** START CODE HERE ***
    # (1) Initialize mu and sigma by splitting the n_examples data points uniformly at random
    # into K groups, then calculating the sample mean and covariance for each group
    # (2) Initialize phi to place equal probability on each Gaussian
    # phi should be a numpy array of shape (K,)
    # (3) Initialize the w values to place equal probability on each Gaussian
    # w should be a numpy array of shape (m, K)

    # n개의 예시를 k개의 group으로 나누어보자.
    n, d = x.shape
    k = K
    n_all, _ = x_all.shape
    # mu랑 sigma를 구하자
    mu = np.zeros((k, d))
    sigma = np.zeros((k, d, d))
    batch_size = n_all // k
    shuffled = x_all[np.random.permutation(n_all)]
    for idx in range(k):
        mu[idx] = np.sum(shuffled[idx * batch_size : (idx + 1) * batch_size], axis = 0)/batch_size

    for idx in range(k):
        nominant = (shuffled[idx * batch_size : (idx + 1) * batch_size] - mu[idx]).T @ (shuffled[idx * batch_size : (idx + 1) * batch_size] - mu[idx])
        sigma[idx] = nominant / batch_size

    # phi를 구하자
    phi = np.ones(k) / k

    # w를 구하자
    w = np.ones((n, k))/k
    # *** END CODE HERE ***

    if is_semi_supervised:
        w = run_semi_supervised_em(x, x_tilde, z_tilde, w, phi, mu, sigma)
    else:
        w = run_em(x, w, phi, mu, sigma)

    # Plot your predictions
    z_pred = np.zeros(n)
    if w is not None:  # Just a placeholder for the starter code
        for i in range(n):
            z_pred[i] = np.argmax(w[i])

    plot_gmm_preds(x, z_pred, is_semi_supervised, plot_id=trial_num)


def run_em(x, w, phi, mu, sigma):
    """Problem 3(d): EM Algorithm (unsupervised).

    See inline comments for instructions.

    Args:
        x: Design matrix of shape (n_examples, dim).
        w: Initial weight matrix of shape (n_examples, k).
        phi: Initial mixture prior, of shape (k,).
        mu: Initial cluster means, list of k arrays of shape (dim,).
        sigma: Initial cluster covariances, list of k arrays of shape (dim, dim).

    Returns:
        Updated weight matrix of shape (n_examples, k) resulting from EM algorithm.
        More specifically, w[i, j] should contain the probability of
        example x^(i) belonging to the j-th Gaussian in the mixture.
    """
    # No need to change any of these parameters
    eps = 1e-3  # Convergence threshold
    max_iter = 1000

    # Stop when the absolute change in log-likelihood is < eps
    # See below for explanation of the convergence criterion
    it = 0
    ll = prev_ll = None
    while it < max_iter and (prev_ll is None or np.abs(ll - prev_ll) >= eps):
        # *** START CODE HERE
        # (1) E-step: Update your estimates in w
        # (2) M-step: Update the model parameters phi, mu, and sigma
        # (3) Compute the log-likelihood of the data to check for convergence.
        # By log-likelihood, we mean `ll = sum_x[log(sum_z[p(x|z) * p(z)])]`.
        # We define convergence by the first iteration where abs(ll - prev_ll) < eps.
        # Hint: For debugging, recall part (a). We showed that ll should be monotonically increasing.
        # E-step 시작 w값 업데이트 하기
        n, k = w.shape
        _, d = x.shape
        # E-step
        for data_idx in range(n):
            denominant = 0
            for z_value in range(k):
                nominant = phi[z_value] * 1 / (((2 * np.pi) ** (d / 2)) * np.linalg.det(sigma[z_value]) ** (1/2)) * np.exp(-(1/2) * (x[data_idx] - mu[z_value]).T @ np.linalg.inv(sigma[z_value]) @ (x[data_idx] - mu[z_value]))
                denominant += nominant
                w[data_idx][z_value] = nominant
            #w값 업데이트
            w[data_idx][:] /= denominant 

        # M-step
        eff = np.zeros(k)
        for z_value in range(k):
            #각 가우스에 할당 된 전체 확률을 구하자.
            for data_idx in range(n):
                eff[z_value] += w[data_idx][z_value]

        #phi - update
        phi[:] = eff[:]/n
        
        #mean - update
        for j in range(k):
            nominant = np.zeros(d)
            for i in range(n):
                nominant += w[i][j] * x[i]
            mu[j] = nominant / eff[j]
        #cov - update
        for j in range(k):
            nominant = np.zeros((d, d))
            for i in range(n):
                nominant += w[i][j] * (x[i] - mu[j])[:, np.newaxis] @ (x[i] - mu[j])[:, np.newaxis].T
            sigma[j] = nominant / eff[j]        

        # ll update
        prev_ll = ll
        ll = 0
        for data_idx in range(n):
            value = 0
            for z_value in range(k):
                value += phi[z_value] * 1 / (((2 * np.pi) ** (d / 2)) * np.linalg.det(sigma[z_value]) ** (1/2)) * np.exp(-(1/2) * (x[data_idx] - mu[z_value]).T @ np.linalg.inv(sigma[z_value]) @ (x[data_idx] - mu[z_value]))
            ll += np.log(value)
            
        it += 1
        # *** END CODE HERE ***

    return w


def run_semi_supervised_em(x, x_tilde, z_tilde, w, phi, mu, sigma):
    """Problem 3(e): Semi-Supervised EM Algorithm.

    See inline comments for instructions.

    Args:
        x: Design matrix of unlabeled examples of shape (n_examples_unobs, dim).
        x_tilde: Design matrix of labeled examples of shape (n_examples_obs, dim).
        z_tilde: Array of labels of shape (n_examples_obs, 1).
        w: Initial weight matrix of shape (n_examples, k).
        phi: Initial mixture prior, of shape (k,).
        mu: Initial cluster means, list of k arrays of shape (dim,).
        sigma: Initial cluster covariances, list of k arrays of shape (dim, dim).

    Returns:
        Updated weight matrix of shape (n_examples, k) resulting from semi-supervised EM algorithm.
        More specifically, w[i, j] should contain the probability of
        example x^(i) belonging to the j-th Gaussian in the mixture.
    """
    # No need to change any of these parameters
    alpha = 20.  # Weight for the labeled examples
    eps = 1e-3   # Convergence threshold
    max_iter = 1000

    # Stop when the absolute change in log-likelihood is < eps
    # See below for explanation of the convergence criterion
    it = 0
    ll = prev_ll = None
    while it < max_iter and (prev_ll is None or np.abs(ll - prev_ll) >= eps):
        # *** START CODE HERE ***
        # (1) E-step: Update your estimates in w
        # (2) M-step: Update the model parameters phi, mu, and sigma
        # (3) Compute the log-likelihood of the data to check for convergence.
        # Hint: Make sure to include alpha in your calculation of ll.
        # Hint: For debugging, recall part (a). We showed that ll should be monotonically increasing.
        n, k = w.shape
        _, d = x.shape

        N, _ = x_tilde.shape

        # E-step
        for data_idx in range(n):
            denominant = 0
            for z_value in range(k):
                nominant = phi[z_value] * 1 / (((2 * np.pi) ** (d / 2)) * np.linalg.det(sigma[z_value]) ** (1/2)) * np.exp(-(1/2) * (x[data_idx] - mu[z_value]).T @ np.linalg.inv(sigma[z_value]) @ (x[data_idx] - mu[z_value]))
                denominant += nominant
                w[data_idx][z_value] = nominant
            #w값 업데이트
            w[data_idx][:] /= denominant 

        # M-step
        eff = np.zeros(k)
        for z_value in range(k):
            #각 가우스에 할당 된 전체 확률을 구하자.
            for data_idx in range(n):
                eff[z_value] += w[data_idx][z_value]
        
        #sup 인 경우
        for data_idx in range(N):
            eff[int(z_tilde[data_idx].item())] += alpha

        phi[:] = eff[:]/(n + alpha * N)        
        #mean - update
        for j in range(k):
            nominant = np.zeros(d)
            for i in range(n):
                nominant += w[i][j] * x[i]

            for i in range(N):
                if(int(z_tilde[i].item()) == j):
                    nominant += alpha * x_tilde[i]
            mu[j] = nominant / eff[j]

        #cov - update
        for j in range(k):
            nominant = np.zeros((d, d))
            for i in range(n):
                nominant += w[i][j] * (x[i] - mu[j])[:, np.newaxis] @ (x[i] - mu[j])[:, np.newaxis].T
            for i in range(N):
                if(int(z_tilde[i].item()) == j):
                    nominant += alpha * (x_tilde[i] - mu[j])[:, np.newaxis] @ (x_tilde[i] - mu[j])[:, np.newaxis].T
            sigma[j] = nominant / eff[j]        

        # ll update
        prev_ll = ll
        ll = 0
        for data_idx in range(n):
            value = 0
            for z_value in range(k):
                value += phi[z_value] * 1 / (((2 * np.pi) ** (d / 2)) * np.linalg.det(sigma[z_value]) ** (1/2)) * np.exp(-(1/2) * (x[data_idx] - mu[z_value]).T @ np.linalg.inv(sigma[z_value]) @ (x[data_idx] - mu[z_value]))
            ll += np.log(value)

        for data_idx in range(N):
            value = 0
            z_value = int(z_tilde[data_idx, 0])
            gaussian =  1 / (((2 * np.pi) ** (d / 2)) * np.linalg.det(sigma[z_value]) ** (1/2)) * np.exp(-(1/2) * (x_tilde[data_idx] - mu[z_value]).T @ np.linalg.inv(sigma[z_value]) @ (x_tilde[data_idx] - mu[z_value]))
            value += np.log(phi[z_value] * gaussian)
            ll += alpha * value
        it += 1
        # *** END CODE HERE ***

    return w


# *** START CODE HERE ***
# Helper functions
# *** END CODE HERE ***


def plot_gmm_preds(x, z, with_supervision, plot_id):
    """Plot GMM predictions on a 2D dataset `x` with labels `z`.

    Write to the output directory, including `plot_id`
    in the name, and appending 'ss' if the GMM had supervision.

    NOTE: You do not need to edit this function.
    """
    plt.figure(figsize=(12, 8))
    plt.title('{} GMM Predictions'.format('Semi-supervised' if with_supervision else 'Unsupervised'))
    plt.xlabel('x_1')
    plt.ylabel('x_2')

    for x_1, x_2, z_ in zip(x[:, 0], x[:, 1], z):
        color = 'gray' if z_ < 0 else PLOT_COLORS[int(z_)]
        alpha = 0.25 if z_ < 0 else 0.75
        plt.scatter(x_1, x_2, marker='.', c=color, alpha=alpha)

    file_name = 'pred{}_{}.pdf'.format('_ss' if with_supervision else '', plot_id)
    save_path = os.path.join('.', file_name)
    plt.savefig(save_path)


def load_gmm_dataset(csv_path):
    """Load dataset for Gaussian Mixture Model.

    Args:
         csv_path: Path to CSV file containing dataset.

    Returns:
        x: NumPy array shape (n_examples, dim)
        z: NumPy array shape (n_exampls, 1)

    NOTE: You do not need to edit this function.
    """

    # Load headers
    with open(csv_path, 'r') as csv_fh:
        headers = csv_fh.readline().strip().split(',')

    # Load features and labels
    x_cols = [i for i in range(len(headers)) if headers[i].startswith('x')]
    z_cols = [i for i in range(len(headers)) if headers[i] == 'z']

    x = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=x_cols, dtype=float)
    z = np.loadtxt(csv_path, delimiter=',', skiprows=1, usecols=z_cols, dtype=float)

    if z.ndim == 1:
        z = np.expand_dims(z, axis=-1)

    return x, z


if __name__ == '__main__':
    np.random.seed(229)
    # Run NUM_TRIALS trials to see how different initializations
    # affect the final predictions with and without supervision
    for t in range(NUM_TRIALS):
        # main(is_semi_supervised=False, trial_num=t)

        # *** START CODE HERE ***
        # Once you've implemented the semi-supervised version,
        # uncomment the following line.
        # You do not need to add any other lines in this code block.
        main(is_semi_supervised=True, trial_num=t)
        # *** END CODE HERE ***
