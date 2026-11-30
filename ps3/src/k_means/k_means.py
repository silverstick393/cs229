from __future__ import division, print_function
import argparse
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
import os
import random
"""
512*512 이미지픽셀이 있고, 1byte로 색상의 정도를 표현한다(0~255)까지. 색상은 RGB로 3개로 이루어졌다.
이러한 것을 16개의 덩어리로 만들자.

"""

def init_centroids(num_clusters, image):
    """
    Initialize a `num_clusters` x image_shape[-1] nparray to RGB
    values of randomly chosen pixels of`image`

    Parameters
    ----------
    num_clusters : int
        Number of centroids/clusters
    image : nparray
        (H, W, C) image represented as an nparray

    Returns
    -------
    centroids_init : nparray
        Randomly initialized centroids
    """

    # *** START YOUR CODE ***
    # raise NotImplementedError('init_centroids function not implemented')
    
    # Initialize a `num_clusters` x image_shape[-1] nparray to RGB
    # values of randomly chosen pixels of`image`
    H, W, C = image.shape
    centroids_init = np.empty((num_clusters, C))
    for idx in range(num_clusters):
        randH = np.random.randint(0, H)
        randW = np.random.randint(0, W)
        centroids_init[idx] = image[randH][randW]
    # *** END YOUR CODE ***

    return centroids_init


def update_centroids(centroids, image, max_iter=30, print_every=10):
    """
    Carry out k-means centroid update step `max_iter` times

    Parameters
    ----------
    centroids : nparray
        The centroids stored as an nparray
    image : nparray
        (H, W, C) image represented as an nparray
    max_iter : int
        Number of iterations to run
    print_every : int
        Frequency of status update

    Returns
    -------
    new_centroids : nparray
        Updated centroids
    """

    # *** START YOUR CODE ***
    # raise NotImplementedError('update_centroids function not implemented')
        # Usually expected to converge long before `max_iter` iterations
                # Initialize `dist` vector to keep track of distance to every centroid
                # Loop over all centroids and store distances in `dist`
                # Find closest centroid and update `new_centroids`
        # Update `new_centroids`
    
    #1. dist vector를 통해서 각 픽셀마다 중심점까지의 색상 거리들을 모두 계산하자
    #2. 그 중에서 가장 짧은 색상 거리를 찾고, 그 색상 거리를 통해 나온 중심점에 속한다고 하자
    #3. 중심점에 속한 애들을 기준으로 다시 중심점의 색상 위치를 계산하자
    # dist vector은 R,G,B 를 중심으로 계산한다.
    # dist vector는 구조가 [ N/ H/ centroid의 개수 : dist를 담을 값 / 어느 centroid에 속하는지]
    for iter in range(max_iter):
        n, c = centroids.shape
        H, N, _ = image.shape
        dist = np.empty((H, N, n))
        index = np.empty((H, N))
        for tempH in range(H):
            for tempN in range(N):
                for idx in range(n):
                    distance = 0
                    for color in range(c):
                        distance += (centroids[idx][color] - image[tempH][tempN][color]) ** 2
                    dist[tempH][tempN][idx] = distance
                index[tempH][tempN] = np.argmin(dist[tempH][tempN])
        temp_centroids = np.zeros((n, c))        
        for idx in range(n):
            count = 0
            for tempH in range(H):
                for tempN in range(N):
                    if(index[tempH][tempN] != idx):
                        continue
                    else:
                        count += 1
                        for color in range(c):
                            temp_centroids[idx][color] += image[tempH][tempN][color]
            if count > 0:
                temp_centroids[idx] /= count
            else:
                temp_centroids[idx] = centroids[idx]
        centroids = temp_centroids
        if (iter + 1) % print_every == 0:
            print(f"Iteration {iter + 1}/{max_iter}")
                
    # *** END YOUR CODE ***

    return centroids


def update_image(image, centroids):
    """
    Update RGB values of pixels in `image` by finding
    the closest among the `centroids`

    Parameters
    ----------
    image : nparray
        (H, W, C) image represented as an nparray
    centroids : int
        The centroids stored as an nparray

    Returns
    -------
    image : nparray
        Updated image
    """

    # *** START YOUR CODE ***
    # raise NotImplementedError('update_image function not implemented')
            # Initialize `dist` vector to keep track of distance to every centroid
            # Loop over all centroids and store distances in `dist`
            # Find closest centroid and update pixel value in `image`
    H, W, C = image.shape
    num_centroid, _ = centroids.shape
    for tempH in range(H):
        for tempW in range(W):
            distance = np.inf
            temp_idx = 0
            
            for idx in range(num_centroid):
                temp_distance = 0
                for color in range(C):
                    temp_distance += (centroids[idx][color] - image[tempH][tempW][color]) ** 2
                if(temp_distance < distance):
                    distance = temp_distance
                    temp_idx = idx
            image[tempH][tempW] = centroids[temp_idx]
    # *** END YOUR CODE ***

    return image


def main(args):

    # Setup
    max_iter = args.max_iter
    print_every = args.print_every
    image_path_small = args.small_path
    image_path_large = args.large_path
    num_clusters = args.num_clusters
    figure_idx = 0

    # Load small image
    image = np.copy(mpimg.imread(image_path_small))
    print('[INFO] Loaded small image with shape: {}'.format(np.shape(image)))
    plt.figure(figure_idx)
    figure_idx += 1
    plt.imshow(image)
    plt.title('Original small image')
    plt.axis('off')
    savepath = os.path.join('.', 'orig_small.png')
    plt.savefig(savepath, transparent=True, format='png', bbox_inches='tight')

    # Initialize centroids
    print('[INFO] Centroids initialized')
    centroids_init = init_centroids(num_clusters, image)

    # Update centroids
    print(25 * '=')
    print('Updating centroids ...')
    print(25 * '=')
    centroids = update_centroids(centroids_init, image, max_iter, print_every)

    # Load large image
    image = np.copy(mpimg.imread(image_path_large))
    image.setflags(write=1)
    print('[INFO] Loaded large image with shape: {}'.format(np.shape(image)))
    plt.figure(figure_idx)
    figure_idx += 1
    plt.imshow(image)
    plt.title('Original large image')
    plt.axis('off')
    savepath = os.path.join('.', 'orig_large.png')
    plt.savefig(fname=savepath, transparent=True, format='png', bbox_inches='tight')

    # Update large image with centroids calculated on small image
    print(25 * '=')
    print('Updating large image ...')
    print(25 * '=')
    image_clustered = update_image(image, centroids)

    plt.figure(figure_idx)
    figure_idx += 1
    plt.imshow(image_clustered)
    plt.title('Updated large image')
    plt.axis('off')
    savepath = os.path.join('.', 'updated_large.png')
    plt.savefig(fname=savepath, transparent=True, format='png', bbox_inches='tight')

    print('\nCOMPLETE')
    plt.show()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--small_path', default='./peppers-small.tiff',
                        help='Path to small image')
    parser.add_argument('--large_path', default='./peppers-large.tiff',
                        help='Path to large image')
    parser.add_argument('--max_iter', type=int, default=150,
                        help='Maximum number of iterations')
    parser.add_argument('--num_clusters', type=int, default=16,
                        help='Number of centroids/clusters')
    parser.add_argument('--print_every', type=int, default=10,
                        help='Iteration print frequency')
    args = parser.parse_args()
    main(args)
