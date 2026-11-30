import collections

import numpy as np

import util
import svm


def get_words(message):
    """Get the normalized list of words from a message string.

    This function should split a message into words, normalize them, and return
    the resulting list. For splitting, you should split on spaces. For normalization,
    you should convert everything to lowercase.

    Args:
        message: A string containing an SMS message

    Returns:
       The list of normalized words from the message.
    """

    # *** START CODE HERE ***
    #spliting 
    word = message.split(' ')
    #normalization
    for i in range(len(word)):
        word[i] = word[i].lower()

    return word
    # *** END CODE HERE ***


def create_dictionary(messages):
    """Create a dictionary mapping words to integer indices.

    This function should create a dictionary of word to indices using the provided
    training messages. Use get_words to process each message.

    Rare words are often not useful for modeling. Please only add words to the dictionary
    if they occur in at least five messages.

    Args:
        messages: A list of strings containing SMS messages

    Returns:
        A python dict mapping words to integers.
    """

    # *** START CODE HERE ***
    count = dict()
    for message in messages:
        word = get_words(message)
        temp = list()
        for i in range(len(word)):
            if word[i] not in temp:
                temp.append(word[i])
        for i in range(len(temp)):
            if count.get(temp[i]) is None:
                count[temp[i]] = 1
            else: 
                count[temp[i]]+=1
    num = 0
    dictionary = dict()
    for i in count.keys():
        if(count[i] < 5) : continue
        else:
            dictionary[i] = num
            num+=1
    return dictionary
    # *** END CODE HERE ***


def transform_text(messages, word_dictionary):
    """Transform a list of text messages into a numpy array for further processing.

    This function should create a numpy array that contains the number of times each word
    of the vocabulary appears in each message. 
    Each row in the resulting array should correspond to each message 
    and each column should correspond to a word of the vocabulary.

    Use the provided word dictionary to map words to column indices. Ignore words that
    are not present in the dictionary. Use get_words to get the words for a message.

    Args:
        messages: A list of strings where each string is an SMS message.
        word_dictionary: A python dict mapping words to integers.

    Returns:
        A numpy array marking the words present in each message.
        Where the component (i,j) is the number of occurrences of the
        j-th vocabulary word in the i-th message.
    """
    # *** START CODE HERE ***
    #메세지 -> numpy array로 바꾸기
    #numpy array (vocabulary에 있는 단어가 등장 횟수를 담고 있음)
    #결과 배열의 각 행은 각 메시지에 해당해야 합니다 
    #각 열은 어휘의 단어 하나에 대응해야 합니다.
    #word dictionary를 이용해서 column 인덱스와 단어를 연결해라
    #dictionary에 없으면 단어를 무시해라
    mapNum = np.zeros((len(messages), len(word_dictionary)))

    for i in range(len(messages)):
        word = get_words(messages[i])
        for j in word:
            if j not in word_dictionary.keys():
                continue
            else:
                mapNum[i][word_dictionary[j]]+=1
    return mapNum
    #즉, mapNum은 각 문장에 dictionary에 있는 단어가 몇개 있는지를 알려주는것!
    # *** END CODE HERE ***


def fit_naive_bayes_model(matrix, labels):
    """Fit a naive bayes model.

    This function should fit a Naive Bayes model given a training matrix and labels.

    The function should return the state of that model.

    Feel free to use whatever datatype you wish for the state of the model.

    Args:
        matrix: A numpy array containing word counts for the training data
        labels: The binary (0 or 1) labels for that training data

    Returns: The trained model
    """

    # *** START CODE HERE ***
    n, d = matrix.shape
    #0은 Y=0일때 각 단어의 mle를 나타 내는 것.
    #1은 Y=1일때 각 단어의 mle를 나타 내는 것.
    #2는 Y=1의 mle를 나타 내는 것.
    theta = np.zeros((3, d))
    
    #Y=1일때의 mle 구하기

    #laplace smoothing
    denominator = d
    nominator = np.ones(d)
    for i in range(n):
        if(labels[i] == 1):
            for j in range(d):
                denominator += matrix[i][j]
    for i in range(d):
        for j in range(n):
            if(labels[j] == 1):
                nominator[i] += matrix[j][i]
    for i in range(d):
        theta[1][i] = nominator[i]/denominator

    #Y = 0일때의 mle 구하기

    #laplace smoothing
    denominator = d
    nominator = np.ones(d)

    for i in range(n):
        if(labels[i] == 0):
            for j in range(d):
                denominator += matrix[i][j]
    for i in range(d):
        for j in range(n):
            if(labels[j] == 0):
                nominator[i] += matrix[j][i]
    for i in range(d):
        theta[0][i] = nominator[i]/denominator

    #Y 자체의 mle 구하기
    for i in range(d):
        theta[2][i] = np.mean(labels)
    return theta    
    # *** END CODE HERE ***


def predict_from_naive_bayes_model(model, matrix):
    #우리가 구한 model은 p[xj = k|Y=1]이면, 이는 문장안에 k번째 단어가 스팸인 경우에 있을 확률이다.
    #우리는 p[y=1|x] = p[x|y=1]p[y=1]/p[x]를 구하고자 한다
    #이는 y가 1이거나 0일때만을 구하면 되니깐 분모를 삭제시키자.
    #분자를 보면 p[x|y=1] = p[k번째 단어가 문장에 있을 확률|문장이 스팸인 경우]**k번째 단어의 개수의 곱이다
    #이는 우리가 전에 구한 모델로 해결이 가능하다.
    """Use a Naive Bayes model to compute predictions for a target matrix.

    This function should be able to predict on the models that fit_naive_bayes_model
    outputs.

    Args:
        model: A trained model from fit_naive_bayes_model
        matrix: A numpy array containing word counts

    Returns: A numpy array containg the predictions from the model
    """
    # *** START CODE HERE ***
    n, d = matrix.shape
    ans = np.zeros(n)
    for i in range(n):
        isSpam = np.log(model[2][0])
        isNotSpam = np.log(1 - model[2][0])
        for j in range(d):
            if(matrix[i][j]):
                isSpam += matrix[i][j] * np.log(model[1][j]) 
                isNotSpam += matrix[i][j] * np.log(model[0][j])
        if(isSpam > isNotSpam):ans[i] = 1
        else: ans[i] = 0
    return ans
    # *** END CODE HERE ***


def get_top_five_naive_bayes_words(model, dictionary):
    """Compute the top five words that are most indicative of the spam (i.e positive) class.

    Ues the metric given in part-c as a measure of how indicative a word is.
    Return the words in sorted form, with the most indicative word first.

    Args:
        model: The Naive Bayes model returned from fit_naive_bayes_model
        dictionary: A mapping of word to integer ids

    Returns: A list of the top five most indicative words in sorted order with the most indicative first
    """
    # *** START CODE HERE ***
    indicativeToken = dict()
    for key, value in dictionary.items():
        indicativeToken[key] = np.log(model[1][value]/model[0][value])
    indicativeToken = dict(sorted(indicativeToken.items(), key=lambda x: x[1], reverse=True))
    return list(indicativeToken)[:5]
    # *** END CODE HERE ***


def compute_best_svm_radius(train_matrix, train_labels, val_matrix, val_labels, radius_to_consider):
    """Compute the optimal SVM radius using the provided training and evaluation datasets.

    You should only consider radius values within the radius_to_consider list.
    You should use accuracy as a metric for comparing the different radius values.

    Args:
        train_matrix: The word counts for the training data
        train_labels: The spma or not spam labels for the training data
        val_matrix: The word counts for the validation data
        val_labels: The spam or not spam labels for the validation data
        radius_to_consider: The radius values to consider

    Returns:
        The best radius which maximizes SVM accuracy.
    """
    # *** START CODE HERE ***
    ans = dict()
    for i in radius_to_consider:
        ans[i] = 0
        temp = svm.train_and_predict_svm(train_matrix, train_labels, val_matrix, i)
        for j in range(len(temp)):
            if(temp[j] == val_labels[j]):ans[i]+=1
    ans = dict(sorted(ans.items(), key=lambda x: x[1], reverse=True))
    return list(ans)[0]
    

    # *** END CODE HERE ***


def main():
    train_messages, train_labels = util.load_spam_dataset('spam_train.tsv')
    val_messages, val_labels = util.load_spam_dataset('spam_val.tsv')
    test_messages, test_labels = util.load_spam_dataset('spam_test.tsv')

    dictionary = create_dictionary(train_messages)

    print('Size of dictionary: ', len(dictionary))

    util.write_json('spam_dictionary', dictionary)

    train_matrix = transform_text(train_messages, dictionary)

    np.savetxt('spam_sample_train_matrix', train_matrix[:100,:])

    val_matrix = transform_text(val_messages, dictionary)
    test_matrix = transform_text(test_messages, dictionary)

    naive_bayes_model = fit_naive_bayes_model(train_matrix, train_labels)

    naive_bayes_predictions = predict_from_naive_bayes_model(naive_bayes_model, test_matrix)

    np.savetxt('spam_naive_bayes_predictions', naive_bayes_predictions)

    naive_bayes_accuracy = np.mean(naive_bayes_predictions == test_labels)

    print('Naive Bayes had an accuracy of {} on the testing set'.format(naive_bayes_accuracy))

    top_5_words = get_top_five_naive_bayes_words(naive_bayes_model, dictionary)

    print('The top 5 indicative words for Naive Bayes are: ', top_5_words)

    util.write_json('spam_top_indicative_words', top_5_words)

    optimal_radius = compute_best_svm_radius(train_matrix, train_labels, val_matrix, val_labels, [0.01, 0.1, 1, 10])

    util.write_json('spam_optimal_radius', optimal_radius)

    print('The optimal SVM radius was {}'.format(optimal_radius))

    svm_predictions = svm.train_and_predict_svm(train_matrix, train_labels, test_matrix, optimal_radius)

    svm_accuracy = np.mean(svm_predictions == test_labels)

    print('The SVM model had an accuracy of {} on the testing set'.format(svm_accuracy, optimal_radius))


if __name__ == "__main__":
    main()
