# Hindi end-of-turn detection

## Objective

Predict whether a Hindi message is complete or incomplete, so a chatbot knows when to reply.

## Methodology

Tatoeba Hindi sentences; incomplete class made by cutting sentences at a random word; punctuation removed; classes matched by length; original and cut versions share a split. BoW and TF-IDF over words, word pairs and last word; Chi-square and Truncated SVD. Six ML models and a NumPy DNN.

## Feature comparison

| stopwords   | features   | reduction   | model   |   val_macro_f1 |
|:------------|:-----------|:------------|:--------|---------------:|
| kept        | bow        | none        | LR      |         0.8861 |
| kept        | bow        | none        | NB      |         0.8484 |
| kept        | bow        | none        | Tree    |         0.8286 |
| kept        | bow        | chi2        | LR      |         0.8788 |
| kept        | bow        | chi2        | NB      |         0.8437 |
| kept        | bow        | chi2        | Tree    |         0.8232 |
| kept        | bow        | svd         | LR      |         0.8077 |
| kept        | bow        | svd         | Tree    |         0.7722 |
| kept        | tfidf      | none        | LR      |         0.8685 |
| kept        | tfidf      | none        | NB      |         0.8347 |
| kept        | tfidf      | none        | Tree    |         0.8229 |
| kept        | tfidf      | chi2        | LR      |         0.8625 |
| kept        | tfidf      | chi2        | NB      |         0.8416 |
| kept        | tfidf      | chi2        | Tree    |         0.819  |
| kept        | tfidf      | svd         | LR      |         0.8071 |
| kept        | tfidf      | svd         | Tree    |         0.7645 |
| removed     | bow        | none        | LR      |         0.7044 |
| removed     | bow        | none        | NB      |         0.6814 |
| removed     | bow        | none        | Tree    |         0.5856 |
| removed     | bow        | chi2        | LR      |         0.6844 |
| removed     | bow        | chi2        | NB      |         0.6694 |
| removed     | bow        | chi2        | Tree    |         0.5853 |
| removed     | bow        | svd         | LR      |         0.6315 |
| removed     | bow        | svd         | Tree    |         0.6186 |
| removed     | tfidf      | none        | LR      |         0.7052 |
| removed     | tfidf      | none        | NB      |         0.6844 |
| removed     | tfidf      | none        | Tree    |         0.5689 |
| removed     | tfidf      | chi2        | LR      |         0.6773 |
| removed     | tfidf      | chi2        | NB      |         0.6697 |
| removed     | tfidf      | chi2        | Tree    |         0.5719 |
| removed     | tfidf      | svd         | LR      |         0.6238 |
| removed     | tfidf      | svd         | Tree    |         0.5997 |

## All models

| model                    | split     |   accuracy |   precision |   recall |   macro_f1 |   weighted_f1 |   roc_auc |   train_time |   inference_time |
|:-------------------------|:----------|-----------:|------------:|---------:|-----------:|--------------:|----------:|-------------:|-----------------:|
| KNN                      | test      |     0.8204 |      0.8222 |   0.8177 |     0.8204 |        0.8204 |    0.8986 |       0.1349 |           0.4607 |
| KNN                      | synthetic |     0.8734 |      0.9677 |   0.7692 |     0.8718 |        0.8719 |    0.9429 |       0.1349 |           0.018  |
| Decision Tree            | test      |     0.8478 |      0.8819 |   0.8031 |     0.8475 |        0.8475 |    0.9107 |       0.4681 |           0.0254 |
| Decision Tree            | synthetic |     0.8734 |      0.9677 |   0.7692 |     0.8718 |        0.8719 |    0.9173 |       0.4681 |           0.0019 |
| Random Forest            | test      |     0.8715 |      0.8826 |   0.8569 |     0.8714 |        0.8714 |    0.9333 |       2.261  |           0.0863 |
| Random Forest            | synthetic |     0.8481 |      0.9091 |   0.7692 |     0.8469 |        0.8471 |    0.9375 |       2.261  |           0.0289 |
| Naive Bayes              | test      |     0.8409 |      0.8562 |   0.8195 |     0.8409 |        0.8409 |    0.9131 |       0.1501 |           0.0209 |
| Naive Bayes              | synthetic |     0.9241 |      1      |   0.8462 |     0.9234 |        0.9235 |    0.975  |       0.1501 |           0.0013 |
| Logistic Regression      | test      |     0.8737 |      0.895  |   0.8469 |     0.8737 |        0.8737 |    0.941  |       0.2103 |           0.0194 |
| Logistic Regression      | synthetic |     0.8987 |      0.9697 |   0.8205 |     0.8979 |        0.898  |    0.9744 |       0.2103 |           0.0013 |
| SVM                      | test      |     0.8756 |      0.9008 |   0.8441 |     0.8754 |        0.8754 |    0.942  |       0.1841 |           0.0191 |
| SVM                      | synthetic |     0.9114 |      0.9706 |   0.8462 |     0.9109 |        0.911  |    0.9763 |       0.1841 |           0.0013 |
| DNN - Mini-Batch GD      | test      |     0.8674 |      0.8959 |   0.8314 |     0.8672 |        0.8672 |    0.9284 |      11.9288 |           0.0149 |
| DNN - Mini-Batch GD      | synthetic |     0.8861 |      0.9688 |   0.7949 |     0.8849 |        0.885  |    0.9744 |      11.9288 |           0.0008 |
| DNN - Momentum           | test      |     0.8696 |      0.9067 |   0.8241 |     0.8694 |        0.8694 |    0.928  |      10.7921 |           0.0088 |
| DNN - Momentum           | synthetic |     0.8734 |      0.9677 |   0.7692 |     0.8718 |        0.8719 |    0.9744 |      10.7921 |           0.0003 |
| DNN - RMSProp            | test      |     0.8573 |      0.8828 |   0.8241 |     0.8572 |        0.8572 |    0.9236 |       6.2071 |           0.0082 |
| DNN - RMSProp            | synthetic |     0.8861 |      0.9688 |   0.7949 |     0.8849 |        0.885  |    0.9827 |       6.2071 |           0.0005 |
| DNN - Adam               | test      |     0.8614 |      0.8906 |   0.8241 |     0.8612 |        0.8612 |    0.9258 |       7.0561 |           0.0056 |
| DNN - Adam               | synthetic |     0.8861 |      0.9688 |   0.7949 |     0.8849 |        0.885  |    0.9737 |       7.0561 |           0.0005 |
| DNN - Best configuration | test      |     0.8683 |      0.9    |   0.8286 |     0.8681 |        0.8681 |    0.9268 |       5.7471 |           0.0055 |
| DNN - Best configuration | synthetic |     0.8861 |      0.9688 |   0.7949 |     0.8849 |        0.885  |    0.9763 |       5.7471 |           0.0003 |

## Optimizers

| config    |   updates |     time |   epoch |   loss |    acc |   val_loss |   val_acc |   best_val_acc |   stability |
|:----------|----------:|---------:|--------:|-------:|-------:|-----------:|----------:|---------------:|------------:|
| bgd       |        20 |   2.3968 |      20 | 0.6918 | 0.5739 |     0.6918 |    0.5756 |         0.5756 |      0      |
| sgd       |    212120 | 159.007  |      20 | 0.2876 | 0.885  |     0.3677 |    0.8604 |         0.876  |      0.028  |
| minibatch |      6640 |   6.4364 |      20 | 0.2792 | 0.8936 |     0.3389 |    0.8738 |         0.8751 |      0.0784 |
| momentum  |      6640 |   7.0507 |      20 | 0.2515 | 0.8982 |     0.3229 |    0.8711 |         0.8764 |      0.0467 |
| rmsprop   |      6640 |   7.7005 |      20 | 0.2723 | 0.8932 |     0.3465 |    0.8693 |         0.8702 |      0.0044 |
| adam      |      6640 |   9.6014 |      20 | 0.1805 | 0.9229 |     0.4918 |    0.856  |         0.8693 |      0.0075 |

## Activations

| config     |   updates |    time |   epoch |   loss |    acc |   val_loss |   val_acc |   best_val_acc |   stability |
|:-----------|----------:|--------:|--------:|-------:|-------:|-----------:|----------:|---------------:|------------:|
| sigmoid    |      6640 | 10.0043 |      20 | 0.2576 | 0.8941 |     0.3575 |    0.8618 |         0.868  |      0.0484 |
| tanh       |      6640 | 10.1278 |      20 | 0.25   | 0.8974 |     0.3889 |    0.86   |         0.8653 |      0.0053 |
| relu       |      6640 |  9.9645 |      20 | 0.1805 | 0.9229 |     0.4918 |    0.856  |         0.8693 |      0.0075 |
| leaky_relu |      6640 | 10.301  |      20 | 0.1955 | 0.9175 |     0.4779 |    0.8542 |         0.8707 |      0.0082 |

## Regularization

| config         |   updates |     time |   epoch |   loss |    acc |   val_loss |   val_acc |   best_val_acc |   stability |
|:---------------|----------:|---------:|--------:|-------:|-------:|-----------:|----------:|---------------:|------------:|
| none           |     16600 | 116.431  |      50 | 0.1225 | 0.9433 |     0.8449 |    0.8462 |         0.8671 |      0.0146 |
| l1             |     16600 | 109.404  |      50 | 0.2186 | 0.907  |     0.3572 |    0.8693 |         0.8782 |      0.0046 |
| l2             |     16600 | 119.773  |      50 | 0.2009 | 0.9201 |     0.3357 |    0.8689 |         0.8756 |      0.0055 |
| dropout        |     16600 | 125.334  |      50 | 0.1395 | 0.9381 |     0.7387 |    0.8573 |         0.8693 |      0.0099 |
| early_stopping |      1992 |  12.2376 |       6 | 0.208  | 0.9137 |     0.3877 |    0.8671 |         0.8671 |      0.0079 |

## Observations

Write what the tables and plots show.

## Error analysis

Read results/errors.csv and explain the common mistakes.

## Limitations

Incomplete sentences are artificial. synthetic.csv is AI-written and small. No audio or pauses.

## Conclusion

Write your conclusion.