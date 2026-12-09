# Hyperparameter tuning using the cross-validation

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. One k, five folds

Open lab.ipynb and run the first cell. Loop over the five folds that KFold gives you, count the validation rows of each fold, then train a KNN with k equal to 3 on each training part and average the five validation accuracies.

### 2. Every k in the list

Put that fold loop inside a loop over the list of k values 1, 3, 5 up to 29 and keep the average validation accuracy of each k in a list called accuracy_k. Run the check cell to compare with the right numbers.

### 3. Your turn: the best k

Use np.argmax on accuracy_k to find the best k. Only then use the test set once: train a KNN with the best k on the whole training set and measure its accuracy on the test set.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
