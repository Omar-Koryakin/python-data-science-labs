# Compare the result with the Sklearn Library

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 15 to 25 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. Train scikit-learn's KNN

Open lab.ipynb and run the first cell. Create a KNeighborsClassifier with 5 neighbours, fit it on the normalised wine training data, predict the test wines and measure the accuracy with accuracy_score. Run the check cells.

### 2. Compare with your own KNN

Run the KNN from scratch that is already written in the first cell, with 5 neighbours, and ask NumPy with np.array_equal whether its predictions are exactly the same as the ones from scikit-learn. Then compare the two accuracies.

### 3. Your turn: other hyperparameters

The classifier has more settings than the number of neighbours. Train one with 7 neighbours and the Manhattan metric, and another with 7 neighbours and distance weights, and give the test accuracy of each. Run the check cells.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
