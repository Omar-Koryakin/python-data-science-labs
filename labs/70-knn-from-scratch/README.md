# Implement the KNN algorithm from scratch

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The distance and the nearest neighbours

Open lab.ipynb and run the first cell. Write distance_euclidean, which measures the distance from one test flower to every training flower, and nearest_neighbors, which sorts those distances and keeps the k smallest. Run the check cell under each function.

### 2. The vote and the whole algorithm

Write voting, which counts the labels of the nearest neighbours with Counter and returns the most common one, then knn_from_scratch, which calls the three steps for every test point and collects the predictions in a list.

### 3. Your turn: test your KNN

Run your KNN on the test flowers with k equal to 5 and measure the accuracy. Then try k equal to 1, 5, 25 and 61 and put the four accuracies in a dictionary. Run the check cells to see whether your numbers match.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
