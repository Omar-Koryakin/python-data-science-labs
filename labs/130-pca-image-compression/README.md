# PCA - Image Compression

Practice lab from the course **[Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)** by Omar Koryakin.

- Time: about 20 to 30 minutes
- Open `lab.ipynb` in Jupyter (or VS Code), run the setup cell, then work through the tasks. Check cells tell you if your answer is right.
- Stuck? The worked answers are in `solution/`.

## Tasks

### 1. The SVD of the picture

Open lab.ipynb and run the first cell to see the small grey picture. Write my_svd, which subtracts the mean and calls np.linalg.svd, then look at the largest singular values. Run the check cells.

### 2. Rebuild the picture and count what you store

Write rebuild, which builds the picture again from its first k components, look at the result for 1, 5 and 20 components, then write compression_ratio to count the numbers you really store. Run the check cells.

### 3. Your turn: how much variance do you keep?

Write variance_kept from the singular values and use it for several values of k. Then find the smallest k that keeps at least 95 percent of the variance and work out its compression ratio. Run the check cells.

---
Want the full video lessons behind this lab? See the course: [Python for Data Science and Machine Learning from Scratch](https://www.udemy.com/course/python-and-data-science/?referralCode=96288778ED4409DAC96D)
