
## Linear backward model (stimulus reconstruction)

Mean accuracy over 16 subjects (SD across subjects), by decision window length.

|   window_s | Random windows (leaky)   | Leave one trial out   | Leave one story out   | Leave one subject out   |
|-----------:|:-------------------------|:----------------------|:----------------------|:------------------------|
|          1 | 58.6% (2.4%)             | 58.0% (2.6%)          | 56.9% (2.7%)          | 55.8% (1.9%)            |
|          2 | 61.1% (3.5%)             | 60.8% (3.5%)          | 59.4% (3.5%)          | 58.0% (2.4%)            |
|          5 | 67.1% (4.9%)             | 66.5% (5.2%)          | 64.2% (5.3%)          | 62.1% (3.7%)            |
|         10 | 72.7% (6.9%)             | 72.3% (6.4%)          | 69.4% (6.6%)          | 66.2% (4.3%)            |
|         20 | 79.4% (7.6%)             | 78.5% (7.5%)          | 74.6% (8.2%)          | 72.3% (6.1%)            |
|         30 | 82.7% (8.2%)             | 82.1% (8.1%)          | 79.1% (9.8%)          | 75.4% (7.8%)            |

## Small CNN (attended ear from EEG only)

Mean accuracy over 16 subjects (SD across subjects), by decision window length.

|   window_s | Random windows (leaky)   | Held out trials   | Leave one story out   | Leave one subject out   |
|-----------:|:-------------------------|:------------------|:----------------------|:------------------------|
|          1 | 75.1% (10.3%)            | 66.3% (15.8%)     | 51.2% (16.3%)         | 66.7% (10.4%)           |
|          2 |                          | 68.5% (17.4%)     | 51.3% (18.9%)         | 68.5% (11.9%)           |
|          5 |                          | 70.3% (19.0%)     | 51.2% (21.9%)         | 70.3% (13.4%)           |
|         10 |                          | 71.5% (19.6%)     | 51.4% (23.6%)         | 70.8% (14.4%)           |
|         20 |                          | 71.9% (19.7%)     | 50.8% (24.8%)         | 71.3% (15.2%)           |
|         30 |                          | 72.4% (19.9%)     | 51.6% (24.7%)         | 71.8% (15.5%)           |

Subjects above chance (p < 0.05, binomial) with the linear model, leave one story out:

* 1 s windows: 16 of 16
* 2 s windows: 16 of 16
* 5 s windows: 16 of 16
* 10 s windows: 16 of 16
* 20 s windows: 16 of 16
* 30 s windows: 16 of 16
