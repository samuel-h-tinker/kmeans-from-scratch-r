# K-Means from Scratch in R

I wrote the k-means clustering algorithm in base R and used it to split 200 store customers into groups by age, income and spending. I then checked it against R's built-in `kmeans()` and tested it on simulated data where I knew the right answer.

![Customer segments by annual income and spending score](kmeans_customer_segmentation_files/figure-gfm/segments-plot-1.png)

**[Read the full analysis](kmeans_customer_segmentation.md)**

## What I found

- **Six customer segments.** The clearest opportunity is a group of 35 customers who earn about $88k on average but have the lowest spending scores (17 out of 100).
- **My version matches R's.** At six clusters, my algorithm and `kmeans()` put all 200 customers in the same groups.
- **One random start is not enough.** A single run can get stuck in a poor solution, so I keep the best of 25.
- **K-means finds groups even when none exist.** On simulated data with no clusters it still returned as many as I asked for, so I check for a clear elbow before trusting the result.

## What I'd do next

- **Test scaling.** I left the variables in their original units, which gives age less influence than income and spending. I would rerun the analysis on standardized variables to see whether the segments change.
- **Use a better stability measure.** I compared cluster labels across random seeds, but labels can be renumbered without any customer changing groups. The adjusted Rand index ignores label numbers, so it would separate the two.

## Run it yourself

The data is a public practice dataset, and the client in the analysis is fictional. Download [Mall_Customers.csv](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python) into this folder, run the code below, then knit `kmeans_customer_segmentation.Rmd`. You need the `ggplot2`, `MASS` and `rmarkdown` packages.

```r
d = read.csv("Mall_Customers.csv")
names(d) = c("customer_id", "gender", "age", "annual_income", "spending_score")
write.csv(d, "impulse_galleria.csv", row.names = FALSE)
```

This project began as a final project for a statistical computing course at the University of Washington.
