Customer Segmentation with K-Means Built from Scratch in R
================
Samuel Tinker
December 2026

I wrote the k-means algorithm in base R and used it to split 200 store
customers into groups by age, income and spending. Each function is
built up in small steps, one case first and then the general version, so
the reasoning behind it is visible. I then compare my results to R’s
built-in `kmeans()` and test the algorithm on simulated data where I
know the right answer.

**Data source.** The data is the public [Mall Customer Segmentation
dataset](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
from Kaggle, with the columns renamed. It is a practice dataset, and the
client, a store called The Impulse Galleria, is fictional. This project
began as a final project for a statistical computing course at the
University of Washington.

# 1. Exploring the data

## Loading and inspecting

Before clustering, I check that the numeric variables were read as
numbers and look at the range and center of the three variables I plan
to cluster on.

``` r
impulse_galleria = read.csv("impulse_galleria.csv")

# check each column's type and the number of rows
str(impulse_galleria)
```

    ## 'data.frame':    200 obs. of  5 variables:
    ##  $ customer_id   : int  1 2 3 4 5 6 7 8 9 10 ...
    ##  $ gender        : chr  "Male" "Male" "Female" "Female" ...
    ##  $ age           : int  19 21 20 23 31 22 35 23 64 30 ...
    ##  $ annual_income : int  15 15 16 16 17 17 18 18 19 19 ...
    ##  $ spending_score: int  39 81 6 77 40 76 6 94 3 72 ...

``` r
# range and center of the three variables I will cluster on
summary(impulse_galleria[, c("age", "annual_income", "spending_score")])
```

    ##       age        annual_income    spending_score 
    ##  Min.   :18.00   Min.   : 15.00   Min.   : 1.00  
    ##  1st Qu.:28.75   1st Qu.: 41.50   1st Qu.:34.75  
    ##  Median :36.00   Median : 61.50   Median :50.00  
    ##  Mean   :38.85   Mean   : 60.56   Mean   :50.20  
    ##  3rd Qu.:49.00   3rd Qu.: 78.00   3rd Qu.:73.00  
    ##  Max.   :70.00   Max.   :137.00   Max.   :99.00

The data set has 200 customers and 5 variables.

- `customer_id`: integer label from 1 to 200, unique to each customer.
  It is an ID, so I do not cluster on it.
- `gender`: categorical, Male or Female. I do not cluster on it, but I
  use it later to describe the groups.
- `age`: quantitative, in years, ranging from 18 to 70 (median 36).
  Clustering variable.
- `annual_income`: quantitative, in thousands of dollars, ranging from
  15 to 137 (median 61.5). Clustering variable.
- `spending_score`: quantitative score from 1 to 100 that rates how much
  a customer spends; the data run from 1 to 99 (median 50). Clustering
  variable.

The three clustering variables are on different scales. Income spans
about 122 units and spending score about 98, while age spans only 52.
Because k-means measures Euclidean distance, a variable with a wider
range has more pull on the clusters, so income and spending score will
matter more than age. I leave them unscaled so the centers stay in units
the client can read, and because income and spending matter most for her
campaigns.

## Plotting every pair of variables

To look for groups before running anything, I plot every pair of the
three clustering variables. Groups of customers should show up as
separate clouds of points.

### Age vs. annual income

``` r
ggplot(impulse_galleria, aes(x = age, y = annual_income)) +
  geom_point() +
  labs(title = "Age vs. Annual Income",
       x = "Age (years)",
       y = "Annual income (thousands of $)") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-2-1.png)<!-- -->

**Interpretation:** The points form one large cloud with no clear trend
or separate groups. Incomes vary widely at nearly every age, so age and
income do not seem related.

### Age vs. spending score

``` r
ggplot(impulse_galleria, aes(x = age, y = spending_score)) +
  geom_point() +
  labs(title = "Age vs. Spending Score",
       x = "Age (years)",
       y = "Spending score (1-100)") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-3-1.png)<!-- -->

**Interpretation:** Spending scores above 60 appear only among younger
customers, roughly 40 and under, while customers over 40 are spread from
about 3 to 60. To confirm this split, I find the highest spending score
in each age range.

``` r
# highest spending score among customers over 40
max(impulse_galleria$spending_score[impulse_galleria$age > 40])
```

    ## [1] 60

``` r
# highest spending score among customers 40 and under
max(impulse_galleria$spending_score[impulse_galleria$age <= 40])
```

    ## [1] 99

No customer over 40 has a spending score above 60, while customers 40
and under reach 99. So the store’s highest spenders are all younger
customers, but younger customers also appear at every lower spending
level.

### Annual income vs. spending score

``` r
ggplot(impulse_galleria, aes(x = annual_income, y = spending_score)) +
  geom_point() +
  labs(title = "Annual Income vs. Spending Score",
       x = "Annual income (thousands of $)",
       y = "Spending score (1-100)") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-5-1.png)<!-- -->

**Interpretation:** This plot has the clearest groups of the three.
There is a dense middle cloud of customers with incomes of about
\$40k-\$70k and spending scores of about 40-60, and four smaller clouds
in the corners around it: low income with low spending, low income with
high spending, high income with low spending, and high income with high
spending. Income and spending are not correlated overall, but together
they separate the customers into distinct groups.

## Prediction

Based on the income vs. spending plot, I expect about five customer
groups:

1.  **Budget-conscious:** low income, low spending.
2.  **Impulse buyers:** low income, high spending.
3.  **Average shoppers:** middle income, middle spending (the largest
    group).
4.  **Careful earners:** high income, low spending.
5.  **Big spenders:** high income, high spending.

The algorithm will cluster on all three variables at once, so age could
change this picture. From the age vs. spending plot, the two
high-spending groups should be mostly younger customers. The other two
plots show that middle incomes and middle spending scores both occur at
nearly every age, so the middle group probably mixes young and old
customers. Age might split it into a younger and an older group, which
would give six groups instead of five. Because income and spending have
wider ranges than age, I still expect them to drive most of the
clustering.

# 2. Choosing starting centers

k-means needs a starting guess for each group’s center. I put the three
clustering variables in a numeric matrix `X`, then pick $k = 3$
different customers at random. Their values become the three starting
centers.

``` r
# keep only the three clustering variables, as a numeric matrix X
X = as.matrix(impulse_galleria[, c("age", "annual_income", "spending_score")])

set.seed(302)
k = 3
start_rows = sample(1:nrow(X), k)  # 3 distinct random customers
centroids = X[start_rows, ]        # their values are the starting centers

start_rows
```

    ## [1] 131  58 199

``` r
centroids
```

    ##      age annual_income spending_score
    ## [1,]  47            71              9
    ## [2,]  69            44             46
    ## [3,]  32           137             18

The three starting centers are customers 131, 58 and 199: a 47-year-old
earning \$71k with a spending score of 9, a 69-year-old earning \$44k
with a score of 46, and a 32-year-old earning \$137k with a score of 18.
These are just starting guesses. Sections 3-5 move them toward the real
middle of each group.

# 3. Assigning each customer to the nearest center

Each customer joins the group whose center is nearest. I measure
“nearest” with the squared Euclidean distance between customer $x_i$ and
center $\mu_j$, the sum of the squared gaps in age, income and spending
score:

$$d^2(x_i, \mu_j) = \sum_{m=1}^{3} (x_{im} - \mu_{jm})^2$$

I skip the square root because it does not change which center is
closest. I build this in four small steps on the starting centers from
Section 2, checking each one, and then combine the steps into a single
function.

### Step 1: One customer, one center

I start with the smallest case, customer 1 and center 1. Subtracting
them gives three gaps, which I square and add into one squared distance.

``` r
customer1 = X[1, ]
customer1
```

    ##            age  annual_income spending_score 
    ##             19             15             39

``` r
centroid1 = centroids[1, ]
centroid1
```

    ##            age  annual_income spending_score 
    ##             47             71              9

``` r
# squared Euclidean distance between them
sum((customer1 - centroid1)^2)
```

    ## [1] 4820

### Step 2: Every customer, one center

Next I get all 200 customers’ distances to center 1 at once, instead of
repeating Step 1 for each customer. Subtracting a single number from a
column subtracts it from every customer’s value, so I can work one
variable at a time and add the three squared gaps.

``` r
# squared gap between every customer and center 1, one variable at a time
age_distance = (X[, 1] - centroids[1, 1])^2
income_distance = (X[, 2] - centroids[1, 2])^2
spending_distance = (X[, 3] - centroids[1, 3])^2

d1 = age_distance + income_distance + spending_distance
length(d1)  # should be 200, one distance per customer
```

    ## [1] 200

### Step 3: Every customer, every center

Repeating Step 2 for centers 2 and 3 gives `d2` and `d3`. Placing the
three vectors side by side makes a $200 \times 3$ table in which row $i$
holds customer $i$’s squared distance to each center. Writing nearly the
same line once per center works for three centers, but it would not work
for other values of $k$. Step 5 fixes that.

``` r
d2 = (X[, 1] - centroids[2, 1])^2 + (X[, 2] - centroids[2, 2])^2 +
  (X[, 3] - centroids[2, 3])^2
d3 = (X[, 1] - centroids[3, 1])^2 + (X[, 2] - centroids[3, 2])^2 +
  (X[, 3] - centroids[3, 3])^2

d_matrix = cbind(d1, d2, d3)
dim(d_matrix)  # should be 200 by 3
```

    ## [1] 200   3

``` r
head(d_matrix)
```

    ##        d1   d2    d3
    ## [1,] 4820 3390 15494
    ## [2,] 8996 4370 18974
    ## [3,] 3763 4785 14929
    ## [4,] 8225 3861 18203
    ## [5,] 4133 2209 14885
    ## [6,] 8030 3838 17864

### Step 4: Picking the nearest center

The columns of `d_matrix` are in the same order as the centers, so the
position of the smallest value in a row (1, 2 or 3) is the number of
that customer’s nearest center.

``` r
closest = apply(d_matrix, 1, which.min)

length(closest)  # should be 200, one label per customer
```

    ## [1] 200

``` r
head(closest)
```

    ## [1] 2 2 1 2 2 2

### Step 5: Generalizing into a function

Steps 1-4 work, but they are written for exactly 3 centers and 3
variables. Later sections need other values of $k$ and data with 2
variables, so I combine the steps into one function. The trick is
`t(X)`, which turns each customer into a column. Subtracting a center
then lines up each of the center’s values with the matching variable for
every customer, however many variables there are.

``` r
### Finds the nearest center for every point
### IN:  X: numeric matrix of points (n rows = points, p columns = variables)
###      centroids: numeric matrix of centers (k rows = centers, p columns)
### OUT: integer vector of length n: the row of centroids nearest each point
assign_clusters = function(X, centroids) {
  # 1. distance table (n x k): column j holds every point's squared
  #    distance to center j
  dists = sapply(1:nrow(centroids), function(j) {
    colSums((t(X) - centroids[j, ])^2)
  })
  # 2. nearest center for each point: position of the smallest distance
  apply(dists, 1, which.min)
}

cluster = assign_clusters(X, centroids)
all(cluster == closest)  # TRUE if the function agrees with Step 4
```

    ## [1] TRUE

``` r
table(cluster)           # number of customers in each cluster
```

    ## cluster
    ##   1   2   3 
    ##  53 135  12

# 4. Moving the centers

Now that every customer has a group, each center moves to the middle of
its group. As in Section 3, I work this out for one cluster and one
variable, extend it to every variable and every cluster, and then wrap
it in a function.

### Step 1: One variable, one cluster

`cluster == 1` is TRUE for each customer in cluster 1 and FALSE
otherwise, so using it to pick rows of `X` keeps only cluster 1’s 53
customers.

``` r
c1_rows = X[cluster == 1, ]
mean(c1_rows[, 1])  # average age in cluster 1
```

    ## [1] 37.4717

### Step 2: Every variable, one cluster

I already knew that `colSums()` adds up every column of a matrix, so I
looked for a version that averages and found `colMeans()`.

``` r
colMeans(c1_rows)
```

    ##            age  annual_income spending_score 
    ##        37.4717        70.4717        23.9434

### Step 3: Every variable, every cluster

`sapply()` repeats Step 2 for each cluster, but it returns one column
per cluster. My centers are stored one per row, so I transpose the
result.

``` r
mean_matrix = sapply(1:k, function(j) colMeans(X[cluster == j, ]))
new_centroids = t(mean_matrix)
new_centroids
```

    ##           age annual_income spending_score
    ## [1,] 37.47170      70.47170       23.94340
    ## [2,] 39.71852      51.66667       60.21481
    ## [3,] 35.16667     116.83333       53.50000

### Step 4: Generalizing into a function

`update_centroids()` packages Step 3 so it works for any number of
clusters. The one addition is `drop = FALSE`. When a cluster has only
one customer, `X[cluster == j, ]` turns that single row into a plain
vector, and `colMeans()` fails because it needs a matrix. `drop = FALSE`
keeps it as a one-row matrix.

``` r
### Moves each center to the mean of the points assigned to it
### IN:  X: numeric matrix of points (n rows = points, p columns = variables)
###      cluster: vector of length n; element i is the center (1 to k)
###               assigned to point i
###      k: number of clusters
### OUT: numeric matrix of updated centers (k rows, p columns); row j is
###      the column means of the points assigned to center j
update_centroids = function(X, cluster, k) {
  mean_matrix = sapply(1:k, function(j) {
    colMeans(X[cluster == j, , drop = FALSE])
  })
  t(mean_matrix)  # one row per center
}

# TRUE if the function agrees with Step 3
all(update_centroids(X, cluster, k) == new_centroids)
```

    ## [1] TRUE

# 5. Repeating until the centers settle

### Step 1: One round by hand

With both functions written, one round of k-means is two lines: assign
customers to the most recent centers, then move the centers. I run one
round by hand to see what changes.

``` r
cluster2 = assign_clusters(X, new_centroids)
sum(cluster != cluster2)  # number of customers who changed cluster
```

    ## [1] 25

``` r
centroids2 = update_centroids(X, cluster2, k)
new_centroids
```

    ##           age annual_income spending_score
    ## [1,] 37.47170      70.47170       23.94340
    ## [2,] 39.71852      51.66667       60.21481
    ## [3,] 35.16667     116.83333       53.50000

``` r
centroids2
```

    ##           age annual_income spending_score
    ## [1,] 41.25455      66.10909       19.36364
    ## [2,] 38.58730      51.22222       60.88095
    ## [3,] 33.63158     106.42105       68.63158

25 customers changed cluster, and all three centers moved.

### Step 2: A stopping condition

The loop should stop when the centers don’t move. I can compare old and
new centers entry by entry with `==`, then use `all()` to get one answer
for the whole matrix.

``` r
centroids2 == new_centroids
```

    ##        age annual_income spending_score
    ## [1,] FALSE         FALSE          FALSE
    ## [2,] FALSE         FALSE          FALSE
    ## [3,] FALSE         FALSE          FALSE

``` r
all(centroids2 == new_centroids)     # FALSE: the centers moved in this round
```

    ## [1] FALSE

``` r
all(new_centroids == new_centroids)  # TRUE: what the test returns once nothing moves
```

    ## [1] TRUE

### Step 3: The loop

I don’t know in advance how many rounds this will take, so I use
`repeat`, which runs until it reaches `break`. I chose it over `while`
because the stopping test needs the new centers, which only exist
partway through a round. If the new centers all equal the current ones,
no later round can change anything, so the algorithm has settled.

``` r
current = centroids  # start from the Section 2 starting centers
rounds = 0

repeat {
  rounds = rounds + 1
  # 1. assign every customer to the nearest current center
  new_cluster = assign_clusters(X, current)
  # 2. compute the new centers from those labels
  new_centroids = update_centroids(X, new_cluster, k)
  # 3. stop if no center moved
  if (all(new_centroids == current)) break
  # 4. otherwise the new centers become the current ones
  current = new_centroids
}

rounds
```

    ## [1] 8

``` r
current
```

    ##           age annual_income spending_score
    ## [1,] 40.39474      87.00000       18.63158
    ## [2,] 40.32520      44.15447       49.82927
    ## [3,] 32.69231      86.53846       82.12821

``` r
table(new_cluster)
```

    ## new_cluster
    ##   1   2   3 
    ##  38 123  39

The centers settled after 8 rounds: 7 rounds moved them, and the 8th
confirmed that nothing changed. The three final groups are:

- **Cluster 1 (38 customers):** high income (about \$87k), low spending
  score (19), average age 40.
- **Cluster 2 (123 customers):** lower income (about \$44k), middle
  spending score (50), average age 40.
- **Cluster 3 (39 customers):** high income (about \$87k), high spending
  score (82), average age 33.

Income and spending do most of the separating. Clusters 1 and 2 have
almost the same average age (40.4 and 40.3), and clusters 1 and 3 have
almost the same income and differ mainly in spending. Cluster 2 holds
62% of the customers, and its spending scores run from 3 to 99, so its
average of 50 hides very different shoppers. That suggests three
clusters are too few.

### Step 4: The full algorithm in one function

`my_kmeans()` combines Sections 2-4 and the loop from Step 3. Two
choices are worth explaining:

- `set.seed()` stays outside the function, so each later section can
  choose its own seed.
- If a cluster ends up empty, its mean would be `NaN` and the stopping
  test would crash. When that happens, the function draws new starting
  centers and begins again.

``` r
### Runs k-means from k random starting points until the centers stop moving
### IN:  X: numeric matrix of points (n rows = points, p columns = variables)
###      k: number of clusters
### OUT: list with three elements:
###      centroids: k x p matrix of final centers, one row per cluster
###      cluster: length-n vector of final labels (1 to k), one per point
###      iterations: number of assign-and-update rounds run
my_kmeans = function(X, k) {
  # start from k random points; drop = FALSE keeps a matrix when k = 1
  current = X[sample(1:nrow(X), k), , drop = FALSE]
  rounds = 0

  repeat {
    rounds = rounds + 1
    # 1. assign every point to the nearest current center
    new_cluster = assign_clusters(X, current)
    # if a cluster came out empty, start over from new random centers
    if (length(unique(new_cluster)) < k) {
      current = X[sample(1:nrow(X), k), , drop = FALSE]
      rounds = 0
      next
    }
    # 2. compute the new centers from those labels
    new_centroids = update_centroids(X, new_cluster, k)
    # 3. stop if no center moved
    if (all(new_centroids == current)) break
    # 4. otherwise the new centers become the current ones
    current = new_centroids
  }

  list(centroids = current, cluster = new_cluster, iterations = rounds)
}

# same seed as Section 2, so this should match Step 3 (8 rounds, sizes 38/123/39)
set.seed(302)
fit = my_kmeans(X, 3)
fit$iterations
```

    ## [1] 8

``` r
fit$centroids
```

    ##           age annual_income spending_score
    ## [1,] 40.39474      87.00000       18.63158
    ## [2,] 40.32520      44.15447       49.82927
    ## [3,] 32.69231      86.53846       82.12821

``` r
table(fit$cluster)
```

    ## 
    ##   1   2   3 
    ##  38 123  39

# 6. Measuring error for each k

To compare values of $k$, I need a measure of how tight the clusters
are. I use the within-cluster sum of squares (WSS), the total squared
distance from each customer to the center of their own cluster.

### Step 1: WSS for one fit

`fit$centroids[fit$cluster, ]` repeats each center once per customer in
its cluster, giving a $200 \times 3$ matrix whose row $i$ is customer
$i$’s own center. That lets me subtract the whole matrix at once.

``` r
### Within-cluster sum of squares (WSS) for a k-means fit
### IN:  X: numeric matrix of points (n rows = points, p columns = variables)
###      fit: list returned by my_kmeans() (uses $centroids and $cluster)
### OUT: one number: the total squared distance from each point to the
###      center of its own cluster
wss = function(X, fit) {
  sum((X - fit$centroids[fit$cluster, ])^2)
}

wss(X, fit)              # k = 3
```

    ## [1] 143342.8

``` r
set.seed(302)
wss(X, my_kmeans(X, 1))  # k = 1, the data's total spread
```

    ## [1] 308812.8

### Step 2: WSS for k = 1 to 10

``` r
K = 10
set.seed(302)
wss_values = sapply(1:K, function(k) wss(X, my_kmeans(X, k)))
wss_values
```

    ##  [1] 308812.78 221087.20 143342.75 104374.16 102847.26  58302.41  51527.74
    ##  [8]  48858.83  49618.96  47680.26

Something is wrong here. WSS rises from k = 8 to k = 9, which can’t
happen if every k has its best clustering, because the best fit with an
extra center is never worse. k-means only lowers WSS from wherever it
starts, so a poor set of starting centers can leave it stuck in a local
minimum.

### Step 3: Best of several starts

To fix this, `best_kmeans()` runs `my_kmeans()` from 25 different random
starts and returns the fit with the lowest WSS. I save the best fit for
every k in `best_fits`, so Section 8 can use the chosen clustering
directly.

``` r
### Runs k-means from several random starts and keeps the best fit
### IN:  X: numeric matrix of points (n rows = points, p columns = variables)
###      k: number of clusters
###      n_starts: number of random starts to try
### OUT: the my_kmeans() list (centroids, cluster, iterations) with lowest WSS
best_kmeans = function(X, k, n_starts = 25) {
  fits = lapply(1:n_starts, function(s) my_kmeans(X, k))
  fit_wss = sapply(fits, function(f) wss(X, f))
  fits[[which.min(fit_wss)]]
}

set.seed(302)
best_fits = lapply(1:K, function(k) best_kmeans(X, k))  # best fit for each k
wss_values = sapply(best_fits, function(f) wss(X, f))   # and its WSS

data.frame(k = 1:K, WSS = round(wss_values, 1))
```

    ##     k      WSS
    ## 1   1 308812.8
    ## 2   2 212840.2
    ## 3   3 143342.8
    ## 4   4 104366.2
    ## 5   5  75363.7
    ## 6   6  58300.4
    ## 7   7  51084.5
    ## 8   8  44344.3
    ## 9   9  40608.1
    ## 10 10  37718.0

WSS now falls at every step, from 308,812.8 at k = 1 to 37,718.0 at k =
10. The single start had been stuck most badly at k = 5, where it gave
102,847 and the best of 25 starts gives 75,364.

The lowest WSS can’t choose k for me, because it always picks the
largest k tested. With 200 centers every customer would be their own
center and WSS would be 0. Section 7 looks for the k where adding
another cluster stops helping much.

### Step 4: Checking my results against R’s `kmeans()`

Before relying on these fits, I compare them to R’s built-in `kmeans()`,
also with 25 random starts. The built-in version uses a different
algorithm (Hartigan-Wong), so agreement is not automatic.

``` r
set.seed(302)
builtin_fits = lapply(1:K, function(k) kmeans(X, centers = k, nstart = 25))
builtin_wss = sapply(builtin_fits, function(f) f$tot.withinss)

# percent_above: how far my WSS is above the built-in version's
data.frame(k = 1:K,
           my_wss = round(wss_values, 1),
           builtin_wss = round(builtin_wss, 1),
           percent_above = round(100 * (wss_values / builtin_wss - 1), 2))
```

    ##     k   my_wss builtin_wss percent_above
    ## 1   1 308812.8    308812.8          0.00
    ## 2   2 212840.2    212840.2          0.00
    ## 3   3 143342.8    143342.8          0.00
    ## 4   4 104366.2    104366.2          0.00
    ## 5   5  75363.7     75350.8          0.02
    ## 6   6  58300.4     58300.4          0.00
    ## 7   7  51084.5     51082.5          0.00
    ## 8   8  44344.3     44307.9          0.08
    ## 9   9  40608.1     40568.0          0.10
    ## 10 10  37718.0     37344.0          1.00

My WSS equals the built-in version’s for k = 1 to 4 and for k = 6. It is
within about 0.1% at k = 5, 7, 8 and 9, and 1% higher at k = 10. Where
mine is higher, my 25 starts did not reach the best clustering, which
gets harder to find as k grows. The gaps are too small to change the
shape of the curve I use in Section 7.

Similar WSS does not prove that the customers were grouped the same way,
so I also cross-tabulate the labels at k = 6, the value I choose in
Section 7. Cluster numbers are arbitrary, so I am not looking for
matching numbers. If the groupings agree, each row and each column has
exactly one nonzero count.

``` r
table(mine = best_fits[[6]]$cluster, builtin = builtin_fits[[6]]$cluster)
```

    ##     builtin
    ## mine  1  2  3  4  5  6
    ##    1  0  0  0  0  0 22
    ##    2 21  0  0  0  0  0
    ##    3  0  0  0  0 45  0
    ##    4  0 39  0  0  0  0
    ##    5  0  0  0 38  0  0
    ##    6  0  0 35  0  0  0

Every row and column has exactly one nonzero count, so both versions put
all 200 customers into the same six groups.

# 7. Choosing k with the elbow

At what k does WSS stop falling steeply? I subtract each WSS from the
one before it, which gives the drop from adding one more cluster.

``` r
# WSS for k = 1 to 9 minus WSS for k = 2 to 10
drops = wss_values[1:9] - wss_values[2:10]
names(drops) = paste0("k=", 2:10)  # label each drop with the new k
drops
```

    ##       k=2       k=3       k=4       k=5       k=6       k=7       k=8       k=9 
    ## 95972.610 69497.418 38976.600 29002.403 17063.305  7215.937  6740.226  3736.139 
    ##      k=10 
    ##  2890.168

Going from 5 to 6 clusters still lowers WSS by 17,063, but going from 6
to 7 lowers it by only 7,216, less than half as much, and every drop
after that stays small (6,740, 3,736 and 2,890). The 6 to 7 and 7 to 8
drops are nearly the same size, so a 7th cluster adds about as little as
an 8th. The last large drop leads to k = 6.

``` r
elbow = data.frame(k = 1:10, wss = wss_values)
ggplot(elbow, aes(x = k, y = wss)) +
  geom_point() +
  geom_line() +
  geom_vline(xintercept = 6, linetype = "dashed") +
  labs(title = "WSS for k = 1 to 10",
       x = "Number of clusters (k)",
       y = "Within-cluster sum of squares") +
  scale_x_continuous(breaks = 1:10) +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-26-1.png)<!-- -->

**Interpretation:** WSS falls steeply at first and flattens after k = 6,
marked by the dashed line. I choose k = 6, so the client should plan for
six customer segments. Six is also the number I predicted if age split
the middle group in two.

# 8. Describing the segments

``` r
# size and center of each cluster, used to name the groups
table(best_fits[[6]]$cluster)
```

    ## 
    ##  1  2  3  4  5  6 
    ## 22 21 45 39 38 35

``` r
round(best_fits[[6]]$centroids, 1)
```

    ##       age annual_income spending_score
    ## [1,] 25.3          25.7           79.4
    ## [2,] 44.1          25.1           19.5
    ## [3,] 56.2          53.4           49.1
    ## [4,] 32.7          86.5           82.1
    ## [5,] 27.0          56.7           49.1
    ## [6,] 41.7          88.2           17.3

## Naming the clusters

I name each cluster using its average age, income and spending score.

- **Group 1, Young splurgers (22 customers):** young, at 25.3 on
  average, with low income (\$25.7k) but high spending (79.4).
- **Group 2, Poor (21 customers):** the same low income (\$25.1k) but
  low spending (19.5).
- **Group 3, Older middlers (45 customers):** the oldest group, with an
  average age of 56.2, in the middle on income (\$53.4k) and spending
  (49.1).
- **Group 4, Peak spenders (39 customers):** average age 32.7, with high
  income (\$86.5k) and the highest spending (82.1).
- **Group 5, Young middlers (38 customers):** similar to Group 3 on
  income (\$56.7k) and spending (49.1), but with an average age of only
  27.0.
- **Group 6, Scrooges (35 customers):** about the same income as Group 4
  (\$88.2k) but the lowest spending (17.3).

I leave age out of the names for Groups 2 and 6 because both include
customers from 19 to at least 59.

``` r
# replace each cluster number with its name
impulse_galleria$cluster = factor(best_fits[[6]]$cluster, levels = 1:6,
                                  labels = c("Young splurgers", "Poor",
                                             "Older middlers", "Peak spenders",
                                             "Young middlers", "Scrooges"))
head(impulse_galleria)
```

    ##   customer_id gender age annual_income spending_score         cluster
    ## 1           1   Male  19            15             39            Poor
    ## 2           2   Male  21            15             81 Young splurgers
    ## 3           3 Female  20            16              6            Poor
    ## 4           4 Female  23            16             77 Young splurgers
    ## 5           5 Female  31            17             40            Poor
    ## 6           6 Female  22            17             76 Young splurgers

## Plotting the clusters

### Annual income vs. spending score

``` r
ggplot(impulse_galleria,
       aes(x = annual_income, y = spending_score, color = cluster)) +
  geom_point(alpha = 0.8, size = 2) +
  labs(title = "Annual Income vs. Spending Score by Cluster",
       x = "Annual income (thousands of $)",
       y = "Spending score (1-100)",
       color = "Cluster") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/segments-plot-1.png)<!-- -->

**Interpretation:** Four clusters sit in the corners. For example, the
Scrooges and Peak spenders both earn about \$70k or more, but every
Scrooge scores below 40 and every Peak spender scores above 60. The
Older and Young middlers overlap in the center, so income and spending
do not separate them. The next plot shows that age does.

### Age

``` r
ggplot(impulse_galleria, aes(x = cluster, y = age, color = cluster)) +
  geom_boxplot(show.legend = FALSE) +
  labs(title = "Age by Cluster",
       x = "Cluster",
       y = "Age (years)") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-29-1.png)<!-- -->

**Interpretation:** The middlers are two groups because of age: the
Young middlers are 18 to 40, while the Older middlers are 43 to 70, with
no overlap. Both high-spending groups are young, since the Young
splurgers (18 to 35) and Peak spenders (27 to 40) have no one over 40.
The Poor (19 to 67) and the Scrooges (19 to 59) cover almost every age,
so low spending is not tied to one age group. For the client, this means
age can help target the big spenders and the middlers, but not the low
spenders.

### Gender

``` r
ggplot(impulse_galleria, aes(x = cluster, fill = gender)) +
  # position = "fill" makes every bar the same height, so clusters of different
  # sizes can be compared by share instead of count
  geom_bar(position = "fill") +
  labs(title = "Gender Share by Cluster",
       x = "Cluster",
       y = "Share of customers",
       fill = "Gender") +
  theme_bw() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))  # avoid label overlap
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-30-1.png)<!-- -->

**Interpretation:** Most clusters are close to the store overall, which
is 56% female. The Scrooges have the largest share of men (57%, or 20 of
35), and the Young middlers have the largest share of women (66%, or 25
of 38). With groups this small, those gaps are only a few customers, so
I would not build a campaign around gender.

## Recommendations for the client

The two high-spending groups are both young but differ in income. The
Young splurgers (22 customers, ages 18 to 35) average \$25.7k, while the
Peak spenders (39 customers, ages 27 to 40) average \$86.5k. Both are
already good customers, so the client could focus on keeping them.

The two middle groups have nearly the same income and spending, and
differ by age. The Older middlers (45 customers) are 43 to 70, and the
Young middlers (38 customers) are 18 to 40, so the client could use
different campaigns for each.

The two low-spending groups include customers of almost every age, and
differ by income. The Poor (21 customers) average \$25.1k, so they could
respond best to discounts. The Scrooges (35 customers) average \$88.2k,
about as much as the Peak spenders, but have an average spending score
of 17.3 instead of 82.1. They could be the client’s biggest opportunity,
because they have money that they are not spending at this store.

# 9. Testing the algorithm on simulated data

With real customers I can’t know the true groups. To see how the
algorithm behaves when I do know them, I simulate three data sets of 200
points with two variables each: one with three clear clusters, one with
three weak clusters, and one with no clusters.

## Generating the data

``` r
set.seed(302)

# clear: three groups with centers about 10 apart
clear = rbind(MASS::mvrnorm(n = 67, mu = c(0, 0), Sigma = diag(2)),
              MASS::mvrnorm(n = 67, mu = c(10, 0), Sigma = diag(2)),
              MASS::mvrnorm(n = 66, mu = c(5, 9), Sigma = diag(2)))

# weak: three groups with centers about 5 apart and three times the variance
weak_variance = matrix(c(3, 0, 0, 3), nrow = 2)
weak = rbind(MASS::mvrnorm(n = 67, mu = c(0, 0), Sigma = weak_variance),
             MASS::mvrnorm(n = 67, mu = c(5, 0), Sigma = weak_variance),
             MASS::mvrnorm(n = 66, mu = c(2, 4), Sigma = weak_variance))

# none: a single group, so there is nothing to find
none = MASS::mvrnorm(n = 200, mu = c(5, 5), Sigma = diag(2))

# true group of each point in clear and weak, in the order they were stacked
true_group = factor(rep(1:3, times = c(67, 67, 66)))
```

### Clear groups

``` r
clear_df = data.frame(x1 = clear[, 1], x2 = clear[, 2], group = true_group)
ggplot(clear_df, aes(x = x1, y = x2, color = group)) +
  geom_point() +
  labs(title = "Clearly Clustered Data", x = "Variable 1", y = "Variable 2",
       color = "True group") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-32-1.png)<!-- -->

**Interpretation:** The points form three tight groups with empty space
between them, so even without an algorithm this data could be grouped by
hand. If my algorithm works, it should find these three groups.

### Weak groups

``` r
weak_df = data.frame(x1 = weak[, 1], x2 = weak[, 2], group = true_group)
ggplot(weak_df, aes(x = x1, y = x2, color = group)) +
  geom_point() +
  labs(title = "Weakly Clustered Data", x = "Variable 1", y = "Variable 2",
       color = "True group") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-33-1.png)<!-- -->

**Interpretation:** The three centers are about 5 apart, but the
variance is large enough that the groups overlap where they meet. Each
color still has its own region, but without the colors it would be hard
to tell that there are three groups.

### No groups

``` r
# there are no true groups here, so these labels are random, for comparison only
none_df = data.frame(x1 = none[, 1], x2 = none[, 2], group = true_group)
ggplot(none_df, aes(x = x1, y = x2, color = group)) +
  geom_point() +
  labs(title = "Data with No Clusters", x = "Variable 1", y = "Variable 2",
       color = "Random label") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-34-1.png)<!-- -->

**Interpretation:** All 200 points come from one distribution, so there
are no true groups. The colors are random labels, added for comparison
with the first two plots, and they mix completely instead of separating.
The points form one cloud centered near (5, 5) with no gaps, so any
clusters k-means finds here are not real.

## Does the elbow find the right k?

I repeat the elbow method from Sections 6 and 7 on each data set.

``` r
### Best WSS for each k from 1 to 10
### IN:  data: numeric matrix of points
### OUT: vector of 10 WSS values
wss_curve = function(data) {
  fits = lapply(1:10, function(k) best_kmeans(data, k))
  sapply(fits, function(f) wss(data, f))
}

set.seed(302)
clear_wss = wss_curve(clear)
weak_wss = wss_curve(weak)
none_wss = wss_curve(none)
```

The three data sets have different total spreads, so I divide each curve
by its k = 1 value to put them on the same scale.

``` r
elbow_df = data.frame(k = rep(1:10, times = 3),
                      share = c(clear_wss / clear_wss[1],
                                weak_wss / weak_wss[1],
                                none_wss / none_wss[1]),
                      data = rep(c("clear", "weak", "none"), each = 10))
ggplot(elbow_df, aes(x = k, y = share, color = data)) +
  geom_point() +
  geom_line() +
  scale_x_continuous(breaks = 1:10) +
  labs(title = "Elbow Curves for the Three Scenarios",
       x = "Number of clusters (k)", y = "Share of k = 1 WSS left",
       color = "Data") +
  theme_bw()
```

![](kmeans_customer_segmentation_files/figure-gfm/unnamed-chunk-36-1.png)<!-- -->

**Interpretation:** For the clear data, WSS falls to 5% at k = 3 and
then goes flat, so k = 3 is the best choice. For the weak data, k = 3 is
still best, but the elbow is shallower: 35% of the WSS is left, because
the groups overlap. For the data with no groups, WSS falls smoothly with
no sharp elbow, so no k above 1 is well supported.

k-means behaves the same way in all three scenarios: it returns as many
groups as I ask for, even when none exist, and WSS falls anyway because
more centers are always closer to the points. So the algorithm can’t
tell me by itself whether groups are real. I have to check for a sharp
elbow before trusting them.

## Do the clusters hold up across random seeds?

If I rerun `my_kmeans()` with a different seed, does each point keep its
label? The data with no groups has no best k, so I use k = 3 for all
three scenarios to keep them comparable.

### Comparing two seeds

``` r
set.seed(302)
reference = my_kmeans(clear, 3)$cluster
set.seed(1)
comparison = my_kmeans(clear, 3)$cluster

# share of points with the same label in both runs
mean(reference == comparison)
```

    ## [1] 0.335

Only about a third of the labels match, even though these groups are
obvious in the plot. A cross-tabulation shows why.

``` r
table(reference, comparison)
```

    ##          comparison
    ## reference  1  2  3
    ##         1 67  0  0
    ##         2  0  0 67
    ##         3  0 66  0

The two runs found the same three groups. Both numbered one of them 1,
but they swapped which groups are called 2 and 3. The starting centers
are random, so the cluster numbers are too. This is called label
switching.

### Comparing ten seeds

``` r
### Clusters a data set with seed 302, re-clusters it with seeds 1 to 10, and
### reports the share of labels that match for each new seed
### IN:  data: numeric matrix of points
### OUT: vector of 10 proportions
seed_props = function(data) {
  set.seed(302)
  reference = my_kmeans(data, 3)$cluster
  sapply(1:10, function(s) {
    set.seed(s)
    mean(my_kmeans(data, 3)$cluster == reference)
  })
}

# one row per scenario, one column per seed
props = rbind(clear = seed_props(clear),
              weak = seed_props(weak),
              none = seed_props(none))
colnames(props) = paste0("s", 1:10)
props
```

    ##          s1    s2    s3    s4    s5   s6   s7    s8 s9 s10
    ## clear 0.335 0.335 0.000 0.335 0.330 0.33 0.00 1.000  0   0
    ## weak  1.000 0.350 0.355 0.985 0.335 0.32 0.01 0.995  0   0
    ## none  0.255 0.410 0.000 0.255 0.410 0.32 0.32 0.410  0   0

To interpret these, I also need the share of points in each reference
cluster.

``` r
set.seed(302)
table(my_kmeans(weak, 3)$cluster) / 200
```

    ## 
    ##     1     2     3 
    ## 0.355 0.315 0.330

``` r
set.seed(302)
table(my_kmeans(none, 3)$cluster) / 200
```

    ## 
    ##     1     2     3 
    ## 0.335 0.410 0.255

**Interpretation:** A proportion of exactly 1 means every point kept its
label, so both runs found the same groups and numbered them the same
way. A proportion of exactly 0 means no point kept its label, which
happens when all three cluster numbers are switched.

For the clear data, the proportions are only ever 0, about 1/3, or 1.
Each group is about 1/3 of the points, so these are the values I get
when whole groups trade numbers and no point changes group. The groups
are stable, and only their numbers change.

For the weak data, the proportions are close to those same values but
often just miss them, like 0.985, 0.995 and 0.01. These mean that 1 to 3
points changed groups between runs. They are most likely points in the
overlap, where two centers are almost equally close. The groups are
mostly stable, but not for every point.

For the data with no groups, the proportions are more spread out: 0.255,
0.32 and 0.41. The values 0.255 and 0.41 match the sizes of two
reference clusters (25.5% and 41%), so they can come from label
switching alone. But 0.32 does not match any cluster size, so in those
runs points also changed groups. There are no real boundaries in this
data, so where k-means splits it depends on the starting points.

For the client, this means cluster numbers should never decide who gets
a coupon, because “Cluster 2” can be a different group in the next run.
She should fix the seed and identify groups by their names and centers.
If the groups are real, a customer should keep the same group over time,
though customers on a border could still switch.
