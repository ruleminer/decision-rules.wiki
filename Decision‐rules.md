Welcome to the decision-rules wiki!

The **decision-rules** library is a Python package designed to facilitate the management, edition and manipulation of rulesets composed of classification, regression, and survival rules. Unlike existing tools that focus solely on rule induction, this library allows users to edit, compare, and analyze rulesets post-generation. It does not implement any induction algorithms but provides the means to load rulesets from various algorithms, combine them and manipulate them using the library's functionalities. It also allows for easy implementation of custom or literature-based algorithms by providing the necessary functions. This article discusses the motivation behind the development of the library, its architecture and functionalities, and its impact on research and industry practices. The library fills a critical gap in rule-based data analysis by enabling users to refine and customize models, leading to deeper insights and more interpretable machine learning models.


The developer documentation along with usage examples can be found at the following [link](https://ruleminer.github.io/decision-rules/).

Here, you will find a description of the results that can be obtained using decision-rules, along with explanations and formulas.



### Description of the rules

Below are the metrics describing the rules:
#### Classification

1. **p**  
   The probability of the event occurring (positive classification).

2. **n**  
   The probability of the event not occurring (negative classification).

3. **P**  
   The number of actual positive events in the data (True Positives + False Negatives).

4. **N**  
   The number of actual negative events in the data (True Negatives + False Positives).

5. **Support**  
   The number of instances (cases) in the dataset.

6. **Conditions count**  
   The number of conditions in rule.

7. **Precision**  
   Precision: The proportion of correctly classified positive cases among all cases classified as positive.  
   Formula: TP / (TP + FP)

8. **Coverage**  
   Coverage: The proportion of cases in the dataset that meet specified conditions.

9. **C2**  
   A statistical measure assessing the strength of association between variables.

10. **RSS**  
    Residual Sum of Squares: A measure of error in model fitting.

11. **Correlation**  
    Correlation: The degree of linear dependence between two variables.

12. **Lift**  
    A measure indicating how much the occurrence of one event influences the occurrence of another compared to their independent occurrences.

13. **p_value**  
    p-value: A statistical measure of hypothesis significance. Lower values suggest stronger evidence against the null hypothesis.

14. **TP** (True Positives)  
    The number of correctly classified positive cases.

15. **FP** (False Positives)  
    The number of incorrectly classified positive cases (false alarms).

16. **TN** (True Negatives)  
    The number of correctly classified negative cases.

17. **FN** (False Negatives)  
    The number of incorrectly classified negative cases (missed events).

18. **Sensitivity** (Recall, True Positive Rate)  
    Sensitivity: The proportion of actual positive cases that are correctly classified.  
    Formula: TP / (TP + FN)

19. **Specificity** (True Negative Rate)  
    Specificity: The proportion of actual negative cases that are correctly classified.  
    Formula: TN / (TN + FP)

20. **NPV**  
    Negative Predictive Value: The proportion of correctly classified negative cases among all cases classified as negative.  
    Formula: TN / (TN + FN)

21. **Odds ratio**  
    Odds Ratio: A measure of the strength of association between two events.  
    Formula: (TP / FN) / (FP / TN)

22. **Relative risk**  
    Relative Risk: The probability of an event occurring in the experimental group relative to the control group.

23. **Lr+** (Likelihood Ratio Positive)  
    Positive Likelihood Ratio: Indicates how much a positive test result increases the likelihood of a condition.  
    Formula: sensitivity / (1 - specificity)

24. **Lr-** (Likelihood Ratio Negative)  
    Negative Likelihood Ratio: Indicates how much a negative test result decreases the likelihood of a condition.  
    Formula: (1 - sensitivity) / specificity


####  Regression

1. **N**  
   The number of actual negative events in the data (True Negatives + False Positives).

2. **P**  
   The number of actual positive events in the data (True Positives + False Negatives).

3. **n**  
   The probability of the event not occurring (negative classification).

4. **p**  
   The probability of the event occurring (positive classification).

5. **MAE** (Mean Absolute Error)  
   A measure of errors between predicted and actual values, calculated as the average of the absolute differences.  
   Formula: \( \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i| \)

6. **MAPE** (Mean Absolute Percentage Error)  
   A measure of prediction accuracy in a percentage format, representing the average absolute percentage difference between predicted and actual values.  
   Formula: \( \text{MAPE} = \frac{100}{n} \sum_{i=1}^{n} \left| \frac{y_i - \hat{y}_i}{y_i} \right| \)

7. **RMSE** (Root Mean Square Error)  
   A measure of prediction error, indicating the square root of the average of squared differences between predicted and actual values.  
   Formula: \( \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2} \)

8. **p-value**  
   A statistical measure of hypothesis significance. A smaller p-value suggests stronger evidence against the null hypothesis.

9. **Support**  
   The number of instances (cases) in the dataset.

10. **Conditions count**  
    The number of conditions in rule.

11. **y_covered_avg**  
    The average value of the target variable (\(y\)) for the covered subset of the data.

12. **y_covered_max**  
    The maximum value of the target variable (\(y\)) for the covered subset of the data.

13. **y_covered_min**  
    The minimum value of the target variable (\(y\)) for the covered subset of the data.

14. **y_covered_median**  
    The median value of the target variable (\(y\)) for the covered subset of the data.



#### Survival analysis

1. **N**  
   The number of actual negative events in the data (True Negatives + False Positives).

2. **P**  
   The number of actual positive events in the data (True Positives + False Negatives).

3. **n**  
   The probability of the event not occurring (negative classification).

4. **p**  
   The probability of the event occurring (positive classification).

5. **Log-rank** 
   The log-rank test statistic, used to compare survival distributions between two or more groups. A higher value suggests a greater difference between groups.

6. **Events count**  
   The total number of events (e.g., deaths or failures) observed in the dataset.

7. **Censored count**  
   The number of censored cases in the dataset, where the event of interest did not occur during the observation period.

8. **Median survival time**  
   The median survival time, defined as the time at which 50% of the subjects are expected to have experienced the event of interest.

9. **Median_survival_time_ci_lower**  
   The lower bound of the confidence interval for the median survival time, providing a range within which the true median survival time is likely to lie.

10. **Median_survival_time_ci_upper**  
    The upper bound of the confidence interval for the median survival time, providing a range within which the true median survival time is likely to lie.


### Predictive ability for rulesets

#### Classification

In order to explain some of the indicators used for classification, it is useful to indicate beforehand what the following terms are: TP, TN, FP, FN.

The terms TP, TN, FP and FN are commonly used in the context of evaluating the performance of classifiers in binary and multi-class classification problems. Here are their definitions:

**TP (True Positives)** - True positive cases:

  - In the case of binary classification: TP denotes the number of cases that were correctly classified as positive (true positives), that is, cases that belong to a positive class and were correctly identified as such by the classifier.

  - In the case of multi-class classification: TP means the number of cases that were correctly assigned to the correct positive class (true positives) for the class.

**TN (True Negatives)** - True negative cases:

  - In binary classification: TN denotes the number of cases that were correctly classified as negative (true negatives), that is, cases that do not belong to the positive class and were correctly identified as negative by the classifier.

  - In multi-class classification: TN means the number of cases that were correctly assigned to a negative class (true negatives) for each class.

**FP (False Positives)** - False positive cases:

  - In binary classification: FP denotes the number of cases that were misclassified as positive (false positives), i.e. cases that do not belong to the positive class but were misidentified as positive by the classifier.

  - In multi-class classification: FP denotes the number of cases that were erroneously assigned to a given positive class (false positives) for a given class.

**FN (False Negatives)** - False negative cases:

  - In binary classification: FN denotes the number of cases that were misclassified as negative (false negatives), i.e. cases that belong to the positive class but were misidentified as negative by the classifier.

  - In multi-class classification: FN indicates the number of cases that were erroneously missed and not assigned to the correct positive class (false negatives) for the class.

To sum up:

  - TP is the number of truly positive cases.

  - TN is the number of truly negative cases.

  - FP is the number of false-positive cases.

  - FN is the number of false negative cases.

To illustrate this with an example, we want to identify animals that belong to the class "mammal". If we would like to determine the values of TP, TN, FP, and FN for this class, then:

  - TP would be the number of examples (animals) that are mammals and
    which the model correctly classified into the class of mammals.

  - TN would be the number of animals that are actually not mammals and
    that the model correctly assigned to a class other than "mammal."

  - FP would be the number of examples that do not belong to the class
    "mammal", but the model classified them in this class.

  - FN would be the number of animals that are mammals, but the model
    assigned them erroneously to another class of animals.



**Balanced Accuracy** - Balanced accuracy in binary and multi-class classification problems is used to deal with unbalanced datasets. Instead of simply averaging the accuracy for all classes, balanced accuracy takes into account the percentage of correctly classified cases for each class. Ultimately, it is the average of these percentages for all classes that allows for a more objective assessment of classifier performance in the presence of unbalanced data. The best value is 1, and the worst is 0.

**Micro F1** - this is a variant of the F1 measure, which is always calculated based on the formula:

$$
F1 = \frac{2 \cdot TP}{2 \cdot TP + FN + FP}
$$

In the case of Micro F1, the value of the F1 measure is calculated globally by counting the total number of true positives (TP), false negatives (FN), and false positives (FP) for all classes. For the "Micro F1" measure, individual classes are not considered, but the F1 measure is calculated on a global level, treating all classes as one. The "Micro F1" value is used when we want to offset the impact of unbalanced classes on the F1 measure result. The "Micro F1" measure achieves the best value equal to 1 and the worst value equal to 0.

**Macro F1** - this is also the value of the F1 measure, which in this case is calculated as the F1 value for each class (label) separately, and then their unweighted arithmetic average is calculated. The "Macro F1" value takes into account the performance of the classifier for each class regardless of the size of that class. This means that each class has the same impact on the calculated F1 value, regardless of the number of instances in the class. The best value of this measure is 1, and the worst is 0.

**Weighted F1** - in this case, the value of the F1 measure is calculated by a weighted arithmetic average of the F1 values for each class. In contrast to "Macro F1", the weights are assigned on the basis of the support for each class, i.e. the number of real examples belonging to each class. This calculation of the F1 measure allows inequalities in class sizes to be taken into account when calculating the overall performance of the classifier. The best value of this measure is 1, and the worst is 0.

**Specificity** - is a measure that determines the ability of a classifier to correctly identify negative cases. In other words, specificity measures the ability of a classifier to avoid FP (false positive) errors by identifying truly negative cases as negative. The best value for this measure is 1, and the worst is 0.
Specificity is calculated as the ratio:

$$
Spec = \frac{\text{TN}}{TN + FP}
$$

**Micro Gmean** - this is a type of **Gmean (geometric mean)** measure, which is calculated as the root of the product of sensitivity for each class. This measure tries to maximize the accuracy for each class while maintaining a balance between these accuracies. For binary classification, the Gmean measure is calculated as the square root of the product of sensitivity and specificity (sensitivity and specificity). However, for multi-class problems, it is the higher degree root of the product of sensitivity for each class. The best value is 1, and the worst is 0.

**Micro Gmean** - calculates the value of the "geometric mean" measure (as described above), but globally by counting the total number of TP, TN, FP, FN. The best value is 1, and the worst value is 0.

**Macro Gmean** - is a type of Gmean measure (geometric mean). The Macro Gmean measure calculates the Gmean measure for each class separately, and the final result is the average of these results.

**Weighted Gmean** - in this case, the Gmean measure is determined separately for each class, and then a weighted average of these results is calculated. The weight is determined by the number of real examples belonging to each class. The best value is 1, and the worst is 0.

**Micro Recall** - this is a type of **Recall** measure, which is calculated based on the formula:

$$
Recall = \frac{\text{TP}}{TP + FN}
$$

It determines the ability of the classifier to identify all positive cases relative to all true positive cases. The higher the recall value, the better the classifier identifies all positive cases. The Micro Recall value is calculated globally by counting the total number of true positives (TP) and false negatives (FN) for all classes. The best value is 1, and the worst is 0.

**Recall macro**- is calculated as the arithmetic average of Recall measures calculated separately for each class. The best value is 1, and the worst value is 0.

**Weighted Recall** - In this case, the Recall measure is determined separately for each class, and then a weighted average of these results is calculated. The weight is determined by the number of real examples belonging to each class. The best value is 1, and the worst is 0.



####Regression


**MAE** - The MAE (Mean Absolute Error) measures the average absolute error between forecasted values and actual values.
MAE is calculated as the average of the absolute differences between predicted values ($y_i$) and actual values ($x_i$) for all observations ($n$) in the dataset. It is calculated as:

$$
MAE = \frac{1}{n}\sum_{i = 1}^{n}\left| y_{i} - x_{i} \right|
$$

MAE measures the average of forecast error in original units, which makes it easy to understand and interpret. The smaller the MAE value, the better the fit of the regression model to the data, as this means less skewness between forecasts and actual values.

**R<sup>2</sup>** - The R<sup>2</sup> measure (also called the coefficient of determination) describes how much of the variance in the values predicted by the model can be explained by the independent variables included in the model. This measure gives information about the fit of the model. The best value is 1 and indicates a perfect fit of the model to the data, i.e. that all variance in the target data is explained by the model. R<sup>2</sup> = 0 means that the model does not explain any variance in the target data; that is, the model does no better in predicting the data than the simple average of the target values. An R<sup>2</sup> value less than 0 means that the model is worse than the simple average of the target values. Formally, R<sup>2</sup> is calculated as 1 minus the ratio of the sum of squares of model errors (SSE - Sum of Squares Error) to the sum of squares of differences between the target values and their mean (SST - Total Sum of Squares). This can be represented by the formula:

$$
R^{2} = 1 - \frac{
\displaystyle\sum_{i = 1}^{n}\left( x_{i} - y_{i} \right)^{2}
}
{
\displaystyle\sum_{i = 1}^{n}\left( x_{i} - \overline{x} \right)^{2}
}
$$

where $x_i$ is the actual value of the i-th observation, $y_i$ is the predicted value of the i-th observation, $\overline{x}$ is the mean value of the decision column, and $n$ is the number of observations.

**MAPE** - The MAPE (Mean Absolute Percentage Error) measures the average percentage error between forecasted values and actual target values. MAPE is calculated as the average of the absolute values from the percentage differences between forecasted values ($y_i$) and actual values ($x_i$) for all observations $n$ in a dataset:

$$
MAPE = \frac{1}{n}\sum_{i = 1}^{n}\left| \frac{y_{\text{i }} - x_{i}}{x_{i}} \right| \cdot 100\%
$$

MAPE measures the average percentage error between predicted and actual values, allowing the accuracy of model predictions to be assessed in a way that is easy to understand and interpret. The smaller the MAPE error value, the better. However, it is worth remembering that MAPE has its limitations, and the measure is sensitive to situations in which the actual target values are close to zero. In such cases, the MAPE measure can tend toward infinity which makes it impossible to interpret.

**RMSE** - The Root Mean Squared Error measures the average error between forecasted values and actual target values, expressed in the same units as the target values. RMSE is calculated as the square root of the average of the squares of the differences between the forecast values ($y_i$) and the actual values ($x_i$) for all observations $n$ in the dataset:

$$
RMSE = \sqrt{
\frac{1}{n}\sum_{i = 1}^{n}\left( y_{i} - x_{i} \right)^{2}
}
$$

The smaller the value of the RMSE, the better the fit of the regression model to the data, since this means a smaller deviation between predictions and actual values.

**rMAE** – The Relative Mean Absolute Error metric measures the difference between actual values and those predicted by the model but is more robust to outliers. The value of this indicator can be calculated as:

$$
rMAE = \frac{\frac{1}{n}\sum_{i = 1}^{n}\left| x_{i} - y_{i} \right|}{\overline{x}}
$$

where $n$ is the number of observations in the dataset, $x_i$ is the actual value for the i-th observation, $y_i$ is the predicted value for the i-th observation, $\overline{x}$ is the average value of the actual values in the dataset.

The lower the rMAE value, the better the regression model fits the data, and the difference between the predicted and actual values is smaller compared to the average value of the actual data. This means, that the model has a smaller relative error with respect to the actual values, which suggests a better quality of model fit.

**rRMSE** - The Relative Root Mean Squared Error measure is a modification of the classic Root Mean Squared Error (RMSE) measure, which normalizes the RMSE by the maximum value from the actual target values. It is a useful measure for comparing forecast errors in the context of their range. Formally, rRMSE is calculated as the ratio of RMSE to the difference between the maximum and minimum values in a dataset:

$$
rRMSE = \frac{\text{RMSE}}{x_{\max} - x_{\min}}
$$

Where:

* RMSE is the root mean square error,
* $x_{max}$ is the maximum value in the dataset,
* $x_{min}$ is the minimum value in the dataset.

The lower the rRMSE value, the better the fit of the model to the data, as this means less deviation between predictions and actual values in relation to the variability of the data.

**Maximum error** - determines the maximum prediction error relative to actual values.

#### Predictive ability of rules – metrics for survival analysis

A single indicator, the Integrated Brier Score (IBS), is determined for
the survival analysis problem.

**Integrated Brier Score (IBS)** - is a measure used in survival analysis to assess the quality of a model's survival time prediction. The Integrated Brier Score includes the entire survival curve in the analysis. Unlike the standard Brier Score, which calculates error at time points, the IBS integrates (hence the name "Integrated") error across the entire survival curve, resulting in a more comprehensive measure of prediction quality. The interpretation of IBS is that the lower the value, the better the predictive ability of the model in survival analysis.

### Characteristics of the ruleset


It provides basic information about the rule model created, but not in terms of its predictive ability, but general characteristics. All indicators will be described below.

**Number of rules** - The number of rules that the created rule-based model consists of. In the event that we had two models with the same prediction performance, but with different numbers of rules, we would consider that the model that consists of fewer rules is better, because it is simpler, easier to interpret and the created rules are likely to be more general for this model.

**Average number of conditions - (per rule)** - describes the average number of conditions that are in the rule. The more conditions in a
rule, the more detailed the rule is and can be more difficult to interpret.

**Average rule precision** - describes the average precision of rules, i.e. the average effectiveness of rules in identifying examples that truly belong to the class the rule points to, relative to all examples that the rule assigns to the class. This parameter takes values from 0
to 1, where 1 is the best value. 

**Average rule coverage** - describes the average value of the ratio of the number of examples correctly classified by the rule to all examples belonging to the class indicated in the conclusion of the rule. Coverage takes values from 0 to 1. The higher the value, the better. 

**Rule precision** - refers to the effectiveness of a rule in identifying examples that truly belong to the class the rule points to, relative to all the examples the rule assigns to the class. Precision can take values from 0 to 1, where the higher value means the better precision of the rule.

**Fraction of significant rules** - the ratio of the number of rules statistically significant at the significance level α = 0.05 to the number of all rules. This parameter takes values from 0 to 1. The higher the value, the better, because it means a higher number of significant
rules.

**Fraction of FDR-significant rules** - the ratio of the number of rules statistically significant at the significance level α = 0.05 with FDR (False Discovery Rate) correction to the number of all rules. This parameter takes values from 0 to 1. The higher the value, the better,
because it means a higher number of significant rules.

**Total number of conditions** - the number of all conditions found in the ruleset. The higher the value, the more extensive the rule-base model is.


### Importance of conditions and attributes

For a detailed description of calculating the validity of features and attributes, see the following documentation:

[https://rulexai.readthedocs.io/en/latest/_static/theoretical_basis_description.pdf](https://rulexai.readthedocs.io/en/latest/_static/theoretical_basis_description.pdf)


### Rule comparison

Often in the course of research we obtain several different versions of models, for example, we run a rule algorithm with different parameter settings. In this case, it is useful to compare the two obtained sets of rules. The "Rule comparison" functionality is used for this purpose.


Between the two rules, we can consider semantic and syntactic similarities.

The evaluation of the semantic similarity of rules 𝑟𝑖, 𝑟𝑗 is based on the information contained in the contingency table. Below is an example of such a contingency table.

<div class="tg-wrap">
  <table style="width: 100%; border-collapse: collapse;">
    <colgroup>
      <col style="width: 20%;">
      <col style="width: 20%;">
      <col style="width: 20%;">
      <col style="width: 20%;">
      <col style="width: 20%;">
    </colgroup>
    <tbody>
      <tr>
        <td style="text-align: center;">&nbsp;</td>
        <td style="text-align: center;">&nbsp;</td>
        <td colspan="2" style="text-align: center;">$r_j$</td>
        <td style="text-align: center;">&nbsp;</td>
      </tr>
      <tr>
        <td style="text-align: center;">&nbsp;</td>
        <td style="text-align: center;">&nbsp;</td>
        <td style="text-align: center;">yes</td>
        <td style="text-align: center;">not</td>
        <td style="text-align: center;">Σ</td>
      </tr>
      <tr>
        <td rowspan="2" style="text-align: center;">$r_i$</td>
        <td style="text-align: center;">yes</td>
        <td style="text-align: center;">a</td>
        <td style="text-align: center;">b</td>
        <td style="text-align: center;">a+b</td>
      </tr>
      <tr>
        <td style="text-align: center;">not</td>
        <td style="text-align: center;">c</td>
        <td style="text-align: center;">d</td>
        <td style="text-align: center;">c+d</td>
      </tr>
      <tr>
        <td style="text-align: center;">&nbsp;</td>
        <td style="text-align: center;">Σ</td>
        <td style="text-align: center;">a+c</td>
        <td style="text-align: center;">b+d</td>
        <td style="text-align: center;">a+b+c+d</td>
      </tr>
    </tbody>
  </table>
</div>


When testing **semantic similarity**, training examples are taken into account, covered by the rules being compared. The meaning of the cells in the contingency table is then as follows: $a$ is the number of examples covered by both rules, $b$ is the number of examples covered by the rule $r_{i}$ and not covered by the rule $r_{j}$, $c$ is the number of examples covered by the rule $r_{j}$ and not covered by the rule  $r_{i}$, finally $d$ is the number of examples not covered by any rule.

In _Tsumoto S., Hirano S.: Visualization of Rules\`s Similarity using_
_Multidimensional Scaling. Proc. of the 3rd IEEE Int. Conference on Data_
_Mining. IEEE, 2003, pp. 339÷346_, Tsumoto suggests using one of seven measures for this purpose. These measures include the Jaccard coefficient, the correlation coefficient and the Kulczynski’s measure. These measures are available for the user to choose from in the application when comparing a set of rules. Below are formulas describing the measures in question.

Jaccard coefficient:

$$
sim_{Jaccard}\left( r_{i}, r_{j} \right) = \frac{a}{a + b + c}
$$

Correlation coefficient:

$$
sim_{Corr}\left( r_{i}, r_{j} \right) = \frac{ad - bc}{\sqrt{\left( a + b \right)\left( c + d \right)\left( a + c \right)\left( b + d \right)}}
$$

Kulczynski’s measure

$$
sim_{Kulcz}\left( r_{i}, r_{j} \right) = \frac{1}{2}\left( \frac{a}{a + b} + \frac{a}{a + c} \right)
$$

The study of **syntactic similarity** involves analyzing the construction of premises. It is calculated based on the formula for a symmetric measure of syntactic similarity of rules. It takes into account to what extent there is overlap in the ranges of conditions built on the basis of the same attribute appearing in the premises of both rules.

Syntactic and semantic similarity takes values from 0 to 1, where a value of 1 means that the rules are identical (in terms of examples covered or in terms of rule construction).


