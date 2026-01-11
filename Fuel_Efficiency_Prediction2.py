import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn import tree
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from sklearn.ensemble import AdaBoostRegressor
from sklearn.ensemble import GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

import warnings
warnings.filterwarnings('ignore')

autodev = pd.read_csv('auto-mpg.csv')
pd.set_option('display.max_columns', None)

#this is the first look at the data
print('\nThis is the first information:\n', autodev.head(), '\n\n')
print('\nThis is the number of null values:\n', autodev.isnull().sum(), '\n\n')
print('\nThis is the information:\n', autodev.info(), '\n\n')
print('\nThis is the description:\n', autodev.describe(), '\n\n')
print('\nThis is the unique values:\n', autodev["horsepower"].unique(), '\n\n')
print('\nThis is it:\n', autodev[autodev['horsepower'] == '?'].value_counts(), '\n\n')

#we are correcting the data type for horsepower
#first exclude rows that have no value except the ? placeholder
autodev1 = autodev[autodev['horsepower'] != '?']

#this is the number of rows left after selecting out the rows with ?
print('\nThis is the number:\n', autodev1['horsepower'].shape, '\n\n')
print(autodev1.head())
#here I changed the data type to int
autodev1['horsepower'] = autodev1['horsepower'].astype(int)

print('\nThis is the new information:\n', autodev1.info(), '\n')

#this is the only categorical data
car_name1 = autodev1['car name'].value_counts()
print('\nThis is the car name:\n', car_name1, '\n\n')
autodev1['car_name2'] = autodev1['car name'].map(car_name1)

print('\nThese are the number of unique car values:\n', autodev1['car name'].nunique(), '\n\n')

#new column
print('\nThis is the name count, autodev1, again:\n', autodev1.head(), '\n\n')

#new column
autodev1['model_age1'] = 2025 - (1900 + autodev1['model year'])

print('\nThis is the new dataset\n', autodev1.head(), '\n\n')
print('\nThis is the new stats:\n', autodev1.describe(), '\n\n')


compact_dev = autodev1[autodev1['weight'] <= 3200]
print('This is the number of compact cars:\n', compact_dev.shape[0], '\n\n')

midsize_dev = autodev1.loc[(autodev1['weight'] > 3200) & (autodev1['weight'] <= 3500)]
print('This is the number of midsize cars:\n', midsize_dev.shape[0], '\n\n')

fullsize_dev = autodev1.loc[(autodev1['weight'] > 3500) & (autodev1['weight'] <= 4400)]
print('This is the number of fullsize cars:\n', fullsize_dev.shape[0], '\n\n')

muscle_dev = autodev1[autodev1['weight'] > 4400]
print('This is the number of muscle cars:\n', muscle_dev.shape[0], '\n\n')

def histogram_boxplot(data, feature, figsize=(12,7), kde=True, bins=None):
    figure, (ax_box, ax_hist) = plt.subplots(2, sharex=False, figsize=figsize)
    figure.set_facecolor('black')

    plt.title(f'{feature}', color='white')
    sns.boxplot(data=data, x=feature, ax=ax_box, showmeans=True, color='violet')
    if bins == None:
        sns.set_style('dark')
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist)
    else:
        sns.set_style('dark')
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist, bins=bins)

    ax_hist.axvline(data[feature].mean(), color='green', linestyle='--')
    ax_hist.axvline(data[feature].median(), color='black', linestyle='-')
    ax_hist.bar_label(container=ax_hist.containers[0], label_type='edge')

    plt.xticks(rotation=0, color='white')
    plt.yticks(color='white')
    plt.xlabel(feature, color='white')
    plt.ylabel('count', color='white')
    plt.show()

#continuous variables
histogram_boxplot(autodev1, 'weight')
histogram_boxplot(autodev1, 'acceleration')
histogram_boxplot(autodev1, 'horsepower')
histogram_boxplot(autodev1, 'displacement')
histogram_boxplot(autodev1, 'car_name2')
histogram_boxplot(autodev1, 'mpg')
histogram_boxplot(autodev1, 'model_age1')

print('\nThis is the description for compact cars \n', compact_dev.describe(), '\n\n')

def histogram_boxplot_type(data, feature, figsize=(12,7), kde=True, bins=None):
    figure, (ax_box, ax_hist) = plt.subplots(2, sharex=False, figsize=figsize)
    figure.set_facecolor('black')

    plt.title(f'{feature}', color='white')
    sns.boxplot(data=data, x=feature, ax=ax_box, showmeans=True, color='violet')
    if bins == None:
        sns.set_style('dark')
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist)
    else:
        sns.set_style('dark')
        sns.histplot(data=data, x=feature, kde=kde, ax=ax_hist, bins=bins)

    ax_hist.axvline(data[feature].mean(), color='green', linestyle='--')
    ax_hist.axvline(data[feature].median(), color='black', linestyle='-')
    ax_hist.bar_label(container=ax_hist.containers[0], label_type='edge')

    """
    if data == compact_dev:
        name = 'compact cars'
    elif data == midsize_dev:
        name = 'midsize cars'
    elif data == fullsize_dev:
        name = 'fullsize cars'
    else:
        name = 'muscle cars'
    """

    plt.xticks(rotation=0, color='white')
    plt.yticks(color='white')
    plt.xlabel('Compact Car ' + feature, color='white')
    plt.ylabel('count', color='white')
    plt.show()

histogram_boxplot_type(compact_dev, 'weight')
histogram_boxplot_type(compact_dev, 'acceleration')
histogram_boxplot_type(compact_dev, 'horsepower')
histogram_boxplot_type(compact_dev, 'displacement')
histogram_boxplot_type(compact_dev, 'cylinders')
#histogram_boxplot(autodev1, 'car_name2')
histogram_boxplot_type(compact_dev, 'mpg')
#histogram_boxplot(autodev1, 'model_age1')



def labeled_barplot(data, feature, perc=False, n=None):
    total = len(data[feature])
    count = data[feature].nunique()
    #
    if n is None:
        plt.figure(figsize=(count + 1, 5), facecolor='black')
        plt.title(f'{feature}', color='white')
        plt.xticks(rotation=0, fontsize=15, color='white')
        plt.yticks(fontsize=15, color='white')
        plt.xlabel(feature, color='white')
        plt.ylabel('count', color='white')
    else:
        plt.figure(figsize=(n + 1, 5), facecolor='black')
        plt.title(f'{feature}', color='white')
        plt.xticks(rotation=0, fontsize=15, color='white')
        plt.yticks(fontsize=15, color='white')
        plt.xlabel(feature, color='white')
        plt.ylabel('count', color='white')

    sns.set_style('dark')
    ax = sns.countplot(
        data=data,
        x=feature,
        palette='Paired',
        order=data[feature].value_counts().index[:n].sort_values(),
    )

    ax.xaxis.set_ticklabels(ax.get_xticklabels(), rotation=0, color='white')
    ax.yaxis.set_ticklabels(ax.get_yticklabels(), rotation=0, color='white')

    for p in ax.patches:
        if perc == True:
            label = '{:.1f}%'.format(
                100*p.get_height()/total
            )
        else:
            label = p.get_height()

        x = p.get_x() + p.get_width()/2
        y = p.get_height()

        ax.annotate(
            label,
            (x, y),
            ha='center',
            va='center',
            #color='white',
            size=12,
            xytext=(0,5),
            textcoords='offset points',
        )
    plt.show()



"""
origin is a categorical variable indicating the geographical region where a car was manufactured. 
The values are coded as: 1 for American cars, 2 for European cars, and 3 for Japanese cars. 
1: American
2: European
3: Japanese 
"""

labeled_barplot(autodev1, 'origin')
labeled_barplot(autodev1, 'origin', perc=True)

labeled_barplot(autodev1, 'car_name2')
labeled_barplot(autodev1, 'car_name2', perc=True)

labeled_barplot(autodev1, 'model_age1')
labeled_barplot(autodev1, 'model_age1', perc=True)

labeled_barplot(autodev1, 'cylinders')
labeled_barplot(autodev1, 'cylinders', perc=True)


autodev2 = autodev1[['model year', 'mpg', 'displacement', 'car name']]

#use this for bivariate comparison
autodev2b = autodev1[['model year', 'car_name2', 'car name']]
autodev3 = autodev1[['model year', 'car_name2', 'car name', 'displacement', 'horsepower', 'weight']]

features = autodev1.drop(columns=autodev2, axis = 0)
print('\nThis is the features:\n', features.head(), '\n\n')

target = autodev1['mpg']
feature_and_target1 = autodev1.drop(columns=autodev2b, axis = 0)
feature_and_target2 = autodev1.drop(columns=autodev3, axis = 0)

#this is the pairplot
#plt.figure(facecolor='black')
sns.pairplot(feature_and_target1)
plt.title('Pairplot')
plt.show()

#this is the heatmap
sns.set_style('dark')
plt.figure(facecolor='black')
sns.heatmap(feature_and_target1.corr(), annot=True, cmap='RdYlGn')
plt.title('Heatmap', color='white')
plt.xticks(rotation=45, color='white')
plt.yticks(color='white')
plt.show()

"""
categorical features
- cylinders
- origin
- car_name2
- model year

numerical features
- horsepower
- weight
- acceleration
"""


auto_rev = autodev1.groupby(['cylinders'])['mpg'].sum()

def labeled_barplot1(data, feature, target, perc=False, n=None):
    total = len(data[feature])
    count = data[feature].nunique()
    if n is None:
        plt.figure(figsize=(count + 1, 5), facecolor='black')
    else:
        plt.figure(figsize=(n + 1, 5), facecolor='black')

    plt.title(f'{target}' + ' vs ' + f'{feature}', color='white')
    plt.xticks(rotation=0, fontsize=15, color='white')
    plt.yticks(fontsize=15, color='white')
    plt.xlabel(feature, color='white')
    plt.ylabel(target, color='white')
    sns.set_style('dark')
    ax = sns.barplot(
        data=data,
        x=feature,
        y=target,
        palette='Paired',
        order=data[feature].value_counts().index[:n].sort_values(),
        #edgecolor='black',
    )

    for p in ax.patches:
        if perc == True:
            label = '{:.1f}%'.format(
                100*p.get_height()/total
            )
        else:
            label = '{:.3f}'.format(p.get_height())

        x = p.get_x() + p.get_width()/2
        y = p.get_height()

        ax.annotate(
            label,
            (x, y),
            #ha='center',
            va='center',
            size=12,
            xytext=(0,5),
            textcoords='offset points',
        )
    plt.show()

labeled_barplot1(autodev1, 'cylinders', 'mpg')
labeled_barplot1(autodev1, 'origin', 'mpg')
labeled_barplot1(autodev1, 'model_age1', 'mpg')

target2 = autodev1['mpg'].mean()

def labeled_lineplot(data, feature, target, perc=False, n=None):
    total = len(data[feature])
    count = data[feature].nunique()
    if n is None:
        plt.figure(figsize=(count + 1, 5), facecolor='black')
    else:
        plt.figure(figsize=(n + 1, 5), facecolor='black')

    plt.title(f'{target}' + ' vs ' + f'{feature}', color='white')
    plt.xticks(rotation=0, fontsize=15, color='white')
    plt.yticks(fontsize=15, color='white')
    plt.xlabel(feature, color='white')
    plt.ylabel(target, color='white')
    sns.set_style('dark')
    ax = sns.lineplot(
        data=data,
        x=feature,
        y=target,
        palette='Paired',
        #order=data[feature].value_counts().index[:n].sort_values(),
        #edgecolor='black',
    )

    for p in ax.patches:
        if perc == True:
            label = '{:.1f}%'.format(
                100*p.get_height()/total
            )
        else:
            label = '{:.3f}'.format(p.get_height())

        x = p.get_x() + p.get_width()/2
        y = p.get_height()

        ax.annotate(
            label,
            (x, y),
            #ha='center',
            va='center',
            size=12,
            xytext=(0,5),
            textcoords='offset points',
        )
    plt.show()

labeled_lineplot(autodev1, 'weight', 'mpg')
labeled_lineplot(autodev1, 'horsepower', 'mpg')
labeled_lineplot(autodev1, 'acceleration', 'mpg')
labeled_lineplot(autodev1, 'displacement', 'mpg')
labeled_lineplot(autodev1, 'car_name2', 'mpg')


#These are the car frequency plots

an = autodev1.groupby(['car_name2'])['car name'].value_counts()

print('\nThis is an\n', an, '\n\n')
print(an[5])
print(an[4])
print(an[3])
print(an[2])
print(an[1])

"""
condition_number 5   head_count is 15
condition_number 4   head_count is 28
condition_number 3   head_count is 36
condition_number 2   head_count is 68
"""

def barplot_new(target, condition_number, head_count):
    # Define the condition: select rows where 'Category' is 'B'
    condition = autodev1['car_name2'] == condition_number

    # Filter the 'Value' column using the condition and select the first three elements
    selected_values3 = autodev1.loc[condition, 'car name'].head(head_count)

    fig, ax = plt.subplots(facecolor='black')
    plt.title('Car Frequency == ' + f'{condition_number}', color='white')
    sns.barplot(data=autodev1, x=selected_values3, y=target, ax=ax)
    plt.xticks(rotation=90, fontsize=8, color='white')
    plt.yticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel(target, color='white')
    ax.bar_label(container=ax.containers[0], label_type='edge')
    plt.show()

barplot_new('mpg', 5, 15)
barplot_new('mpg', 4, 28)
barplot_new('mpg', 3, 36)
barplot_new('mpg', 2, 68)
barplot_new('mpg', 1, 245)

print('\nThe car that only appears once with the highest mpg is:', autodev1[autodev1['mpg'] == 46.6]['car name'], '\n\n')


def top_three_graph(feature):
    top_three = autodev1.nlargest(3, 'mpg')

    fig, ax = plt.subplots(facecolor='black')
    plt.title('highest ' + f'{feature}' + ' vs car name by mpg', color = 'white')
    sns.barplot(data=top_three, x='car name', y=top_three[feature])
    #sns.barplot(data=autodev1, x='car name', y=top_three[feature])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel(feature, color='white')

    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

top_three_graph('mpg')
top_three_graph('cylinders')
top_three_graph('weight')
top_three_graph('origin')
top_three_graph('acceleration')
top_three_graph('horsepower')
top_three_graph('displacement')
top_three_graph('model_age1')
top_three_graph('car_name2')



def bottom_three_graph(feature):
    bottom_three = autodev1.nsmallest(3, feature)

    fig, ax = plt.subplots(facecolor='black')
    plt.title('lowest ' + f'{feature}' + ' vs car name' , color = 'white')
    sns.barplot(data=bottom_three, x='car name', y=bottom_three[feature])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel(feature, color='white')
    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

bottom_three_graph('weight')
bottom_three_graph('model_age1')
bottom_three_graph('acceleration')
bottom_three_graph('cylinders')
bottom_three_graph('model_age1')

def bottom_three_mpg_graph(feature):
    bottom_three = autodev1.nsmallest(3, feature)

    fig, ax = plt.subplots(facecolor='black')
    plt.title('lowest ' + f'{feature}' + ' mpg vs car name' , color = 'white')
    sns.barplot(data=bottom_three, x='car name', y=bottom_three['mpg'])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel('mpg for lowest ' + feature, color='white')
    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

bottom_three_mpg_graph('weight')
bottom_three_mpg_graph('model_age1')
bottom_three_mpg_graph('acceleration')
bottom_three_mpg_graph('cylinders')
bottom_three_mpg_graph('model_age1')

x = features
y = target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, shuffle=True, random_state=1)

#check for collinearity
vif_auto = pd.DataFrame()
vif_auto['Features'] = x_train.columns
vif_auto['VIF'] = [variance_inflation_factor(x_train, i) for i in range(x_train.shape[1])]
print('\nThis is the VIF:\n', vif_auto, '\n\n')

def adj_r2_score(predictors, targets, predictions):
    r2 = r2_score(targets, predictions)
    n = predictors.shape[0]
    k = predictors.shape[1]
    return 1 - ((1-r2) * (-1) / (n-k-1))

def mape_score(target, predictions):
    return np.mean(np.abs(target - predictions)/target) * 100

def model_performance_regression(model, predictors, target):
    pred = model.predict(predictors)
    r2 = r2_score(target, pred)
    adjr2 = adj_r2_score(predictors, target, pred)
    rmse = np.sqrt(mean_squared_error(target, pred))
    mae = mean_absolute_error(target, pred)
    mape = mape_score(target, pred)

    auto_perf = pd.DataFrame({
        'RMSE': rmse,
        'MAE': mae,
        'MAPE': mape,
        'R2': r2,
        'adjR2': adjr2,
    },
    index = [0])
    return auto_perf

auto_dt_regressor = DecisionTreeRegressor(random_state=1)
auto_dt_regressor.fit(x_train, y_train)

auto_dt_regressor_perf_test = model_performance_regression(auto_dt_regressor, x_test, y_test)
print(auto_dt_regressor_perf_test)

auto_dt_visualize = DecisionTreeRegressor(random_state=1, max_depth=3)
auto_dt_visualize.fit(x_train, y_train)

bagging_estimator = BaggingRegressor(random_state = 1)
bagging_estimator.fit(x_train, y_train)

bagging_estimator_perf_test = model_performance_regression(bagging_estimator, x_test, y_test)
print(bagging_estimator_perf_test)

auto_rf_regressor = RandomForestRegressor(random_state = 1)
auto_rf_regressor.fit(x_train, y_train)

auto_rf_regressor_perf_test = model_performance_regression(auto_dt_regressor, x_test, y_test)
print(auto_rf_regressor_perf_test)

ada_regressor = AdaBoostRegressor(random_state = 1)
ada_regressor.fit(x_train, y_train)

ada_regressor_perf_test = model_performance_regression(ada_regressor, x_test, y_test)
print(ada_regressor_perf_test)

grad_regressor = GradientBoostingRegressor(random_state = 1)
grad_regressor.fit(x_train, y_train)

grad_regressor_perf_test = model_performance_regression(grad_regressor, x_test, y_test)
print(grad_regressor_perf_test)

xgb_regressor = XGBRegressor(random_state = 1)
xgb_regressor.fit(x_train, y_train)

xgb_regressor_perf_test = model_performance_regression(xgb_regressor, x_test, y_test)
print(xgb_regressor_perf_test)

rf_tuned = RandomForestRegressor(random_state = 1)

rf_parameters = {
    'n_estimators': [100, 110, 120],
    'max_depth': [None, 5, 7],
    'min_samples_split': [0.8, 1.0],
}

rf_grid_obj = GridSearchCV(rf_tuned, rf_parameters, scoring = 'neg_mean_squared_error', cv=5)
rf_grid_obj.fit(x_train, y_train)

rf_tuned_regressor = rf_grid_obj.best_estimator_
rf_tuned_regressor.fit(x_train, y_train)

rf_tuned_regressor_perf_test = model_performance_regression(rf_tuned_regressor, x_test, y_test)
print(rf_tuned_regressor_perf_test)


models_test_comp_autodev = pd.concat(
    [
    auto_dt_regressor_perf_test.T,
    bagging_estimator_perf_test.T,
    auto_rf_regressor_perf_test.T,
    ada_regressor_perf_test.T,
    grad_regressor_perf_test.T,
    xgb_regressor_perf_test.T,
    rf_tuned_regressor_perf_test.T,
        ],
    axis = 1
)

models_test_comp_autodev.columns = [
    'Decision Tree regressor',
    'Bagging Regressor',
    'Random Forest Regressor',
    'Adaboost Regressor',
    'Gradient Boosting Regressor',
    'XGBoost Regressor',
    'Tuned Random Forest Regressor',
]


print('\nThis is the model test comp:\n', models_test_comp_autodev, '\n\n')

#this is the summary I want
model_1_a = sm.OLS(y_train, x_train).fit()
print('\nThis is OLS Summary:\n', model_1_a.summary(), '\n\n')

#this is the tree structure
plt.figure(figsize = (20,20), facecolor = 'black')
plt.title('Tree Structure', color = 'white')
tree.plot_tree(auto_dt_visualize, feature_names = features.columns, filled = True, fontsize = 12, node_ids = True, class_names=True)
plt.show()

#here is the revised rf tuned regressor
rf_tuned_regressor2 = RandomForestRegressor(min_samples_split=0.8, n_estimators=120, random_state = 1)
rf_tuned_regressor2.fit(x_train, y_train)

importances = auto_rf_regressor.feature_importances_
indices = np.argsort(importances)

def model_importances_graph1(new_regressor):
    imporances = new_regressor.feature_importances_
    indices = np.argsort(imporances)
    features2 = list(x.columns)

    #name2 = f"{new_regressor}"

    plt.figure(figsize=(10, 10), facecolor='black')

    plt.barh(range(len(features2)), importances[indices], align='center', color='violet')
    plt.yticks(range(len(features2)), [features2[i] for i in indices], color='white')

    if new_regressor == grad_regressor:
        name = 'Gradient Boosting Regressor'
    elif new_regressor == xgb_regressor:
        name = 'XGBoost Regressor'
    elif new_regressor == ada_regressor:
        name = 'Adaboost Regressor'
    elif new_regressor == auto_dt_regressor:
        name = 'Decision Tree Regressor'
    elif new_regressor == rf_tuned_regressor2:
        name = 'Tuned Random Forest Regressor'
    else:
        name = 'Random Forest Regressor'

    plt.title('Feature Importances for ' + name, color='white')
    plt.show()

model_importances_graph1(rf_tuned_regressor2)
model_importances_graph1(auto_rf_regressor)
model_importances_graph1(auto_dt_regressor)
model_importances_graph1(xgb_regressor)
model_importances_graph1(ada_regressor)
model_importances_graph1(grad_regressor)


def top_ten_type_graph(data, feature):
    top_ten = data.nlargest(10, 'mpg')

    fig, ax = plt.subplots(facecolor='black')
    plt.title('highest ' + f'{feature}' + ' vs car name by mpg', color = 'white')
    sns.barplot(data=top_ten, x='car name', y=top_ten[feature])
    #sns.barplot(data=autodev1, x='car name', y=top_three[feature])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel(feature, color='white')

    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

top_three_graph('mpg')
top_three_graph('cylinders')
top_three_graph('weight')
top_three_graph('origin')
top_three_graph('acceleration')
top_three_graph('horsepower')
top_three_graph('displacement')
top_three_graph('model_age1')
top_three_graph('car_name2')



def bottom_ten_type_graph(data, feature):
    bottom_ten = data.nsmallest(10, feature)

    fig, ax = plt.subplots(facecolor='black')
    plt.title('lowest ' + f'{feature}' + ' vs car name' , color = 'white')
    sns.barplot(data=bottom_ten, x='car name', y=bottom_ten[feature])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel(feature, color='white')
    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

bottom_three_graph('weight')
bottom_three_graph('model_age1')
bottom_three_graph('acceleration')
bottom_three_graph('cylinders')
bottom_three_graph('model_age1')

def bottom_ten_type_mpg_graph(data, feature):
    bottom_ten = data.nsmallest(10, feature)

    fig, ax = plt.subplots(facecolor='black')
    plt.title('lowest ' + f'{feature}' + ' mpg vs car name' , color = 'white')
    sns.barplot(data=bottom_ten, x='car name', y=bottom_ten['mpg'])
    plt.yticks(fontsize=8, color='white')
    plt.xticks(fontsize=8, color='white')
    plt.xlabel('car name', color='white')
    plt.ylabel('mpg for lowest ' + feature, color='white')
    ax.bar_label(container=ax.containers[0], label_type='edge')

    plt.show()

bottom_three_mpg_graph('weight')
bottom_three_mpg_graph('model_age1')
bottom_three_mpg_graph('acceleration')
bottom_three_mpg_graph('cylinders')
bottom_three_mpg_graph('model_age1')

