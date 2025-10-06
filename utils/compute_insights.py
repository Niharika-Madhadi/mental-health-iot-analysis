#!/usr/bin/env python
# coding: utf-8

# # Challenge 1: Data Scientist  
# 
# ### 🎯 Goal  
# Analyze mental health data from the IoT dataset and deploy insights via a serverless application.  
# 
# ---
# 
# ## 🔧 Tasks  
# 
# ### 1. Load & Explore Dataset  
# - Load **university_mental_health_iot_dataset.csv**  
# - Perform **Exploratory Data Analysis (EDA)**  
# - Identify key indicators of mental stress (e.g., sensor patterns, time-based trends)  
# 
# ---
# 
# ### 2. Create Notebook or Script  
# - Generate **summary statistics** and **visualizations**  
# - Identify **at least 3 significant features** correlated with stress level  
# - Document findings with visual plots  
# 
# ---
# 
# ### 3. Export Key Insights to an API  
# - Add a new Lambda function endpoint:  
# 
# ```json
# GET /mental-insights
# {
#   "top_stress_features": ["heart_rate", "sleep_hours", "temperature"],
#   "correlations": {
#     "heart_rate": 0.79,
#     "sleep_hours": -0.52
#   }
# }
# 
# 

# Importing all required libraries and making the setup

# In[78]:


# Import necessary libraries

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from sklearn.preprocessing import StandardScaler

sns.set_theme(style='darkgrid')

# --- Define the output directory path ---
# NOTE: The visualizations will be saved directly to this path. 
viz_dir = 'visualizations/' 


# ## Loading Dataset and Data Cleaning

# In[79]:


# Load Dataset
path = '../data/university_mental_health_iot_dataset.csv'
health_df = pd.read_csv(path)
health_df.head()


# Loaded the dataset and saw first five rows of the data.

# In[80]:


# Dataset Overview
print("\nShape:", health_df.shape)
print("\nData types:\n", health_df.dtypes)


# The dataset has 1000 rows and 12 attributes of data. The datatypes in the dataset are float, int and object type. 

# In[81]:


# Basic Information
health_df.info()


# In detail we can see more information about the dataset like its columns, the count of non-null rows and type of data.

# In[82]:


#Getting the descriptive statistics of the dataset

health_df.describe().transpose()


# The descriptive statistics of each column has mean, standard deviate, minimum value, maximum value and quartile values of it. For example, we can see the average stress level 39 and the highest stress level is 78, and lowest stress level is 1 in the dataset. Also the average sleep hours is 6.4 hours, the least amount of sleep a person can get is 3 hours and highest amount of sleep is 9.9 hours as per the given dataset. Like this we can infer and analyse more about data using the statistics.

# In[83]:


#checking if there are any missing values

health_df.isnull().sum()


# Checked if there are any null values present in the dataset. As there are no missing values in the dataset, we can movto next step of cleaning dataset.

# In[84]:


#checking for duplicates and also unique values in each column

print("\nUnique Values per Column:")
print(health_df.nunique())

print("\nNumber of duplicate rows:")
print(health_df.duplicated().sum())


# By checking the number of unique values in each column, we can get to know the cardinality of each column which is helpful for larger datasets to decide upon which column to partition on. Here, mental_health_status has 0,1,2 as its unique values which we can treat like 0 - normal , 1 - mild risk, 2 - high risk in regards to their mental health.
# Also, checked if there are any duplicate rows, so that we can drop those duplicates and have clean data. Here, our dataset doesn't have any duplicate values.
# 

# In[85]:


#for low-cardinality feature, seeing how data is distributed in three categories of mental_health_status

print(health_df['mental_health_status'].value_counts())


# Seeing how the data is distributed in these three stages of mental_health_status. We have 505 people who have normal status, 489 who are at mild risk and 6 of them are at high risk.
# 

# ## EDA and Feature Engineering

# In[86]:


# Convert categorical/discrete features to appropriate types
health_df['mental_health_status'] = health_df['mental_health_status'].astype('category')


# Converting 'mental_health_status' column into its appropriate type to category, as it a categorical column rather than numerical column.

# In[87]:


# Convert Timestamp to Datetime and  Feature Engineering

health_df['timestamp'] = pd.to_datetime(health_df['timestamp'])
health_df['hour'] = health_df['timestamp'].dt.hour
health_df['day_of_week'] = health_df['timestamp'].dt.dayofweek

# To analyse stress levels with respect to part of day
def part_of_day(hour):
    if 5 <= hour < 12:
        return 'morning'
    elif 12 <= hour < 17:
        return 'afternoon'
    elif 17 <= hour < 21:
        return 'evening'
    else:
        return 'night'
health_df['part_of_day'] = health_df['hour'].apply(part_of_day)

print(health_df[['timestamp', 'hour', 'day_of_week','part_of_day']].head())


# Converting 'timestamp' column into datetime type. As the data is taken in span of 15 min each day, it will be useful for us to undertand how stress levels are for each hour. By dividing these hours and getting to know the part of the day, also help us analyse which part of the day the stress levels are higher or lower. day_of_week column also helps to analyse if weekends have less stress levels or which day of the week are people mostly stressed. Hence, created these three columns from timestamp. 

# In[88]:


# After adding features, checking the basic information

health_df.info()
health_df.describe().transpose()


# After adding the features and converting few columns datatype, again checking the information and descriptive statistics of the dataset. 

# In[89]:


# EDA - Histograms to see distribution of all variables

numerical_cols = health_df.select_dtypes(include='number').columns.tolist()
health_df[numerical_cols].hist(figsize=(15,10), bins=20)
plt.tight_layout()
plt.savefig(viz_dir + '01_Numerical_Feature_Histograms.png')
plt.close()


# From the above histograms of all columns, we can see how each feature is distributed. According to the investigation, the following environmental elements are normally dispersed around moderate averages: temperature, humidity, noise, lighting, stress, and sleep.  Hours and days of the week are examples of time-based variables that are multi-modal and concentrated over the working week.  The mood score is strongly left-skewed, suggesting a significant propensity towards positive values, whereas location IDs are equally distributed.  The distributions of crowd density and air quality are comparatively flat or homogenous.

# In[90]:


# Distribution of 'mental_health_status'
plt.figure(figsize=(6, 4))
sns.countplot(x='mental_health_status', data=health_df)
plt.title('Distribution of Mental Health Status (0: Healthy, 1: At-Risk)', fontsize=10)
plt.xlabel('Mental Health Status', fontsize=8)
plt.ylabel('Count', fontsize=8)
plt.xticks(ticks=[0, 1, 2], labels=['Normal (0)', 'Mild Risk (1)', 'At Risk (2)'])
plt.grid(axis='y', alpha=0.5)
plt.tight_layout()
plt.savefig(viz_dir + '02_Mental_Health_Status_Count.png')
plt.close()


# Across the three categories—Normal (0), Mild Risk (1), and At Risk (2)—the graph shows a highly imbalanced distribution.  With Normal (0) status being the highest and Mild Risk (1) status having a count just below that, the these two categories dominate the dataset. The At Risk (2) group is essentially nonexistent.  There are very few instances of the 'At Risk' status in the dataset, which could significantly affect a machine learning model's capacity to correctly identify or forecast this particular mental health state. This extreme class imbalance is an important result.

# In[91]:


# Outlier detection with help of box plots

# Select key continuous columns for outlier visualization
columns_to_visualize = [
    'stress_level',
    'sleep_hours',
    'temperature_celsius',
    'noise_level_db',
    'mood_score',
    'humidity_percent'
]

# Create a figure with subplots
fig, axes = plt.subplots(3, 2, figsize=(12, 15))
axes = axes.flatten()
fig.suptitle('Univariate Outlier Visualization (Box Plots)', fontsize=16, y=1.02)

# Generate a box plot for each column
for i, col in enumerate(columns_to_visualize):
    sns.boxplot(y=health_df[col], ax=axes[i], color='blue')
    axes[i].set_title(f'{col} Distribution', fontsize=12)
    axes[i].set_ylabel(col, fontsize=10)
    axes[i].grid(axis='y', alpha=0.5)

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(viz_dir + '03_Outlier_Box_Plots_Pre_Capping.png')
plt.close()


# One important takeaway from the outliers is the significance of the Mood Scores that are exceedingly negative.  Minor high and low outliers are found in environmental factors, but the Mood Score outliers—which deviate statistically significantly from the generally positive norm—deserve special attention because they may be associated with significant life events or intense emotional suffering.

# In[92]:


def detect_outliers_iqr(df, column):
    """Detects and counts outliers in a column using the IQR method."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count outliers
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    num_outliers = len(outliers)

    print(f"--- Outlier Analysis for {column} ---")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Total Outliers Found: {num_outliers} ({num_outliers/len(df)*100:.2f}% of data)")
    print("-" * 35)

# List of continuous columns to check for outliers
columns_to_check = [
    'stress_level',
    'sleep_hours',
    'temperature_celsius',
    'mood_score',
    'noise_level_db',
    'humidity_percent'
]

# Apply the outlier detection function to the selected columns
for col in columns_to_check:
    detect_outliers_iqr(health_df, col)


# After visualizing these outliers, it is important for us to know about the number of outliers and the inter quartile range (IQR), upper and lower bounds of each column, so that we can cap the outliers to these values.

# In[93]:


#Capping outliers and checking for outliers again

def winsorize_iqr(df, column):
    """
    Applies IQR-based winsorization (capping) to a specified column.
    Outliers are set to the upper or lower IQR boundary (1.5 * IQR).
    """
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Capping the values: replaces values outside the bounds with the bound itself.
    df[column] = np.where(df[column] < lower_bound, lower_bound, df[column])
    df[column] = np.where(df[column] > upper_bound, upper_bound, df[column])

    return df

# Columns identified as having formal outliers (Total Outliers > 0)
columns_to_winsorize = [
    'stress_level',
    'sleep_hours',
    'temperature_celsius',
    'mood_score',
    'noise_level_db',
    'humidity_percent'
]

# Apply winsorization to all selected columns
for col in columns_to_winsorize:
    df = winsorize_iqr(health_df, col)

def detect_outliers_iqr(df, column):
    """Detects and counts outliers in a column using the IQR method."""
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Count outliers
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    num_outliers = len(outliers)

    print(f"--- Outlier Analysis for {column} ---")
    print(f"IQR: {IQR:.2f}")
    print(f"Lower Bound: {lower_bound:.2f}")
    print(f"Upper Bound: {upper_bound:.2f}")
    print(f"Total Outliers Found: {num_outliers} ({num_outliers/len(df)*100:.2f}% of data)")
    print("-" * 35)

# List of continuous columns to check for outliers
columns_to_check = [
    'stress_level',
    'sleep_hours',
    'temperature_celsius',
    'mood_score',
    'noise_level_db',
    'humidity_percent'
]

# Apply the outlier detection function to the selected columns
for col in columns_to_check:
    detect_outliers_iqr(health_df, col)


# By applying IQR-based winsorization (capping) technique, I have capped outliers to the upper or lower IQR boundary (1.5 * IQR).
# Then verifying it by checking for outliers again, and this time we have 0 outliers in out dataset. This cleaned dataset is useful for further analysis.

# In[94]:


# Binning AQI and Crowd Density for better visualization of their distribution
# Note: Binning can simplify data but also lose detail. It's done here for exploratory visualization.

# AQI Bins (e.g., Good: 0-50, Moderate: 51-100, Unhealthy for Sensitive Groups: 101-150)
aqi_bins = [0, 50, 100, 150]
aqi_labels = ['Good (0-50)', 'Moderate (51-100)', 'Unhealthy (101-150)']
health_df['aqi_category'] = pd.cut(
    health_df['air_quality_index'], 
    bins=aqi_bins, 
    labels=aqi_labels, 
    right=True, 
    include_lowest=True
)

# Crowd Density Bins (e.g., Low, Medium, High)
crowd_bins = [0, 20, 40, health_df['crowd_density'].max() + 1] # +1 to ensure max is included
crowd_labels = ['Low (0-20)', 'Medium (21-40)', 'High (41+)']
health_df['crowd_category'] = pd.cut(
    health_df['crowd_density'], 
    bins=crowd_bins, 
    labels=crowd_labels, 
    right=False, # Use left-inclusive for this binning
    include_lowest=True
)

# --- Visualize Discrete/Categorical Feature Distributions ---
discrete_cols = ['location_id', 'day_of_week', 'part_of_day', 'aqi_category', 'crowd_category']

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
axes = axes.flatten()
fig.suptitle('Distribution of Discrete/Categorical Features', fontsize=16, y=1.02)

for i, col in enumerate(discrete_cols):
    if i < len(axes):
        if col == 'day_of_week':
            order = list(range(7))
            sns.countplot(
                x=health_df[col],
                hue=health_df[col],
                ax=axes[i],
                palette='viridis',
                order=order,
                legend=False
            )
            axes[i].set_xticks(range(7))
            axes[i].set_xticklabels(['Mon','Tue','Wed','Thu','Fri','Sat','Sun'], rotation=45, ha='right')

        elif col == 'part_of_day':
            order = ['morning', 'afternoon', 'evening', 'night']
            sns.countplot(
                x=health_df[col],
                hue=health_df[col],
                ax=axes[i],
                palette='viridis',
                order=order,
                legend=False
            )
            axes[i].tick_params(axis='x', rotation=45)

        else:
            sns.countplot(
                x=health_df[col],
                hue=health_df[col],
                ax=axes[i],
                palette='viridis',
                legend=False
            )
            axes[i].tick_params(axis='x', rotation=45)

        axes[i].set_title(f'{col.replace("_"," ").title()} Count', fontsize=12)
        axes[i].set_xlabel(col.replace("_"," ").title(), fontsize=10)
        axes[i].set_ylabel('Count', fontsize=10)
        axes[i].grid(axis='y', alpha=0.5)


# Hide the last subplot if it's empty
if len(discrete_cols) < len(axes):
    for j in range(len(discrete_cols), len(axes)):
        fig.delaxes(axes[j])

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(viz_dir + '04_Discrete_Feature_Distributions.png')
plt.close()


# The data points that are over- and under-represented in the dataset are readily identified by the category analysis.  Weekends and the evening hours have the lowest observation counts, while the middle of the workweek (Wednesday, Thursday, and Friday) is when most data is collected and when the most observations are made.  Additionally, the dataset frequently records less-than-ideal settings; the most common categories are Unhealthy/Moderate AQI and Medium/High crowd densities, indicating that the data is biased toward difficult situations.  On the other hand, all five features have an equally high count, making locations the only element that is consistently balanced.  Any predictive models based on this data must be interpreted with these important temporal and environmental biases in mind.

# In[95]:


# --- Relationship of Discrete Features with Target ('stress_level') ---
# Using Box Plots to show the distribution of stress_level for each category

target_col = 'stress_level'
discrete_cols_to_plot = ['location_id', 'day_of_week', 'part_of_day', 'aqi_category', 'crowd_category']

fig, axes = plt.subplots(3, 2, figsize=(14, 15))
axes = axes.flatten()
fig.suptitle('Stress Level Distribution by Categorical Features', fontsize=16, y=1.02)

for i, col in enumerate(discrete_cols_to_plot):
    if i < len(axes):
        # Set order + labels
        if col == 'day_of_week':
            order = list(range(7))
            xticklabels = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        elif col == 'part_of_day':
            order = ['morning', 'afternoon', 'evening', 'night']
            xticklabels = order
        else:
            order = sorted(health_df[col].unique())
            xticklabels = order

        # Fix 1: Add hue and legend=False for future warnings
        sns.boxplot(
            x=health_df[col], 
            y=health_df[target_col],
            hue=health_df[col],   # same as x
            ax=axes[i],
            palette='Set2',
            order=order,
            legend=False
        )

        axes[i].set_title(f'Stress Level by {col.replace("_", " ").title()}', fontsize=12)
        axes[i].set_xlabel(col.replace("_", " ").title(), fontsize=10)
        axes[i].set_ylabel('Stress Level (Capped)', fontsize=10)

        # Fix 2: Use set_xticks + labels safely for input warnings
        axes[i].set_xticks(range(len(order)))
        axes[i].set_xticklabels(xticklabels, rotation=45, ha='right')

        axes[i].grid(axis='y', alpha=0.5)

# Hide unused subplot
if len(discrete_cols_to_plot) < len(axes):
    for j in range(len(discrete_cols_to_plot), len(axes)):
        fig.delaxes(axes[j])

plt.tight_layout(rect=[0, 0, 1, 0.98])
plt.savefig(viz_dir + '05_Stress_Level_by_Categorical_Features.png')
plt.close()


# The above box plots illustrate the distribution of stress level across several category parameters reveals a number of important links.  Significant stability in stress levels across Location ID and Day of Week suggests that these variables have little effect on the overall distribution of stress.  Additionally, there is minimal fluctuation in the Part of Day, as the median stress stays constant.  On the other hand, the AQI category clearly affects stress levels, which are lowest for the Good AQI category and much higher for the Moderate and Unhealthy categories. This indicates that there is a strong positive association between greater reported stress and poorer air quality.  Similar to this, crowd category affects stress; the lowest median stress is seen in low crowd densities, while slightly greater and more diverse stress distributions are found in high/medium densities, indicating that increasing crowding is also associated with enhanced stress.

# In[96]:


# Time Series Analysis - Stress Level by Hour of Day
hourly_stress = health_df.groupby('hour')['stress_level'].mean().reset_index()

plt.figure(figsize=(8, 5))
sns.lineplot(x='hour', y='stress_level', data=hourly_stress, marker='o')
plt.title('Average Stress Level by Hour of Day', fontsize=10)
plt.xlabel('Hour of Day (24-Hour Clock)', fontsize=8)
plt.ylabel('Average Stress Level', fontsize=8)
plt.xticks(hourly_stress['hour'])
plt.grid(axis='both', alpha=0.5)
plt.tight_layout()
plt.savefig(viz_dir + '06_Stress_Level_by_Hour_of_Day.png')
plt.close()


# Throughout the day, the average stress level fluctuates significantly, reaching its highest recorded average of 42.2 at midday (12 PM).  Late morning (8 AM) and late afternoon/early evening (about 5 PM) are secondary high-stress times that maintain high blood pressure during regular work hours.  On the other hand, the lowest stress levels are recorded momentarily around 6 AM and right after the noon rush at 1 PM, indicating brief respites from the daily stress cycle.

# In[97]:


# Feature Engineering - Rolling Averages for Sensor Columns
sensor_cols = ['temperature_celsius','humidity_percent', 'lighting_lux','noise_level_db', 'air_quality_index']
for col in sensor_cols:\
    # Rolling averages capture local trends and smooth out noise in time-series data.
    # The rolling window of 3 is used based on the 15-minute sampling rate (3 * 15 min = 45 min window).
    health_df[f'{col}_rolling'] = health_df[col].rolling(3, min_periods=1).mean()
health_df[[col+'_rolling' for col in sensor_cols]].head()


# This function main purpose is to efficiently smooth out short-term variations (noise) and capture the more stable, long-term environmental patterns by averaging the current and two previous 15-minute values over a 45-minute span.  Instead of providing a single, potentially volatile measurement, the new features provide a value that progresses gradually, as confirmed by the original output.  Importantly, the model can now predict behavioral outcomes like stress or mood based on the average environmental state over the previous three quarters of an hour, which is frequently a more reliable indicator of sustained environmental influence than a single instantaneous reading. This is made possible by the addition of these new rolling average features, which give the model crucial temporal context.

# In[98]:


# --- Feature Engineering - Environmental Discomfort Score ---
# Create an aggregate feature combining key environmental factors (AQI, Noise, Humidity, Temp)
# This can serve as a potent interaction feature.

# 1. Normalize/Scale the features to prevent one feature from dominating the score
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()

# Select the sensor columns we want to include in the score
score_cols = ['air_quality_index', 'noise_level_db', 'humidity_percent', 'temperature_celsius']

TARGET = 'stress_level'

# Fit and transform the columns (use a copy to avoid SettingWithCopyWarning if necessary, but this should be fine)
health_df[score_cols] = scaler.fit_transform(health_df[score_cols])

# 2. Create the Environmental Discomfort Score
# Positive correlation features (AQI, Noise) contribute positively to 'Discomfort'
# Negative correlation features (Humidity, Temp) contribute negatively, so we invert them.
health_df['environmental_discomfort_score'] = (
    health_df['air_quality_index'] + 
    health_df['noise_level_db'] - 
    health_df['humidity_percent'] - # Inverting negative correlation
    health_df['temperature_celsius'] # Inverting negative correlation
)

# --- Examine the new feature ---
print("\n--- Environmental Discomfort Score ---")
print(health_df[['air_quality_index', 'noise_level_db', 'humidity_percent', 'temperature_celsius', 'environmental_discomfort_score']].head())

# Check its correlation with the target
discomfort_corr = health_df['environmental_discomfort_score'].corr(health_df[TARGET])
print(f"\nCorrelation with Stress Level: {discomfort_corr:.4f}")


# Combining the effects of several sensor data on the goal variable, stress_level, to get an Environmental Discomfort Score.  According to the analysis, the chosen features (temperature_celsius, humidity_percent, noise_level_db, and air_quality_index) were first normalized using StandardScaler to make sure they all contributed equally to the overall score and avoid features with wider numerical ranges taking center stage.  After that, the environmental_discomfort_score is determined by subtractively combining (or inverting) features that may negatively correlate with stress (such as humidity and temperature) and additively combining features that are known to positively correlate with stress (such as noise and AQI). A substantial amount of the multivariate association between environmental discomfort and reported stress is successfully captured by this single composite characteristic, as seen by its moderately positive correlation with the Stress Level of 0.4236.

# ## Identifying key indicators of mental stress

# In[99]:


# Correlation Matrix (Initial - only original numerical features)
# This is kept from the original for comparison before adding engineered features
numerical_df = health_df.select_dtypes(include=['number']).copy() # Use a copy to only include original numbers
# Remove the new features for the initial correlation matrix check
original_numerical_cols = ['location_id', 'temperature_celsius', 'humidity_percent', 
                           'air_quality_index', 'noise_level_db', 'lighting_lux', 
                           'crowd_density', 'stress_level', 'sleep_hours', 'mood_score',
                           'hour', 'day_of_week']
numerical_df = health_df[original_numerical_cols].select_dtypes(include='number').copy()
correlation_matrix = numerical_df.corr()

plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
plt.title('Correlation Matrix of Original Numerical Features', fontsize=12)
plt.tight_layout()
plt.savefig(viz_dir + '07_Correlation_Matrix_Original.png')
plt.close()


# Before adding engineered features, as per the initial features, the correlation matrix is given above. With Stress Level being the most strongly predicted by environmental factors, the correlation matrix offers important insights into the target variables. In particular, it demonstrates a significant positive relationship with both Air Quality Index (+0.56) and Crowd Density (+0.21), confirming that stress is increased by both poor air quality and crowding.  At the same time, stress is strongly negatively correlated with both mood score (-0.41) and sleep hours (-0.44).  It's interesting to note that, despite being adversely affected by stress and bad air quality, mood score also has an unanticipated positive correlation with crowd density (+0.41).  All things considered, the matrix highlights the close, negative relationship between the study participants' physical and mental health and their immediate surroundings.

# In[100]:


# Identify Top Stress Features (Original numerical features)
TARGET = 'stress_level'
numerical_df = health_df[original_numerical_cols].select_dtypes(include='number') # Use original numerical columns
if TARGET not in numerical_df.columns:
    raise ValueError(f"Target column '{TARGET}' not found in numeric columns")

corrs = numerical_df.corr()[TARGET].drop(TARGET)
print("Correaltions of all features:\n", corrs)

top_features = corrs.abs().sort_values(ascending=False).head(3).index.tolist()
top_correlations = {f: round(corrs[f],4) for f in top_features}

print("Top Stress Features:", top_features)
print("Correlations:", top_correlations)


# Correlation study that clearly identifies the top three most significant predictors between the target variable, stress_level, and all original numerical data.  The research demonstrates a significant positive association between rising air pollution and elevated stress levels, confirming that the air_quality_index (+0.5616) is the strongest single driver of stress.  The next two most significant features are inverse relationships: mood_score (−0.4101) and sleep_hours (−0.4442), showing that both the self-reported mood and the amount of sleep drastically decline as stress increases.  These three characteristics—environmental quality and two important behavioral/emotional outcomes—are the most important inputs for any early predictive model since they collectively explain the most linear variance in the stress level.

# In[101]:


# Visualize Top Features vs Stress Level (Using original top features)
for feature in top_features:
    plt.figure(figsize=(6,4))
    sns.scatterplot(data=health_df, x=feature, y=TARGET)
    sns.regplot(data=health_df, x=feature, y=TARGET, scatter=False, color='blue')
    plt.title(f'{feature} vs {TARGET}')
    plt.tight_layout()
    # --- Saving figure ---
    plt.savefig(viz_dir + f'08_{feature}_vs_Stress_Level.png')
    plt.close()


# The three scatter plots clearly show that the top three stress predictors and the Stress Level goal have significant linear correlations.  The regression line slopes upward in the Air Quality Index vs. Stress Level plot, indicating a clear moderate positive association between the two variables and a direct relationship between higher reported stress and worse air quality.  On the other hand, the regression lines in the Mood Score vs. Stress Level and Sleep Hours vs. Stress Level plots show a definite moderately negative connection.  The importance of these three variables as the main drivers of stress variability in the model is further supported by the fact that stress is reciprocal, with both mood quality and sleep duration drastically declining as stress levels rise.

# In[102]:


# --- Final Correlation Matrix Update and Visualization ---

# 1. Update the list of numerical features to include the new ones
# Note: Features used in the Discomfort Score calculation were scaled, 
# so we use the full DataFrame with the scaled columns here.
numerical_df_updated = health_df.select_dtypes(include='number')
correlation_matrix_updated = numerical_df_updated.corr()

plt.figure(figsize=(12, 10))
sns.heatmap(correlation_matrix_updated, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
plt.title('Updated Correlation Matrix (Including Engineered Features)', fontsize=14)
plt.tight_layout()
plt.savefig(viz_dir + '09_Updated_Correlation_Matrix.png')
plt.close()

# 2. Update Top Stress Features list to include engineered features
TARGET = 'stress_level'
corrs_updated = numerical_df_updated.corr()[TARGET].drop(TARGET)

top_features_updated = corrs_updated.abs().sort_values(ascending=False).head(3).index.tolist()
top_correlations_updated = {f: round(corrs_updated[f],4) for f in top_features_updated}

print("--- Top 3 Stress Features (Updated) ---")
print("Top Features:", top_features_updated)
print("Correlations:", top_correlations_updated)


# The final analysis of the major markers of mental stress is evident from the updated correlation matrix and the code's stated results.  As the most powerful single positive and negative predictors, respectively, the Air Quality Index (+0.5616) and Sleep Hours (-0.4442) remain the two most important markers.  The inclusion of the Environmental Discomfort Score, which effectively replaces the original mood_score (−0.4101) in the top three with a correlation of +0.4236 is a noteworthy accomplishment in feature engineering.This demonstrates that the composite feature, which combines the negative impacts of several environmental factors (temperature, humidity, noise, and AQI), is a more powerful and comprehensive indicator of stress than the self-reported mood score by itself.  In the end, the concurrent assessment of bad air quality and the inversely linked amount of sleep, backed by the synthesized environmental discomfort factor, would dominate the model's prediction of stress.

# In[103]:


# Save Insights to JSON (Updated)
insights_updated = {
    'top_stress_features': top_features_updated,
    'correlations': top_correlations_updated
}

with open('mental_insights_updated.json', 'w') as f:
    json.dump(insights_updated, f, indent=2)

print("Final insights saved to mental_insights_updated.json")


# All the insights from this file, amd importantly the top features that are related to stress and their correlations with stress levels are written to a json file.
