#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Step 1 import libs
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# Step 2 load CSV
df = pd.read_csv("column_2C_weka.csv")

df.head()


# In[2]:


X = df.drop("class",axis=1)
y = df["class"]


# In[3]:


X_train, X_test, y_train, y_test = train_test_split(
    X,y,test_size=0.3,random_state=42
)


# In[4]:


scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# In[5]:


model = KNeighborsClassifier(n_neighbors=5)

model.fit(X_train,y_train)


# In[6]:


y_pred = model.predict(X_test)


# In[7]:


acc = accuracy_score(y_test,y_pred)
print("Accuracy = ", acc)


# In[8]:


sample = [[50,18,20,35,7,25]]   # example values

sample_scaled = scaler.transform(sample)

prediction = model.predict(sample_scaled)
print(prediction)


# In[9]:


import matplotlib.pyplot as plt
plt.scatter(sample[0][0], sample[0][1], color='red', s=200, marker='X')


# In[15]:


feature1 = "pelvic_incidence"
feature2 = "pelvic_tilt numeric"

# sample (original values)
sample = [[50,18,20,35,7,25]]

plt.figure(figsize=(7,5))

# dataset
plt.scatter(df[feature1], df[feature2], alpha=0.4,label="Dataset")

# Sample point
plt.scatter(sample[0][0], sample[0][1], c="red", s=120, marker="X", label="Your Sample")

plt.xlabel(feature1)
plt.ylabel(feature2)
plt.legend()
plt.show()



# In[ ]:





# In[16]:


# your chosen features
feature1 = "pelvic_incidence"
feature2 = "pelvic_tilt numeric"

# separate points by class
normal   = df[df["class"]=="Normal"]
abnormal = df[df["class"]=="Abnormal"]

# sample point
sample = [[50,18,20,35,7,25]]

plt.figure(figsize=(7,5))

# normal points (Blue)
plt.scatter(normal[feature1], normal[feature2],
            color="blue", alpha=0.5, label="Normal")

# abnormal points (Yellow)
plt.scatter(abnormal[feature1], abnormal[feature2],
            color="yellow", edgecolor="black",
            alpha=0.7, label="Abnormal")

# sample point (Red X)
plt.scatter(sample[0][0], sample[0][1],
            color="red", marker="X", s=150, label="Your Sample")

plt.xlabel(feature1)
plt.ylabel(feature2)
plt.title("Normal vs Abnormal vs Your Input Sample")
plt.legend()
plt.show()


# In[ ]:




