#!/usr/bin/env python
# coding: utf-8

# In[2]:





# In[3]:


import pandas as pd

data = {
    "Hours":[1,2,3,4,5,6,7,8,9,10],
    "Sleep":[6,7,5,8,6,7,5,8,6,7],
    "Attendance":[60,65,70,75,80,85,90,92,95,98],
    "Score":[30,40,50,55,65,72,80,88,92,96]
}

df = pd.DataFrame(data)
df


# In[6]:


df.head()
df.shape
df.describe()


# In[7]:


import matplotlib.pyplot as plt

plt.scatter(df["Hours"], df["Score"])
plt.xlabel("Hours")
plt.ylabel("Score")
plt.show()


# In[8]:


from sklearn.model_selection import train_test_split

X = df[["Hours","Sleep","Attendance"]]
y = df["Score"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)


# In[9]:


from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)


# In[10]:


model.predict([[6,7,85]])


# In[11]:


from sklearn.metrics import r2_score

y_pred = model.predict(X_test)
r2_score(y_test, y_pred)


# In[12]:


import pickle
pickle.dump(model, open("model.pkl","wb"))


# In[13]:




# In[14]:


import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("model.pkl","rb"))

st.title("Student Score Predictor")

hours = st.number_input("Hours Studied")
sleep = st.number_input("Sleep Hours")
att = st.number_input("Attendance")

if st.button("Predict"):
    result = model.predict([[hours,sleep,att]])
    st.write("Predicted Score:", result[0])


# In[15]:



# In[ ]:




